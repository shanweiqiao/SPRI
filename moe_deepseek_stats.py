# moe_deepseek_stats.py
import re
import json
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, Any, Optional

import torch
import torch.distributed as dist


def _extract_layer_key(module_name: str) -> str:
    # 兼容 layers.12 / layer.12 / blocks.12 / block.12
    m = re.search(r"(layers|layer|blocks|block)\.(\d+)", module_name)
    if m:
        return f"{m.group(1)}.{m.group(2)}"
    return module_name


def _metrics(counts: torch.Tensor) -> Dict[str, float]:
    c = counts.to(torch.float64)
    total = float(c.sum().item())
    if total <= 0:
        return {"total": 0.0, "cv": 0.0, "max_over_mean": 0.0, "entropy_norm": 0.0}
    p = c / c.sum()
    mean = total / c.numel()
    cv = float(torch.std(c).item() / (mean + 1e-12))
    max_over_mean = float(c.max().item() / (mean + 1e-12))
    ent = float(-(p * (p + 1e-12).log()).sum().item())
    ent_norm = float(ent / (torch.log(torch.tensor(float(c.numel()))).item() + 1e-12))
    return {"total": total, "cv": cv, "max_over_mean": max_over_mean, "entropy_norm": ent_norm}


@dataclass
class DeepseekMoEStats:
    n_routed_experts: int
    top_k: int

    counts_by_layer: Dict[str, torch.Tensor] = field(default_factory=dict)
    tokens_by_layer: Dict[str, int] = field(default_factory=dict)

    counts_by_layer_by_group: Dict[str, Dict[str, torch.Tensor]] = field(default_factory=lambda: defaultdict(dict))
    tokens_by_layer_by_group: Dict[str, Dict[str, int]] = field(default_factory=lambda: defaultdict(dict))

    def _init(self, layer: str, group: str, device: torch.device):
        if layer not in self.counts_by_layer:
            self.counts_by_layer[layer] = torch.zeros(self.n_routed_experts, device=device, dtype=torch.int64)
            self.tokens_by_layer[layer] = 0
        if group not in self.counts_by_layer_by_group[layer]:
            self.counts_by_layer_by_group[layer][group] = torch.zeros(self.n_routed_experts, device=device, dtype=torch.int64)
            self.tokens_by_layer_by_group[layer][group] = 0

    @torch.no_grad()
    def update_from_topk_idx(self, layer: str, group: str, topk_idx: torch.Tensor):
        """
        topk_idx: [B*T, k] 或 [B,T,k]，统计“被选中次数”（按 topk 槽位计数）
        """
        if topk_idx.dim() == 3:
            topk_idx = topk_idx.reshape(-1, topk_idx.size(-1))
        device = topk_idx.device
        self._init(layer, group, device)

        flat = topk_idx.reshape(-1)
        counts = torch.bincount(flat, minlength=self.n_routed_experts).to(torch.int64)

        tokens = int(topk_idx.size(0))  # token 数 = B*T
        self.counts_by_layer[layer] += counts
        self.tokens_by_layer[layer] += tokens

        self.counts_by_layer_by_group[layer][group] += counts
        self.tokens_by_layer_by_group[layer][group] += tokens

    def distributed_sync_(self):
        if not dist.is_available() or not dist.is_initialized():
            return
        # layer
        for _, t in self.counts_by_layer.items():
            dist.all_reduce(t, op=dist.ReduceOp.SUM)
        for layer in list(self.tokens_by_layer.keys()):
            x = torch.tensor([self.tokens_by_layer[layer]], device=next(iter(self.counts_by_layer.values())).device, dtype=torch.int64)
            dist.all_reduce(x, op=dist.ReduceOp.SUM)
            self.tokens_by_layer[layer] = int(x.item())

        # layer-group
        for layer, gdict in self.counts_by_layer_by_group.items():
            for _, t in gdict.items():
                dist.all_reduce(t, op=dist.ReduceOp.SUM)
        for layer, gdict in self.tokens_by_layer_by_group.items():
            for group in list(gdict.keys()):
                x = torch.tensor([gdict[group]], device=next(iter(self.counts_by_layer.values())).device, dtype=torch.int64)
                dist.all_reduce(x, op=dist.ReduceOp.SUM)
                gdict[group] = int(x.item())

    def report(self, out_path: Optional[str] = None) -> Dict[str, Any]:
        rep = {"overall": {}, "by_layer": {}, "by_layer_by_group": {}}

        if len(self.counts_by_layer) > 0:
            all_counts = torch.stack(list(self.counts_by_layer.values()), dim=0).sum(dim=0)
            m = _metrics(all_counts)
            rep["overall"] = {
                "counts": all_counts.detach().cpu().to(torch.int64).tolist(),
                "metrics": m,
                # 你可调阈值
                "balanced_judgement": {"entropy_norm>=0.90_and_cv<=0.20": bool(m["entropy_norm"] >= 0.90 and m["cv"] <= 0.20)}
            }
        else:
            rep["overall"] = {"note": "no moe stats collected"}

        for layer, counts in self.counts_by_layer.items():
            rep["by_layer"][layer] = {
                "tokens": self.tokens_by_layer.get(layer, 0),
                "counts": counts.detach().cpu().to(torch.int64).tolist(),
                "metrics": _metrics(counts)
            }

        for layer, gdict in self.counts_by_layer_by_group.items():
            rep["by_layer_by_group"].setdefault(layer, {})
            for group, counts in gdict.items():
                rep["by_layer_by_group"][layer][group] = {
                    "tokens": self.tokens_by_layer_by_group[layer].get(group, 0),
                    "counts": counts.detach().cpu().to(torch.int64).tolist(),
                    "metrics": _metrics(counts)
                }

        if out_path:
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(rep, f, ensure_ascii=False, indent=2)
        return rep


class DeepseekMoEHook:
    """
    只 hook DeepseekMoE_Up，forward 时用输入 hidden_states 计算 gate(topk_idx) 并统计。
    """
    def __init__(self, model, stats: DeepseekMoEStats, group_getter):
        self.model = model
        self.stats = stats
        self.group_getter = group_getter
        self.handles = []
        self.matched = []

    def register(self):
        for name, module in self.model.named_modules():
            if module.__class__.__name__ == "DeepseekMoE_Up":
                layer = _extract_layer_key(name)

                def _hook(mod, inputs, output, layer_key=layer):
                    # inputs[0] 是 hidden_states: [B,T,C]
                    hidden_states = inputs[0]
                    group = self.group_getter()

                    # 重新跑一遍 gate 拿 topk_idx（不会影响 output）
                    topk_idx, topk_weight, aux_loss = mod.gate(hidden_states)
                    # topk_idx 一般是 [B*T, k] 或 [B,T,k]
                    self.stats.update_from_topk_idx(layer_key, group, topk_idx)

                h = module.register_forward_hook(_hook)
                self.handles.append(h)
                self.matched.append(name)

        return self.matched

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles = []
