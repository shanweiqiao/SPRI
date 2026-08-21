# coding=utf-8
# Copyright 2026 The Qwen team, Alibaba Group and the HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import math
from dataclasses import dataclass
from typing import Callable, Optional, Union

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from transformers.activations import ACT2FN
from transformers.cache_utils import Cache, DynamicCache
from transformers.generation import GenerationMixin
try:
    from transformers.integrations import use_kernel_forward_from_hub
except ImportError:
    use_kernel_forward_from_hub = None
try:
    from transformers.masking_utils import create_causal_mask
except ImportError:
    create_causal_mask = None
try:
    from transformers.modeling_flash_attention_utils import FlashAttentionKwargs
except ImportError:
    FlashAttentionKwargs = None
try:
    from transformers.modeling_layers import GradientCheckpointingLayer
except ImportError:
    GradientCheckpointingLayer = None
from transformers.modeling_outputs import (
    BaseModelOutput,
    BaseModelOutputWithPast,
    MoeCausalLMOutputWithPast,
)
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS, dynamic_rope_update
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS, PreTrainedModel
from transformers.processing_utils import Unpack
from transformers.utils import auto_docstring, can_return_tuple
from transformers.utils.deprecation import deprecate_kwarg
from transformers.utils.generic import TransformersKwargs, check_model_inputs

from spri.training import sum_load_balancing_losses

from .configuration_qwen3_asr import (
    Qwen3ASRAudioEncoderConfig,
    Qwen3ASRConfig,
    Qwen3ASRThinkerConfig,
)

########
from transformers.utils import ModelOutput
from dataclasses import dataclass
from typing import List, Optional, Tuple, Union
import os
import json
import math

@dataclass
class CausalLMOutputWithPast(ModelOutput):
    """
    Base class for causal language model (or autoregressive) outputs.

    Args:
        loss (`torch.FloatTensor` of shape `(1,)`, *optional*, returned when `labels` is provided):
            Language modeling loss (for next-token prediction).
        logits (`torch.FloatTensor` of shape `(batch_size, sequence_length, config.vocab_size)`):
            Prediction scores of the language modeling head (scores for each vocabulary token before SoftMax).
        past_key_values (`tuple(tuple(torch.FloatTensor))`, *optional*, returned when `use_cache=True` is passed or when `config.use_cache=True`):
            Tuple of `tuple(torch.FloatTensor)` of length `config.n_layers`, with each tuple having 2 tensors of shape
            `(batch_size, num_heads, sequence_length, embed_size_per_head)`)

            Contains pre-computed hidden-states (key and values in the self-attention blocks) that can be used (see
            `past_key_values` input) to speed up sequential decoding.
        hidden_states (`tuple(torch.FloatTensor)`, *optional*, returned when `output_hidden_states=True` is passed or when `config.output_hidden_states=True`):
            Tuple of `torch.FloatTensor` (one for the output of the embeddings, if the model has an embedding layer, +
            one for the output of each layer) of shape `(batch_size, sequence_length, hidden_size)`.

            Hidden-states of the model at the output of each layer plus the optional initial embedding outputs.
        attentions (`tuple(torch.FloatTensor)`, *optional*, returned when `output_attentions=True` is passed or when `config.output_attentions=True`):
            Tuple of `torch.FloatTensor` (one for each layer) of shape `(batch_size, num_heads, sequence_length,
            sequence_length)`.

            Attentions weights after the attention softmax, used to compute the weighted average in the self-attention
            heads.
    """

    loss: Optional[torch.FloatTensor] = None
    logits: torch.FloatTensor = None
    past_key_values: Optional[Tuple[Tuple[torch.FloatTensor]]] = None
    hidden_states: Optional[Tuple[torch.FloatTensor, ...]] = None
    attentions: Optional[Tuple[torch.FloatTensor, ...]] = None
    hidden_states_return: Optional[Tuple[torch.FloatTensor, ...]] = None
########


@use_kernel_forward_from_hub("RMSNorm")
class Qwen3ASRTextRMSNorm(nn.Module):
    def __init__(self, hidden_size, eps: float = 1e-6) -> None:
        """
        Qwen3ASRTextRMSNorm is equivalent to T5LayerNorm
        """
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)

    def extra_repr(self):
        return f"{tuple(self.weight.shape)}, eps={self.variance_epsilon}"


def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """
    This is the equivalent of torch.repeat_interleave(x, dim=1, repeats=n_rep). The hidden states go from (batch,
    num_key_value_heads, seqlen, head_dim) to (batch, num_attention_heads, seqlen, head_dim)
    """
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


def eager_attention_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    scaling: float,
    dropout: float = 0.0,
    **kwargs: Unpack[TransformersKwargs],
):
    key_states = repeat_kv(key, module.num_key_value_groups)
    value_states = repeat_kv(value, module.num_key_value_groups)

    attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
    if attention_mask is not None:
        causal_mask = attention_mask[:, :, :, : key_states.shape[-2]]
        attn_weights = attn_weights + causal_mask

    attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)
    attn_weights = nn.functional.dropout(attn_weights, p=dropout, training=module.training)
    attn_output = torch.matmul(attn_weights, value_states)
    attn_output = attn_output.transpose(1, 2).contiguous()

    return attn_output, attn_weights


def apply_rotary_pos_emb(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
    """Applies Rotary Position Embedding to the query and key tensors.

    Args:
        q (`torch.Tensor`): The query tensor.
        k (`torch.Tensor`): The key tensor.
        cos (`torch.Tensor`): The cosine part of the rotary embedding.
        sin (`torch.Tensor`): The sine part of the rotary embedding.
        position_ids (`torch.Tensor`, *optional*):
            Deprecated and unused.
        unsqueeze_dim (`int`, *optional*, defaults to 1):
            The 'unsqueeze_dim' argument specifies the dimension along which to unsqueeze cos[position_ids] and
            sin[position_ids] so that they can be properly broadcasted to the dimensions of q and k. For example, note
            that cos[position_ids] and sin[position_ids] have the shape [batch_size, seq_len, head_dim]. Then, if q and
            k have the shape [batch_size, heads, seq_len, head_dim], then setting unsqueeze_dim=1 makes
            cos[position_ids] and sin[position_ids] broadcastable to the shapes of q and k. Similarly, if q and k have
            the shape [batch_size, seq_len, heads, head_dim], then set unsqueeze_dim=2.
    Returns:
        `tuple(torch.Tensor)` comprising of the query and key tensors rotated using the Rotary Position Embedding.
    """
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


class Qwen3ASRTextAttention(nn.Module):
    """Multi-headed attention from 'Attention Is All You Need' paper"""

    def __init__(self, config: Qwen3ASRConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.scaling = self.head_dim**-0.5
        self.attention_dropout = config.attention_dropout
        self.is_causal = True

        self.q_proj = nn.Linear(
            config.hidden_size, config.num_attention_heads * self.head_dim, bias=config.attention_bias
        )
        self.k_proj = nn.Linear(
            config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.attention_bias
        )
        self.v_proj = nn.Linear(
            config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.attention_bias
        )
        self.o_proj = nn.Linear(
            config.num_attention_heads * self.head_dim, config.hidden_size, bias=config.attention_bias
        )
        self.q_norm = Qwen3ASRTextRMSNorm(
            self.head_dim, eps=config.rms_norm_eps
        )  # unlike olmo, only on the head dim!
        self.k_norm = Qwen3ASRTextRMSNorm(
            self.head_dim, eps=config.rms_norm_eps
        )  # thus post q_norm does not need reshape

    @deprecate_kwarg("past_key_value", new_name="past_key_values", version="4.58")
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor],
        past_key_values: Optional[Cache] = None,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs: Unpack[FlashAttentionKwargs],
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        query_states = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        if past_key_values is not None:
            # sin and cos are specific to RoPE models; cache_position needed for the static cache
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx, cache_kwargs)

        attention_interface: Callable = eager_attention_forward
        if self.config._attn_implementation != "eager":
            attention_interface = ALL_ATTENTION_FUNCTIONS[self.config._attn_implementation]

        attn_output, attn_weights = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
            **kwargs,
        )

        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = self.o_proj(attn_output)
        return attn_output, attn_weights


class Qwen3ASRTextMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x):
        down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        return down_proj



###############
class MoEGate(nn.Module):
    def __init__(self,
                 config,
                 num_experts_per_tok=None,
                 n_routed_experts=None,
                 scoring_func="softmax",
                 aux_loss_alpha=0.01,
                 aux_loss_beta=0.001, # z loss weight
                 seq_aux=0,
                 norm_topk_prob=True,
                 ):
        super().__init__()
        self.config = config
        self.top_k = num_experts_per_tok
        self.n_routed_experts = n_routed_experts

        self.scoring_func = scoring_func
        self.alpha = aux_loss_alpha
        self.seq_aux = seq_aux

        self.beta = aux_loss_beta

        # topk selection algorithm
        self.norm_topk_prob = norm_topk_prob
        self.gating_dim = config.hidden_size
        self.weight = nn.Parameter(torch.empty((self.n_routed_experts, self.gating_dim)))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        import torch.nn.init  as init
        init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def forward(self, hidden_states, **kwargs):
        bsz, seq_len, h = hidden_states.shape
        ### compute gating score
        hidden_states = hidden_states.view(-1, h)
        logits = F.linear(hidden_states, self.weight, None)
        # logits = F.linear(hidden_states.to(torch.float32), self.weight.to(torch.float32), None).to(torch.float16)
        if self.scoring_func == 'softmax':
            scores = logits.softmax(dim=-1)
        else:
            raise NotImplementedError(f'insupportable scoring function for MoE gating: {self.scoring_func}')

        ### select top-k experts
        topk_weight, topk_idx = torch.topk(scores, k=self.top_k, dim=-1, sorted=False)

        ### norm gate to sum 1
        if self.top_k > 1 and self.norm_topk_prob:
            denominator = topk_weight.sum(dim=-1, keepdim=True) + 1e-20
            topk_weight = topk_weight / denominator

        ### expert-level computation auxiliary loss
        if self.training and self.alpha > 0.0:
            scores_for_aux = scores
            aux_topk = self.top_k
            # always compute aux loss based on the naive greedy topk method
            topk_idx_for_aux_loss = topk_idx.view(bsz, -1)
            if self.seq_aux:
                scores_for_seq_aux = scores_for_aux.view(bsz, seq_len, -1)
                ce = torch.zeros(bsz, self.n_routed_experts, device=hidden_states.device)
                ce.scatter_add_(1, topk_idx_for_aux_loss, torch.ones(bsz, seq_len * aux_topk, device=hidden_states.device)).div_(seq_len * aux_topk / self.n_routed_experts)
                aux_loss = (ce * scores_for_seq_aux.mean(dim = 1)).sum(dim = 1).mean() * self.alpha
            else:
                mask_ce = F.one_hot(topk_idx_for_aux_loss.view(-1), num_classes=self.n_routed_experts)
                ce = mask_ce.float().mean(0)
                Pi = scores_for_aux.mean(0)
                fi = ce * self.n_routed_experts
                aux_loss = (Pi * fi).sum() * self.alpha

            # z_loss = router_z_loss(logits, **kwargs)
            # aux_loss += z_loss * self.beta
        else:
            aux_loss = None

        return topk_idx, topk_weight, aux_loss


def router_z_loss(router_logits, ignore_index: int = -100, reduction: str = "mean", **kwargs) -> torch.Tensor:
    """
    Router z-loss on full-expert logits, masked by labels.

    Args:
        router_logits: [B*L, E] (your case: [12288, 8]) or [B, L, E]
        labels: [B, L] with valid ids for trainable tokens, ignore_index (-100) for ignored tokens
        ignore_index: label value to ignore
        reduction:
          - "mean": average over *valid tokens only*
          - "sum": sum over valid tokens
          - "none": per-token z^2 with ignored tokens set to 0, shape [B*L]

    Returns:
        z-loss tensor (scalar for mean/sum; [B*L] for none)
    """

    labels = kwargs["labels"]

    # flatten labels -> [B*L] and build valid-token mask
    flat_labels = labels.reshape(-1)                 # [B*L]
    valid = (flat_labels != ignore_index)            # bool [B*L]

    # flatten router_logits to [B*L, E] if needed
    if router_logits.dim() == 3:
        router_logits = router_logits.reshape(-1, router_logits.size(-1))
    elif router_logits.dim() != 2:
        raise ValueError(f"expected router_logits dim 2 or 3, got {router_logits.shape}")

    if router_logits.size(0) != flat_labels.numel():
        raise ValueError(
            f"token count mismatch: router_logits has {router_logits.size(0)} tokens, "
            f"labels has {flat_labels.numel()} tokens (B*L)"
        )

    # per-token z = logsumexp over experts (compute in fp32 for stability)
    log_z = torch.logsumexp(router_logits.float(), dim=-1)  # [B*L]
    z2 = log_z.pow(2)                                       # [B*L]

    # mask out ignored tokens
    z2 = z2 * valid.to(z2.dtype)

    if reduction == "none":
        return z2

    if reduction == "sum":
        return z2.sum()

    if reduction == "mean":
        denom = valid.sum().clamp_min(1).to(z2.dtype)       # average over valid tokens only
        return z2.sum() / denom


class DeepseekMoE_Up(nn.Module):
    """
    A mixed expert module containing shared experts.
    """
    def __init__(self,
                 config,
                #  num_experts_per_tok=6,
                #  n_routed_experts=64,
                #  n_shared_experts=None,
                 num_experts_per_tok=2,
                 n_routed_experts=None,
                 n_shared_experts=1,
                 ):
        super().__init__()
        self.config = config
        # Allow config override; fall back to hard-coded default only if neither config nor arg provided
        _n_routed = n_routed_experts if n_routed_experts is not None else getattr(config, "n_routed_experts", 8)
        _topk = getattr(config, "num_experts_per_tok", num_experts_per_tok)
        self.num_experts_per_tok = _topk
        self.experts = nn.ModuleList([Qwen3ASRTextMLP(config) for i in range(_n_routed)])
        self.gate = MoEGate(config, num_experts_per_tok=_topk, n_routed_experts=_n_routed)
        self.n_shared_experts = n_shared_experts
        if self.n_shared_experts is not None:
            intermediate_size = config.intermediate_size * n_shared_experts
            self.shared_experts = Qwen3ASRTextMLP(config)

        #####
        self.intermediate_size = config.intermediate_size
        # self.learnable_gate_weight = nn.Parameter(torch.zeros(1))
        #####

    # def forward(self, hidden_states):
    #     identity = hidden_states
    #     orig_shape = hidden_states.shape
    #     topk_idx, topk_weight, aux_loss = self.gate(hidden_states)
    #     hidden_states = hidden_states.view(-1, hidden_states.shape[-1])
    #     flat_topk_idx = topk_idx.view(-1)
    #     if self.training:
    #         hidden_states = hidden_states.repeat_interleave(self.num_experts_per_tok, dim=0)
    #         y = torch.empty_like(hidden_states)
    #         for i, expert in enumerate(self.experts):
    #             y[flat_topk_idx == i] = expert(hidden_states[flat_topk_idx == i])
    #         y = (y.view(*topk_weight.shape, -1) * topk_weight.unsqueeze(-1)).sum(dim=1)
    #         y =  y.view(*orig_shape)
    #     else:
    #         y = self.moe_infer(hidden_states, flat_topk_idx, topk_weight.view(-1, 1)).view(*orig_shape)
    #     if self.config.n_shared_experts is not None:
    #         y = y + self.shared_experts(identity)
    #     return y

    def forward(self, hidden_states, **kwargs):
        identity = hidden_states
        orig_shape = hidden_states.shape # [B, T, C]

        # print(f"torch.isnan(hidden_states).any() input is : {torch.isnan(hidden_states).any()}")
        # print(f"torch.isinf(hidden_states).any() input is : {torch.isinf(hidden_states).any()}")

        topk_idx, topk_weight, aux_loss = self.gate(hidden_states, **kwargs) # [B, T, C] -> [B * T(N), k]

        # ---- token-id specialization stats (strict top1 from top-k weights) ----
        if (not self.training) and getattr(self, "_moe_id_spec_enabled", False) and hasattr(self, "_moe_id_spec_stats"):
            try:
                # decode_only：跳过 prefill（T>1），只统计自回归步（通常 T==1）
                if getattr(self, "_moe_id_spec_decode_only", True):
                    if hidden_states.dim() == 3 and hidden_states.size(1) != 1:
                        raise RuntimeError("skip_stat_prefill")

                cur_ids = getattr(self, "_cur_input_ids", None)
                if cur_ids is None:
                    raise RuntimeError("skip_stat_no_ids")

                tok = cur_ids.reshape(-1).to(torch.long)
                N = topk_idx.shape[0]
                if tok.numel() != N:
                    raise RuntimeError(f"skip_stat_shape_mismatch tok={tok.numel()} gate={N}")

                # 严格 top1（修复 sorted=False）
                col = topk_weight.argmax(dim=-1)
                top1 = topk_idx.gather(1, col.unsqueeze(1)).squeeze(1)

                mask = torch.ones(N, device=top1.device, dtype=torch.bool)

                # 过滤 special
                if getattr(self, "_moe_id_spec_ignore_special", True):
                    sp = list(getattr(self, "_moe_id_spec_special_ids", set()))
                    if len(sp) > 0:
                        sp_t = torch.tensor(sp, device=tok.device, dtype=tok.dtype)
                        mask &= ~(tok[:, None] == sp_t[None, :]).any(dim=1)

                if mask.any():
                    self._moe_id_spec_stats.update_top1(tok[mask], top1[mask])

            except Exception:
                # 任何统计相关问题都不影响 forward 输出
                pass
        # ----------------------------------------------------------------------

        # ---- MoE routing stats (decode-wide) ----
        # 默认不开启；你在 decode 前调用 enable_moe_decode_stats(model) 才会统计
        if (not self.training) and getattr(self, "_moe_decode_stats_enabled", False) and hasattr(self, "_moe_decode_stats"):
            # gate 输出 topk_idx/topk_weight shape: [B*T, k]
            self._moe_decode_stats.update(topk_idx, topk_weight)
        # ----------------------------------------

        # torch.set_printoptions(threshold=float('inf'))
        # print(f"topk_idx is : {topk_idx}")
        # print(f"topk_idx is : {topk_idx.size()}")
        # print(f"topk_weight is : {topk_weight}")
        # print(f"topk_weight is : {topk_weight.size()}")
        # print(f"aux_loss is : {aux_loss}")

        # def count_expert_frequency(topk_idx: torch.Tensor, num_experts: int = None):
        #     assert topk_idx.dim() == 2, f"expect 2D tensor [N, K], got {topk_idx.shape}"
        #     x = topk_idx.reshape(-1)  # 把所有选择摊平，N*K

        #     if num_experts is None:
        #         num_experts = int(x.max().item()) + 1

        #     counts = torch.bincount(x, minlength=num_experts)  # 每个expert被选中的次数
        #     total = x.numel()
        #     freq = counts.float() / total  # 频率（占所有选中位置的比例）

        #     return counts, freq

        # counts, freq = count_expert_frequency(topk_idx)

        # # 输出
        # print("num_experts:", counts.numel())
        # print("total selections (N*K):", int(topk_idx.numel()))
        # print("counts:", counts.tolist())
        # print("freq:", freq.tolist())

        # # 按次数排序看Top专家
        # top = torch.argsort(counts, descending=True)
        # print("\nTop experts by count:")
        # for i in top[:10].tolist():
        #     print(f"expert {i:4d}: count={int(counts[i])}, freq={float(freq[i]):.6f}")
        # exit(0)

        # print(f"torch.isnan(topk_weight).any() input is : {torch.isnan(topk_weight).any()}")
        # print(f"torch.isinf(topk_weight).any() input is : {torch.isinf(topk_weight).any()}")

        hidden_states = hidden_states.view(-1, hidden_states.shape[-1]) # [B, T, C] -> [B * T(N), C]

        k = topk_idx.size(-1)                   # 以 gate 的输出确定 k
        flat_topk_idx = topk_idx.reshape(-1)    # 用 reshape 避免 stride 问题（不要 view）
        # print(f"flat_topk_idx is : {flat_topk_idx}")

        # if self.training:
        #     N, H = hidden_states.shape
        #     hidden_states = hidden_states.repeat_interleave(k, dim=0)     # [N, H] -> [N*k, H]，与 mask 对齐
        #     y = torch.zeros_like(hidden_states)

        #     #########
        #     """
        #     ori operation
        #     """
        #     for i, expert in enumerate(self.experts):
        #         sel = (flat_topk_idx == i)                                # [N*k]
        #         if sel.any():
        #             # y[sel] = expert(hidden_states[sel]) # [N * k, H] -> [N * k, H]
        #             out = expert(hidden_states[sel])
        #             y[sel] = out.to(dtype=y.dtype)

        #     # dummy_in = hidden_states[:1] * 0.0
        #     # dummy_out = 0.0
        #     # for i, expert in enumerate(self.experts):
        #     #     sel = (flat_topk_idx == i)                                # [N*k]
        #     #     if sel.any():
        #     #         y[sel] = expert(hidden_states[sel])
        #     #     else:
        #     #         dummy_out = dummy_out + expert(dummy_in).sum() * 0.0
        #     # y = y + dummy_out

        #     """
        #     simple svd operation
        #     """
        #     # y_hid = torch.zeros((hidden_states.size(0), self.intermediate_size), dtype=hidden_states.dtype, device=hidden_states.device)
        #     # for i, expert in enumerate(self.experts):
        #     #     sel = (flat_topk_idx == i)                                # [N*k]
        #     #     if sel.any():
        #     #         y_hid[sel] = expert.act_fn(expert.gate_proj(hidden_states[sel])) * expert.up_proj(hidden_states[sel])
        #     # # y_hid = y_hid.view(N, k, self.intermediate_size) * topk_weight.unsqueeze(-1)  # [N, k, Hf]
        #     # # y_hid = y_hid.view(N* k, self.intermediate_size)
        #     # for i, expert in enumerate(self.experts):
        #     #     sel = (flat_topk_idx == i)                                # [N*k]
        #     #     if sel.any():
        #     #         y[sel] = expert.down_proj(y_hid[sel])
        #     #########
        #     y = (y.view(N, k, H) * topk_weight.unsqueeze(-1)).sum(dim=1)  # [N, k, H] -> [N, H]
        #     y = y.view(*orig_shape) # [N, H] -> [B, T, C]

        #     if self.gate.weight.requires_grad:
        # else:
        #     y = self.moe_infer(hidden_states, flat_topk_idx, topk_weight.view(-1, 1)).view(*orig_shape)


        N, H = hidden_states.shape
        hidden_states = hidden_states.repeat_interleave(k, dim=0)     # [N, H] -> [N*k, H]，与 mask 对齐
        y = torch.zeros_like(hidden_states)

        dummy_in = hidden_states[:1].detach() * 0.0
        dummy_out = hidden_states.new_zeros(())
        for i, expert in enumerate(self.experts):
            sel = (flat_topk_idx == i)                                # [N*k]
            if sel.any():
                y[sel] = expert(hidden_states[sel]).to(dtype=y.dtype)
            else:
                dummy_out = dummy_out + expert(dummy_in).to(dtype=y.dtype).sum() * 0.0
        y = y + dummy_out

        y = (y.view(N, k, H) * topk_weight.unsqueeze(-1)).sum(dim=1)  # [N, k, H] -> [N, H]
        y = y.view(*orig_shape) # [N, H] -> [B, T, C]

        # The language-model wrapper adds every layer's load-balancing term to
        # the scalar training loss exactly once.
        self.last_aux_loss = aux_loss if self.training else None

        if self.n_shared_experts is not None:
            y = y + self.shared_experts(identity)

        return y

    @torch.no_grad()
    def moe_infer(self, x, flat_expert_indices, flat_expert_weights):
        expert_cache = torch.zeros_like(x)
        idxs = flat_expert_indices.argsort()
        tokens_per_expert = flat_expert_indices.bincount().cpu().numpy().cumsum(0)
        token_idxs = idxs // self.num_experts_per_tok
        for i, end_idx in enumerate(tokens_per_expert):
            start_idx = 0 if i == 0 else tokens_per_expert[i-1]
            if start_idx == end_idx:
                continue
            expert = self.experts[i]
            exp_token_idx = token_idxs[start_idx:end_idx]
            expert_tokens = x[exp_token_idx]
            expert_out = expert(expert_tokens)
            expert_out.mul_(flat_expert_weights[idxs[start_idx:end_idx]])
            expert_cache.scatter_reduce_(0, exp_token_idx.view(-1, 1).repeat(1, x.shape[-1]), expert_out, reduce='sum')
        return expert_cache


# =============================================================================
# v2 Advanced Upcycling Schemes (new code — does not modify existing classes)
# =============================================================================

class MoEGateLangBalanced(MoEGate):
    """
    Language-Balanced MoE Gate.
    Expects ``lang_ids`` in kwargs: [B] or [B*L] integer tensor.
    Adds a per-language expert-usage balancing term on top of the standard
    load-balancing auxiliary loss so that no language monopolizes a small
    subset of experts.
    """
    def __init__(self, *args, lang_balanced_weight=0.01, num_languages=128, **kwargs):
        super().__init__(*args, **kwargs)
        self.lang_balanced_weight = lang_balanced_weight
        self.num_languages = num_languages
        self.lang_embed = nn.Embedding(num_languages, self.n_routed_experts)
        # Start from zero so language bias is neutral at init
        self.lang_embed.weight.data.zero_()

    def forward(self, hidden_states, **kwargs):
        bsz, seq_len, h = hidden_states.shape
        hidden_states_flat = hidden_states.view(-1, h)
        logits = F.linear(hidden_states_flat, self.weight, None)

        lang_ids = kwargs.get("lang_ids", None)
        if lang_ids is not None:
            if lang_ids.dim() == 1 and lang_ids.numel() == bsz:
                lang_ids = lang_ids.unsqueeze(1).expand(bsz, seq_len).reshape(-1)
            # Clamp to valid vocabulary range
            lang_ids = lang_ids.clamp(0, self.num_languages - 1)
            lang_bias = self.lang_embed(lang_ids)
            logits = logits + lang_bias

        scores = logits.softmax(dim=-1)
        topk_weight, topk_idx = torch.topk(scores, k=self.top_k, dim=-1, sorted=False)
        if self.top_k > 1 and self.norm_topk_prob:
            denominator = topk_weight.sum(dim=-1, keepdim=True) + 1e-20
            topk_weight = topk_weight / denominator

        aux_loss = None
        if self.training and self.alpha > 0.0:
            # Standard load-balancing loss
            topk_idx_for_aux = topk_idx.view(bsz, -1)
            mask_ce = F.one_hot(topk_idx_for_aux.view(-1), num_classes=self.n_routed_experts)
            ce = mask_ce.float().mean(0)
            Pi = scores.mean(0)
            fi = ce * self.n_routed_experts
            aux_loss = (Pi * fi).sum() * self.alpha

            # Language-balanced loss
            if lang_ids is not None and self.lang_balanced_weight > 0.0:
                valid_mask = (lang_ids >= 0) & (lang_ids < self.num_languages)
                if valid_mask.any():
                    valid_lang_ids = lang_ids[valid_mask]
                    valid_scores = scores[valid_mask]
                    unique_langs = torch.unique(valid_lang_ids)
                    if unique_langs.numel() > 0:
                        lang_bal_loss = 0.0
                        for lid in unique_langs:
                            lang_mask = (valid_lang_ids == lid)
                            lang_pi = valid_scores[lang_mask].mean(0)
                            lang_bal_loss = lang_bal_loss + ((lang_pi - 1.0 / self.n_routed_experts) ** 2).sum()
                        lang_bal_loss = lang_bal_loss / unique_langs.numel()
                        aux_loss = aux_loss + lang_bal_loss * self.lang_balanced_weight
        return topk_idx, topk_weight, aux_loss


class MoEGateHierarchical(MoEGate):
    """
    Hierarchical Router.
    Each MoE layer learns a depth-conditioned routing prior (``layer_embed``)
    so that deeper layers naturally develop different expert preferences from
    shallow ones — a lightweight hierarchical inductive bias without
    cross-layer state passing.
    """
    def __init__(self, *args, max_layers=64, **kwargs):
        super().__init__(*args, **kwargs)
        self.max_layers = max_layers
        self.layer_embed = nn.Embedding(max_layers, self.n_routed_experts)
        self.layer_embed.weight.data.zero_()
        self.layer_idx = None  # populated externally after instantiation

    def forward(self, hidden_states, **kwargs):
        bsz, seq_len, h = hidden_states.shape
        hidden_states_flat = hidden_states.view(-1, h)
        logits = F.linear(hidden_states_flat, self.weight, None)

        if self.layer_idx is not None:
            depth_bias = self.layer_embed(
                torch.tensor(self.layer_idx, device=logits.device, dtype=torch.long)
            )
            logits = logits + depth_bias.unsqueeze(0)

        scores = logits.softmax(dim=-1)
        topk_weight, topk_idx = torch.topk(scores, k=self.top_k, dim=-1, sorted=False)
        if self.top_k > 1 and self.norm_topk_prob:
            denominator = topk_weight.sum(dim=-1, keepdim=True) + 1e-20
            topk_weight = topk_weight / denominator

        aux_loss = None
        if self.training and self.alpha > 0.0:
            topk_idx_for_aux = topk_idx.view(bsz, -1)
            mask_ce = F.one_hot(topk_idx_for_aux.view(-1), num_classes=self.n_routed_experts)
            ce = mask_ce.float().mean(0)
            Pi = scores.mean(0)
            fi = ce * self.n_routed_experts
            aux_loss = (Pi * fi).sum() * self.alpha
        return topk_idx, topk_weight, aux_loss


class DeepseekMoE_UpAdaptiveRank(DeepseekMoE_Up):
    """
    Adaptive-Rank Residual MoE.
    Each routed expert output is gated by a learnable scalar
    (``adaptive_residual_gates``).  We initialize near +4.0 so that
    sigmoid(4) ~ 0.98; at the start of training the routed experts
    therefore contribute almost their full strength (preserving the
    dense-like init).  During training the scalars can shrink for
    experts that are less important — effectively an adaptive residual
    capacity control.
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.adaptive_residual_gates = nn.Parameter(torch.ones(len(self.experts)) * 4.0)

    def forward(self, hidden_states, **kwargs):
        identity = hidden_states
        orig_shape = hidden_states.shape  # [B, T, C]

        topk_idx, topk_weight, aux_loss = self.gate(hidden_states, **kwargs)

        hidden_states = hidden_states.view(-1, hidden_states.shape[-1])  # [N, C]
        k = topk_idx.size(-1)
        flat_topk_idx = topk_idx.reshape(-1)

        N, H = hidden_states.shape
        hidden_states = hidden_states.repeat_interleave(k, dim=0)  # [N*k, C]
        y = torch.zeros_like(hidden_states)

        dummy_in = hidden_states[:1].detach() * 0.0
        dummy_out = hidden_states.new_zeros(())
        for i, expert in enumerate(self.experts):
            sel = (flat_topk_idx == i)
            gate_scalar = torch.sigmoid(self.adaptive_residual_gates[i])
            if sel.any():
                y[sel] = expert(hidden_states[sel]).to(dtype=y.dtype) * gate_scalar
            else:
                dummy_out = dummy_out + expert(dummy_in).to(dtype=y.dtype).sum() * 0.0 * gate_scalar
        y = y + dummy_out

        y = (y.view(N, k, H) * topk_weight.unsqueeze(-1)).sum(dim=1)  # [N, C]
        y = y.view(*orig_shape)  # [B, T, C]

        self.last_aux_loss = aux_loss if self.training else None

        # if self.n_shared_experts is not None:
        #     y = y + self.shared_experts(identity)
        y = self.shared_experts(identity)
        return y


class _MoEIdSpecStats:
    """
    统计 token_id -> top1_expert 的关联，用于判断“是否按 id 专业化”。

    用稠密矩阵 counts[vocab_size, n_experts] 计数（建议放 CPU）。
    """
    def __init__(self, vocab_size: int, n_experts: int, device="cpu", dtype=torch.int32):
        self.vocab_size = int(vocab_size)
        self.n_experts = int(n_experts)
        self.device = torch.device(device)
        self.dtype = dtype

        self.counts = torch.zeros(self.vocab_size, self.n_experts, device=self.device, dtype=self.dtype)
        self.total = 0  # top1 token 总数

    @torch.no_grad()
    def update_top1(self, token_ids: torch.Tensor, top1_expert: torch.Tensor):
        """
        token_ids:   [N] int64
        top1_expert: [N] int64 in [0, n_experts)
        """
        token_ids = token_ids.reshape(-1).to(torch.long)
        top1_expert = top1_expert.reshape(-1).to(torch.long)
        assert token_ids.numel() == top1_expert.numel()

        token_ids = token_ids.to(self.device)
        top1_expert = top1_expert.to(self.device)

        N = token_ids.numel()
        self.total += int(N)

        ones = torch.ones(N, device=self.device, dtype=self.dtype)
        self.counts.index_put_((token_ids, top1_expert), ones, accumulate=True)

    @torch.no_grad()
    def summary(self, topn_ids=20, topn_experts=3, min_count=50):
        eps = 1e-12
        C = self.counts.to(torch.float64)  # [V, E]
        total = C.sum().item()
        if total <= 0:
            return {"total_top1_tokens": 0}

        # p(id, e)
        p_ie = C / total
        p_i = p_ie.sum(dim=1, keepdim=True)  # [V,1]
        p_e = p_ie.sum(dim=0, keepdim=True)  # [1,E]

        # MI(E;ID) = sum p(id,e) log p(id,e)/(p(id)p(e))
        mi = (p_ie * (torch.log(p_ie + eps) - torch.log(p_i + eps) - torch.log(p_e + eps))).sum().item()

        # H(E|ID): 每个 id 的 expert 分布熵
        p_e_given_i = p_ie / (p_i + eps)  # [V,E]
        H_e_given_i = -(p_e_given_i * torch.log(p_e_given_i + eps)).sum(dim=1)  # [V]
        w_i = p_i.squeeze(1)  # [V]
        mean_H_e_given_i = (w_i * H_e_given_i).sum().item()

        # H(ID|E): 每个 expert 的 id 分布熵（越小越“专”）
        p_i_given_e = p_ie / (p_e + eps)  # [V,E]
        H_i_given_e = -(p_i_given_e * torch.log(p_i_given_e + eps)).sum(dim=0)  # [E]
        mean_H_i_given_e = H_i_given_e.mean().item()

        # effective_experts from marginal p(e)
        p_e_vec = p_e.squeeze(0)
        H_e = -(p_e_vec * torch.log(p_e_vec + eps)).sum().item()
        effective_experts_top1 = math.exp(H_e)

        # 找“最专”的 token ids：H(E|id) 最小且出现次数 >= min_count
        id_counts = C.sum(dim=1)  # [V]
        mask = id_counts >= float(min_count)
        if mask.sum().item() == 0:
            mask = id_counts >= 1.0

        H_masked = H_e_given_i.clone()
        H_masked[~mask] = 1e9
        best_ids = torch.argsort(H_masked)[:topn_ids].tolist()

        most_specialized_ids = []
        for i in best_ids:
            cnt = int(id_counts[i].item())
            if cnt <= 0:
                continue
            top_es = torch.argsort(p_e_given_i[i], descending=True)[:topn_experts].tolist()
            most_specialized_ids.append({
                "id": int(i),
                "count": cnt,
                "H(E|id)": float(H_e_given_i[i].item()),
                "p(e|id)_top": [{"expert": int(e), "pct": float(p_e_given_i[i, e].item())} for e in top_es],
            })

        return {
            "total_top1_tokens": int(total),
            "mi(E;id)_top1": float(mi),                      # 越大：expert 与 id 关联越强（更“按id专业化”）
            "mean_H(E|id)_top1": float(mean_H_e_given_i),    # 越小：每个 id 更固定路由到少数 expert
            "mean_H(id|E)_top1": float(mean_H_i_given_e),    # 越小：每个 expert 覆盖的 id 更集中（更“专”）
            "effective_experts_top1": float(effective_experts_top1),
            "expert_marginal_top1": p_e_vec.detach().cpu(),
            "most_specialized_ids": most_specialized_ids,
        }


def enable_moe_id_specialization_stats(model, vocab_size: int, tokenizer=None, device="cpu",
                                       enabled=True, ignore_special=True, decode_only=True):
    special_ids = set(getattr(tokenizer, "all_special_ids", []) or []) if tokenizer is not None else set()

    for m in model.modules():
        if m.__class__.__name__ == "DeepseekMoE_Up":
            m._moe_id_spec_enabled = bool(enabled)
            m._moe_id_spec_ignore_special = bool(ignore_special)
            m._moe_id_spec_decode_only = bool(decode_only)
            m._moe_id_spec_special_ids = special_ids

            if enabled and (not hasattr(m, "_moe_id_spec_stats")):
                m._moe_id_spec_stats = _MoEIdSpecStats(vocab_size=vocab_size, n_experts=len(m.experts), device=device)



def get_moe_id_specialization_stats(model):
    out = []
    for name, m in model.named_modules():
        if m.__class__.__name__ == "DeepseekMoE_Up" and hasattr(m, "_moe_id_spec_stats"):
            s = m._moe_id_spec_stats.summary()
            s["module_name"] = name
            out.append(s)
    return out


def pretty_print_moe_id_specialization_stats(model, max_layers=None):
    stats = get_moe_id_specialization_stats(model)
    if len(stats) == 0:
        print("No id-specialization stats found. Did you call enable_moe_id_specialization_stats(...)?")
        return

    shown = 0
    for s in stats:
        if s.get("total_top1_tokens", 0) == 0:
            continue
        print(f"\n[{s['module_name']}] id-specialization (strict top1)")
        print(f"  total_top1_tokens={s['total_top1_tokens']}")
        print(f"  MI(E;id)={s['mi(E;id)_top1']:.6f}")
        print(f"  mean_H(E|id)={s['mean_H(E|id)_top1']:.6f}   (lower => more deterministic routing per id)")
        print(f"  mean_H(id|E)={s['mean_H(id|E)_top1']:.6f}   (lower => each expert serves a narrower id set)")
        print(f"  effective_experts_top1={s['effective_experts_top1']:.2f}")
        print(f"  most_specialized_ids(sample)={s['most_specialized_ids'][:5]}")

        shown += 1
        if max_layers is not None and shown >= max_layers:
            break


def save_moe_id_specialization_stats(model, save_path: str):
    stats = get_moe_id_specialization_stats(model)
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)

    if save_path.endswith(".pt"):
        torch.save(stats, save_path)
        return

    if save_path.endswith(".json"):
        def to_jsonable(x):
            if isinstance(x, torch.Tensor):
                return x.detach().cpu().tolist()
            if isinstance(x, dict):
                return {k: to_jsonable(v) for k, v in x.items()}
            if isinstance(x, (list, tuple)):
                return [to_jsonable(v) for v in x]
            return x

        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(to_jsonable(stats), f, ensure_ascii=False, indent=2)
        return

    raise ValueError("save_path must end with .pt or .json")


@torch.no_grad()
def _entropy_from_probs(p: torch.Tensor):
    # p: [E], sum=1
    eps = 1e-12
    p = torch.clamp(p, min=eps)
    H = -(p * torch.log(p)).sum().item()
    ppl = math.exp(H)  # 有效专家数（effective number of experts）
    return H, ppl

class _MoEDecodeStats:
    """
    跨整个 decode 数据集累计的 MoE 路由统计（针对 routed experts）。
    口径：
      - assign_counts: top-k assignment 次数（总量=N_tokens*topk）
      - top1_counts: top1 次数（总量=N_tokens）
    """
    def __init__(self, n_experts: int, device="cpu"):
        self.n_experts = int(n_experts)
        self.device = torch.device(device)

        self.assign_counts = torch.zeros(self.n_experts, dtype=torch.long, device=self.device)
        self.top1_counts = torch.zeros(self.n_experts, dtype=torch.long, device=self.device)

        self.weight_sum = torch.zeros(self.n_experts, dtype=torch.float64, device=self.device)  # 按 assignment 聚合
        self.total_tokens = 0
        self.total_assign = 0
        self.steps = 0

    @torch.no_grad()
    def update(self, topk_idx: torch.Tensor, topk_weight: torch.Tensor):
        # topk_idx/topk_weight: [N,k] (你的 gate 已经 view 成 [B*T, k])
        if topk_idx.dim() != 2:
            topk_idx = topk_idx.reshape(-1, topk_idx.size(-1))
            topk_weight = topk_weight.reshape(-1, topk_weight.size(-1))

        n_tok, k = topk_idx.shape
        self.total_tokens += int(n_tok)
        self.total_assign += int(n_tok * k)
        self.steps += 1

        idx = topk_idx.to(self.device)
        w = topk_weight.to(torch.float64).to(self.device)

        # assignment counts
        flat = idx.reshape(-1)
        self.assign_counts += torch.bincount(flat, minlength=self.n_experts)

        # top1 counts（取每行的第0个；torch.topk(sorted=False)时“第0个不保证最大”，
        # 如果你希望严格最大，请用 argmax(scores) 或 torch.topk(sorted=True)。
        top1 = idx[:, 0]
        self.top1_counts += torch.bincount(top1, minlength=self.n_experts)

        # mean gate weight per expert（按 assignment 累加）
        flat_w = w.reshape(-1)
        self.weight_sum.scatter_add_(0, flat, flat_w)

    @torch.no_grad()
    def summary(self, topn=5):
        eps = 1e-12
        E = self.n_experts
        total_assign = max(self.total_assign, 1)

        counts = self.assign_counts.to(torch.float64)
        mean = counts.mean().item()
        std = counts.std(unbiased=False).item()
        cv = std / (mean + eps)

        max_load = counts.max().item()
        min_load = counts.min().item()
        max_over_mean = max_load / (mean + eps)
        min_over_mean = min_load / (mean + eps)

        # 频率分布
        p = (counts / total_assign).to(torch.float64)
        H, eff = _entropy_from_probs(p)

        # 过载/欠载 expert 数量（阈值可按需改）
        overload_15 = int((counts > 1.5 * mean).sum().item())
        underload_05 = int((counts < 0.5 * mean).sum().item())
        dead = int((counts == 0).sum().item())

        # top/bottom
        top_idx = torch.argsort(self.assign_counts, descending=True)[:topn]
        bot_idx = torch.argsort(self.assign_counts, descending=False)[:topn]

        def pack(idxs):
            out = []
            for i in idxs.tolist():
                c = int(self.assign_counts[i].item())
                out.append({
                    "expert": int(i),
                    "count": c,
                    "pct": float(c / total_assign),
                    "over_mean": float(c / (mean + eps)),
                })
            return out

        denom = torch.clamp(self.assign_counts.to(torch.float64), min=1.0)
        mean_w = (self.weight_sum / denom).to(torch.float64)

        return {
            "n_experts": E,
            "steps": int(self.steps),
            "total_tokens": int(self.total_tokens),
            "total_assign": int(self.total_assign),

            "cv": float(cv),
            "max_over_mean": float(max_over_mean),
            "min_over_mean": float(min_over_mean),

            "overload_experts_gt_1.5x": overload_15,
            "underload_experts_lt_0.5x": underload_05,
            "dead_experts": dead,

            "entropy": float(H),
            "effective_experts": float(eff),   # 越接近 E 越均衡

            "top_experts": pack(top_idx),
            "bottom_experts": pack(bot_idx),

            "assign_counts": self.assign_counts.detach().cpu(),
            "assign_freq": p.detach().cpu(),
            "mean_gate_weight(assign)": mean_w.detach().cpu(),
        }

def pretty_print_moe_stats(model, topn=5):
    """
    解码结束后调用：更直观打印每层 MoE 负载情况。
    依赖 get_moe_decode_stats(model)。
    """
    stats = get_moe_decode_stats(model)
    if len(stats) == 0:
        print("No MoE stats found. Did you call enable_moe_decode_stats(model, enabled=True)?")
        return

    for s in stats:
        name = s.get("module_name", "<unnamed>")
        E = s["n_experts"]
        eff = s.get("effective_experts", None)

        print(f"\n[{name}]")
        if eff is not None:
            print(f"  experts={E}  effective_experts={eff:.2f}/{E}  entropy={s['entropy']:.3f}")
        else:
            print(f"  experts={E}")

        print(f"  total_tokens={s['total_tokens']}  total_assign={s['total_assign']}")
        print(f"  cv={s['cv']:.3f}  max/mean={s['max_over_mean']:.2f}  min/mean={s['min_over_mean']:.2f}")
        print(
            f"  overload(>1.5x)={s['overload_experts_gt_1.5x']}  "
            f"underload(<0.5x)={s['underload_experts_lt_0.5x']}  dead={s['dead_experts']}"
        )

        if "top_experts" in s:
            print(f"  top{topn}: {s['top_experts'][:topn]}")
        if "bottom_experts" in s:
            print(f"  bot{topn}: {s['bottom_experts'][:topn]}")

def save_moe_decode_stats(model, save_path: str):
    """
    解码结束后调用：保存所有 DeepseekMoE_Up 的统计到文件。
    - save_path 以 .pt 结尾：torch.save（推荐，保留 tensor）
    - save_path 以 .json 结尾：json（tensor 转 list）
    """
    stats = get_moe_decode_stats(model)
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)

    if save_path.endswith(".pt"):
        torch.save(stats, save_path)
        return

    if save_path.endswith(".json"):
        def to_jsonable(x):
            if isinstance(x, torch.Tensor):
                return x.detach().cpu().tolist()
            if isinstance(x, dict):
                return {k: to_jsonable(v) for k, v in x.items()}
            if isinstance(x, (list, tuple)):
                return [to_jsonable(v) for v in x]
            return x

        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(to_jsonable(stats), f, ensure_ascii=False, indent=2)
        return

    raise ValueError(f"Unsupported save format: {save_path}. Use .pt or .json")


def enable_moe_decode_stats(model, device="cpu", enabled=True):
    """
    不改解码流程：只要在开始 decode 前调用一次这个函数即可。
    它会给所有 DeepseekMoE_Up 挂上开关和统计容器。
    """
    for m in model.modules():
        if m.__class__.__name__ == "DeepseekMoE_Up":
            m._moe_decode_stats_enabled = bool(enabled)
            if enabled and (not hasattr(m, "_moe_decode_stats")):
                m._moe_decode_stats = _MoEDecodeStats(n_experts=len(m.experts), device=device)


def get_moe_decode_stats(model):
    """
    返回所有 DeepseekMoE_Up 的统计结果（list）。
    """
    out = []
    for name, m in model.named_modules():
        if m.__class__.__name__ == "DeepseekMoE_Up" and hasattr(m, "_moe_decode_stats"):
            s = m._moe_decode_stats.summary()
            s["module_name"] = name
            out.append(s)
    return out


def reset_moe_decode_stats(model):
    """
    可选：重新开始统计（例如多次 decode）。
    """
    for m in model.modules():
        if m.__class__.__name__ == "DeepseekMoE_Up" and hasattr(m, "_moe_decode_stats"):
            dev = m._moe_decode_stats.device
            m._moe_decode_stats = _MoEDecodeStats(n_experts=len(m.experts), device=str(dev))

###############



class Qwen3ASRThinkerTextDecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config: Qwen3ASRConfig, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size

        self.self_attn = Qwen3ASRTextAttention(config=config, layer_idx=layer_idx)

        ######
        self.layer_idx = layer_idx
        moe_interval = getattr(config, "moe_layer_interval", 4)
        self.is_moe_layer = (layer_idx + 1) % moe_interval == 0
        if self.is_moe_layer:
            # 支持每层不同的 expert 数量
            per_layer_experts = getattr(config, "n_routed_experts_per_layer", None)
            layer_n_experts = None
            if isinstance(per_layer_experts, dict) and layer_idx in per_layer_experts:
                layer_n_experts = per_layer_experts[layer_idx]
            layer_n_shared_experts = getattr(config, "n_shared_experts", 1)
            self.mlp = DeepseekMoE_Up(
                config,
                n_routed_experts=layer_n_experts,
                n_shared_experts=layer_n_shared_experts,
            )
        else:
            self.mlp = Qwen3ASRTextMLP(config)
        ######

        # self.mlp = Qwen3ASRTextMLP(config)
        self.input_layernorm = Qwen3ASRTextRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Qwen3ASRTextRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    @deprecate_kwarg("past_key_value", new_name="past_key_values", version="4.58")
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        use_cache: Optional[bool] = False,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        # Self Attention
        hidden_states, _ = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
            cache_position=cache_position,
            position_embeddings=position_embeddings,
            **kwargs,
        )
        hidden_states = residual + hidden_states

        # Fully Connected
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        # hidden_states = self.mlp(hidden_states)
        if self.is_moe_layer:
            hidden_states = self.mlp(hidden_states, **kwargs)
        else:
            hidden_states = self.mlp(hidden_states)

        hidden_states = residual + hidden_states
        return hidden_states


@auto_docstring
class Qwen3ASRPreTrainedModel(PreTrainedModel):
    config: Qwen3ASRConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _skip_keys_device_placement = "past_key_values"
    _supports_flash_attn = True
    _supports_sdpa = True

    _can_compile_fullgraph = True
    _supports_attention_backend = True
    _can_record_outputs = {
        "attentions": Qwen3ASRTextAttention,
    }


@dataclass
class Qwen3ASRThinkerCausalLMOutputWithPast(MoeCausalLMOutputWithPast):
    r"""
    Args:
        rope_deltas (`torch.LongTensor` of shape `(batch_size, )`, *optional*):
            The rope index difference between sequence length and multimodal rope.
    """

    rope_deltas: Optional[torch.LongTensor] = None


def _get_feat_extract_output_lengths(input_lengths):
    """
    Computes the output length of the convolutional layers and the output length of the audio encoder
    """

    input_lengths_leave = input_lengths % 100
    feat_lengths = (input_lengths_leave - 1) // 2 + 1
    output_lengths = ((feat_lengths - 1) // 2 + 1 - 1) // 2 + 1 + (input_lengths // 100) * 13
    return output_lengths


class Qwen3ASRPreTrainedModelForConditionalGeneration(Qwen3ASRPreTrainedModel):
    def _prepare_4d_causal_attention_mask_with_cache_position(
        self,
        attention_mask: torch.Tensor,
        sequence_length: int,
        target_length: int,
        dtype: torch.dtype,
        device: torch.device,
        min_dtype: float,
        cache_position: torch.Tensor,
        batch_size: int,
    ):
        """
        Creates a causal 4D mask of shape `(batch_size, 1, query_length, key_value_length)` from a 2D mask of shape
        `(batch_size, key_value_length)`, or if the input `attention_mask` is already 4D, do nothing.

        Args:
            attention_mask (`torch.Tensor`):
                A 2D attention mask of shape `(batch_size, key_value_length)` or a 4D attention mask of shape `(batch_size, 1, query_length, key_value_length)`.
            sequence_length (`int`):
                The sequence length being processed.
            target_length (`int`):
                The target length: when generating with static cache, the mask should be as long as the static cache, to account for the 0 padding, the part of the cache that is not filled yet.
            dtype (`torch.dtype`):
                The dtype to use for the 4D attention mask.
            device (`torch.device`):
                The device to place the 4D attention mask on.
            min_dtype (`float`):
                The minimum value representable with the dtype `dtype`.
            cache_position (`torch.Tensor`):
                Indices depicting the position of the input sequence tokens in the sequence.
            batch_size (`torch.Tensor`):
                Batch size.
        """
        if attention_mask is not None and attention_mask.dim() == 4:
            # In this case we assume that the mask comes already in inverted form and requires no inversion or slicing.
            causal_mask = attention_mask
        else:
            causal_mask = torch.full(
                (sequence_length, target_length), fill_value=min_dtype, dtype=dtype, device=device
            )
            if sequence_length != 1:
                causal_mask = torch.triu(causal_mask, diagonal=1)
            causal_mask *= torch.arange(target_length, device=device) > cache_position.reshape(-1, 1)
            causal_mask = causal_mask[None, None, :, :].expand(batch_size, 1, -1, -1)
            if attention_mask is not None:
                causal_mask = causal_mask.clone()  # copy to contiguous memory for in-place edit
                mask_length = attention_mask.shape[-1]
                padding_mask = causal_mask[:, :, :, :mask_length] + attention_mask[:, None, None, :]
                padding_mask = padding_mask == 0
                causal_mask[:, :, :, :mask_length] = causal_mask[:, :, :, :mask_length].masked_fill(
                    padding_mask, min_dtype
                )

        return causal_mask


    def get_chunked_index(
        self, token_indices: torch.Tensor, tokens_per_chunk: int, remove_index: int
    ) -> list[tuple[int, int]]:
        """
        Splits token index list into chunks based on token value ranges.

        Given a list of token indices, returns a list of (start, end) index tuples representing
        slices of the list where the token values fall within successive ranges of `t_ntoken_per_chunk`.

        For example, if `t_ntoken_per_chunk` is 1000, the function will create chunks such that:
        - the first chunk contains token values < 1000,
        - the second chunk contains values >= 1000 and < 2000, and so on.

        Parameters:
            token_indices (`torch.Tensor` of shape `(seq_len, )`): A monotonically increasing list of
                                token index values.
            t_ntoken_per_chunk (`int`): Number of tokens per chunk (used as the chunk size threshold).
            remove_index (`int`) An index id to subtract from `token_indices` before chunking

        Returns:
            `list[tuple[int, int]]`: A list of tuples, each representing the start (inclusive)
                                and end (exclusive) indices of a chunk in `token_indices`.
        """

        def _iter():
            i, start_idx = 0, 0  # skip bos token
            current_chunk = 1
            while i < len(token_indices):  # skip eos token
                if token_indices[i] - remove_index >= current_chunk * tokens_per_chunk:
                    yield (start_idx, i)
                    start_idx = i
                    current_chunk += 1
                i += 1
            yield (start_idx, len(token_indices))

        return list(_iter())

    def get_rope_index(
        self,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Calculate the rope index in LLM.

        Explanation:
            Each embedding sequence contains text embedding.

        Args:
            input_ids (`torch.LongTensor` of shape `(batch_size, sequence_length)`):
                Indices of input sequence tokens in the vocabulary. Padding will be ignored by default should you provide
                it.
            attention_mask (`torch.Tensor` of shape `(batch_size, sequence_length)`, *optional*):
                Mask to avoid performing attention on padding token indices. Mask values selected in `[0, 1]`:

                - 1 for tokens that are **not masked**,
                - 0 for tokens that are **masked**.
            audio_seqlens (`torch.LongTensor` of shape `(num_audios)`, *optional*):
                The length of feature shape of each audio in LLM.

        Returns:
            position_ids (`torch.LongTensor` of shape `(3, batch_size, sequence_length)`)
            mrope_position_deltas (`torch.Tensor` of shape `(batch_size)`)
        """
        mrope_position_deltas = []

        position_ids = attention_mask.float().cumsum(-1) - 1
        position_ids.masked_fill_(attention_mask == 0, 1)
        position_ids = position_ids.unsqueeze(0).expand(3, -1, -1).to(attention_mask.device)
        max_position_ids = position_ids.max(0, keepdim=False)[0].max(-1, keepdim=True)[0]
        mrope_position_deltas = max_position_ids + 1 - torch.sum(attention_mask, dim=-1, keepdim=True)

        return position_ids, mrope_position_deltas


class Qwen3ASRAudioAttention(nn.Module):
    """Multi-headed attention from 'Attention Is All You Need' paper"""

    def __init__(self, config):
        super().__init__()
        self.embed_dim = config.d_model
        self.num_heads = config.encoder_attention_heads
        self.dropout = config.attention_dropout
        self.head_dim = self.embed_dim // self.num_heads
        self.num_key_value_groups = 1  # needed for eager attention
        self.config = config

        if (self.head_dim * self.num_heads) != self.embed_dim:
            raise ValueError(
                f"embed_dim must be divisible by num_heads (got `embed_dim`: {self.embed_dim}"
                f" and `num_heads`: {self.num_heads})."
            )
        self.scaling = self.head_dim**-0.5
        self.attention_dropout = 0.0
        self.is_decoder = False
        self.is_causal = False
        self.k_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=True)
        self.v_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=True)
        self.q_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=True)
        self.out_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=True)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor], Optional[tuple[torch.Tensor]]]:
        """Input shape: Batch x Time x Channel"""

        seq_length, _ = hidden_states.size()

        query_states = self.q_proj(hidden_states).reshape(seq_length, self.num_heads, -1)
        key_states = self.k_proj(hidden_states).reshape(seq_length, self.num_heads, -1)
        value_states = self.v_proj(hidden_states).reshape(seq_length, self.num_heads, -1)

        query_states = query_states.transpose(0, 1).unsqueeze(0)
        key_states = key_states.transpose(0, 1).unsqueeze(0)
        value_states = value_states.transpose(0, 1).unsqueeze(0)
        max_seqlen = (cu_seqlens[1:] - cu_seqlens[:-1]).max()

        attention_interface: Callable = eager_attention_forward
        if self.config._attn_implementation != "eager":
            attention_interface = ALL_ATTENTION_FUNCTIONS[self.config._attn_implementation]

        attn_output, _ = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask=attention_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
            cu_seq_lens_q=cu_seqlens,  # pass cu seq lens for FA2
            cu_seq_lens_k=cu_seqlens,
            max_length_q=max_seqlen,
            max_length_k=max_seqlen,
            is_causal=False,
            **kwargs,
        )

        attn_output = attn_output.reshape(seq_length, -1).contiguous()
        attn_output = self.out_proj(attn_output)

        return attn_output


class Qwen3ASRAudioEncoderLayer(GradientCheckpointingLayer):
    def __init__(self, config: Qwen3ASRAudioEncoderConfig):
        super().__init__()
        self.embed_dim = config.d_model
        self.self_attn = Qwen3ASRAudioAttention(config)
        self.self_attn_layer_norm = nn.LayerNorm(self.embed_dim)
        self.dropout = config.dropout
        self.activation_fn = ACT2FN[config.activation_function]
        self.activation_dropout = config.activation_dropout
        self.fc1 = nn.Linear(self.embed_dim, config.encoder_ffn_dim)
        self.fc2 = nn.Linear(config.encoder_ffn_dim, self.embed_dim)
        self.final_layer_norm = nn.LayerNorm(self.embed_dim)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        """
        Args:
            hidden_states (`torch.FloatTensor`): input to the layer of shape `(batch, seq_len, embed_dim)`
            attention_mask (`torch.FloatTensor`): attention mask of size
                `(batch, 1, tgt_len, src_len)` where padding elements are indicated by very large negative values.
            layer_head_mask (`torch.FloatTensor`): mask for attention heads in a given layer of size
                `(encoder_attention_heads,)`.
            output_attentions (`bool`, *optional*):
                Whether or not to return the attentions tensors of all attention layers. See `attentions` under
                returned tensors for more detail.
        """
        residual = hidden_states
        hidden_states = self.self_attn_layer_norm(hidden_states)
        hidden_states = self.self_attn(
            hidden_states=hidden_states,
            cu_seqlens=cu_seqlens,
            attention_mask=attention_mask,
            **kwargs,
        )
        hidden_states = residual + hidden_states
        residual = hidden_states
        hidden_states = self.final_layer_norm(hidden_states)
        hidden_states = self.fc1(hidden_states)
        hidden_states = self.activation_fn(hidden_states)
        hidden_states = self.fc2(hidden_states)
        hidden_states = residual + hidden_states

        if hidden_states.dtype == torch.float16:
            clamp_value = torch.finfo(hidden_states.dtype).max - 1000
            hidden_states = torch.clamp(hidden_states, min=-clamp_value, max=clamp_value)

        outputs = (hidden_states,)

        return outputs


class SinusoidsPositionEmbedding(nn.Module):
    def __init__(self, length, channels, max_timescale=10000):
        super().__init__()
        if channels % 2 != 0:
            raise ValueError("SinusoidsPositionEmbedding needs even channels input")
        log_timescale_increment = np.log(max_timescale) / (channels // 2 - 1)
        inv_timescales = torch.exp(-log_timescale_increment * torch.arange(channels // 2).float())
        scaled_time = torch.arange(length)[:, np.newaxis] * inv_timescales[np.newaxis, :]
        self.register_buffer(
            "positional_embedding",
            torch.cat([torch.sin(scaled_time), torch.cos(scaled_time)], dim=1),
            persistent=False,
        )

    def forward(self, seqlen: int):
        return self.positional_embedding[:seqlen, :]


@auto_docstring(
    custom_intro="""
    Transformer encoder consisting of *config.encoder_layers* self attention layers. Each layer is a
    [`Qwen3ASRAudioEncoderLayer`].
    """
)
class Qwen3ASRAudioEncoder(Qwen3ASRPreTrainedModel):
    config: Qwen3ASRAudioEncoderConfig
    main_input_name = "input_features"
    _no_split_modules = ["Qwen3ASRAudioEncoderLayer"]
    _supports_sdpa = True

    def __init__(self, config: Qwen3ASRAudioEncoderConfig):
        super().__init__(config)
        self.dropout = config.dropout

        embed_dim = config.d_model
        self.num_mel_bins = config.num_mel_bins
        self.max_source_positions = config.max_source_positions
        self.embed_scale = math.sqrt(embed_dim) if config.scale_embedding else 1.0
        self.n_window = config.n_window
        self.positional_embedding = SinusoidsPositionEmbedding(self.max_source_positions, embed_dim)
        self.layers = nn.ModuleList([Qwen3ASRAudioEncoderLayer(config) for _ in range(config.encoder_layers)])
        self.ln_post = nn.LayerNorm(config.d_model)
        self.gradient_checkpointing = False
        self.conv2d1 = nn.Conv2d(1, config.downsample_hidden_size, 3, 2, padding=1)
        self.conv2d2 = nn.Conv2d(config.downsample_hidden_size, config.downsample_hidden_size, 3, 2, padding=1)
        self.conv2d3 = nn.Conv2d(config.downsample_hidden_size, config.downsample_hidden_size, 3, 2, padding=1)
        self.conv_out = nn.Linear(
            config.downsample_hidden_size * ((((config.num_mel_bins + 1) // 2 + 1) // 2 + 1) // 2),
            config.d_model,
            bias=False,
        )
        self.proj1 = nn.Linear(config.d_model, config.d_model)
        self.act = ACT2FN[config.activation_function]
        self.proj2 = nn.Linear(config.d_model, config.output_dim)
        self.n_window_infer = self.config.n_window_infer
        self.conv_chunksize = self.config.conv_chunksize
        # Initialize weights and apply final processing
        self.post_init()

    def _freeze_parameters(self):
        for param in self.parameters():
            param.requires_grad = False
        self._requires_grad = False

    def get_input_embeddings(self) -> nn.Module:
        return self.conv1

    def set_input_embeddings(self, value: nn.Module):
        self.conv1 = value

    def _prepare_attention_mask(self, inputs_tensor: torch.Tensor, cu_seqlens: torch.Tensor) -> torch.Tensor:
        # Flash Attention 2 doesn't need a 4D mask and relies on `cu_seqlens/max_seqlen`
        # NOTE: the created attention masl only approximates the ragged FA2 attention by
        # allowing bidirectional attention within `cu_seqlens` blocks, and not attending between
        # blocks. Though it will not be a 100% match for FA2's `varlen` path
        if self.config._attn_implementation == "flash_attention_2":
            return None

        seq_length = inputs_tensor.shape[0]
        attention_mask = torch.full(
            [1, 1, seq_length, seq_length],
            torch.finfo(inputs_tensor.dtype).min,
            device=inputs_tensor.device,
            dtype=inputs_tensor.dtype,
        )
        for i in range(1, len(cu_seqlens)):
            attention_mask[..., cu_seqlens[i - 1] : cu_seqlens[i], cu_seqlens[i - 1] : cu_seqlens[i]] = 0
        return attention_mask

    @auto_docstring
    def forward(
        self,
        input_features,
        feature_lens=None,
        aftercnn_lens=None,
    ):
        r"""
        feature_lens (`torch.LongTensor` of shape `(batch_size,)`):
            mel length
        aftercnn_lens (`torch.LongTensor` of shape `(batch_size,)`):
            mel length after cnn
        """
        aftercnn_lens = _get_feat_extract_output_lengths(feature_lens)
        chunk_num = torch.ceil(feature_lens / (self.n_window * 2)).long()

        chunk_lengths = torch.tensor(
            [self.n_window * 2] * chunk_num.sum(),
            dtype=torch.long,
            device=feature_lens.device,
        )
        tail_chunk_index = F.pad(chunk_num, (1, 0), value=-1).cumsum(0)[1:]
        chunk_lengths[tail_chunk_index] = feature_lens % (self.n_window * 2)
        chunk_lengths[chunk_lengths == 0] = self.n_window * 2

        chunk_list = input_features.T.split(chunk_lengths.tolist(), dim=0)
        padded_feature = nn.utils.rnn.pad_sequence(chunk_list, batch_first=True).transpose(1, 2)
        feature_lens_after_cnn = _get_feat_extract_output_lengths(chunk_lengths)
        padded_mask_after_cnn = nn.utils.rnn.pad_sequence(
            [torch.ones(length, dtype=torch.bool, device=padded_feature.device) for length in feature_lens_after_cnn],
            batch_first=True,
        )
        padded_feature = padded_feature.unsqueeze(1)
        # Split to chunk to avoid OOM during convolution
        padded_embeds = []
        for chunk in padded_feature.split(self.conv_chunksize, dim=0):
            padded_embed = F.gelu(self.conv2d1(chunk))
            padded_embed = F.gelu(self.conv2d2(padded_embed))
            padded_embed = F.gelu(self.conv2d3(padded_embed))
            padded_embeds.append(padded_embed)
        padded_embed = torch.cat(padded_embeds, dim=0)
        b, c, f, t = padded_embed.size()
        padded_embed = self.conv_out(padded_embed.permute(0, 3, 1, 2).contiguous().view(b, t, c * f))

        positional_embedding = (
            self.positional_embedding.positional_embedding[: padded_embed.shape[1], :]
            .unsqueeze(0)
            .to(padded_embed.dtype)
        )
        padded_embed = padded_embed + positional_embedding
        hidden_states = padded_embed[padded_mask_after_cnn]
        cu_chunk_lens = [0]
        window_aftercnn = padded_mask_after_cnn.shape[-1] * (self.n_window_infer // (self.n_window * 2))
        for cnn_len in aftercnn_lens:
            cu_chunk_lens += [window_aftercnn] * (cnn_len // window_aftercnn)
            remainder = cnn_len % window_aftercnn
            if remainder != 0:
                cu_chunk_lens += [remainder]
        cu_seqlens = torch.tensor(cu_chunk_lens, device=aftercnn_lens.device).cumsum(-1, dtype=torch.int32)

        for encoder_layer in self.layers:
            layer_outputs = encoder_layer(
                hidden_states,
                cu_seqlens,
            )

            hidden_states = layer_outputs[0]

        hidden_states = self.ln_post(hidden_states)
        hidden_states = self.proj1(hidden_states)
        hidden_states = self.act(hidden_states)
        hidden_states = self.proj2(hidden_states)
        return BaseModelOutput(last_hidden_state=hidden_states)

    def padded_and_mask_function(self, tensor_list, tensor_len, padding_value=0, padding_side="right"):
        """
        Pads a sequence of tensors to their maximum length on indicated `padding_side`.
        Then prepares a mask so that pad tokens are not attended to.
        """
        max_len = tensor_len.max()
        dim = tensor_list[0].shape[0]
        padded_tensor = torch.full(
            size=(len(tensor_list), dim, max_len),
            fill_value=padding_value,
            dtype=self.dtype,
            device=tensor_list[0].device,
        )

        batch_mask = torch.zeros(
            (len(tensor_len), max_len),
            dtype=torch.long,
            device=padded_tensor.device,
        )
        for i, length in enumerate(tensor_len):
            batch_mask[i, :length] = 1
            padded_tensor[i, :, :length] = tensor_list[i]

        feature_lens_after_cnn = (tensor_len - 1) // 2 + 1
        max_len_after_cnn = feature_lens_after_cnn.max()
        batch_mask_after_cnn = torch.zeros(
            (len(tensor_len), max_len_after_cnn),
            dtype=torch.long,
            device=padded_tensor.device,
        )
        for i, length in enumerate(feature_lens_after_cnn):
            batch_mask_after_cnn[i, :length] = 1
        return (
            padded_tensor,
            batch_mask.unsqueeze(1),
            batch_mask_after_cnn.bool(),
        )


class Qwen3ASRThinkerTextRotaryEmbedding(nn.Module):
    inv_freq: torch.Tensor  # fix linting for `register_buffer`

    def __init__(self, config: Qwen3ASRConfig, device=None):
        super().__init__()
        if hasattr(config, "rope_scaling") and config.rope_scaling is not None:
            self.rope_type = config.rope_scaling.get("rope_type", "default")
        else:
            self.rope_type = "default"
        self.max_seq_len_cached = config.max_position_embeddings
        self.original_max_seq_len = config.max_position_embeddings

        self.config = config
        self.rope_init_fn = ROPE_INIT_FUNCTIONS[self.rope_type]

        inv_freq, self.attention_scaling = self.rope_init_fn(self.config, device)
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.original_inv_freq = self.inv_freq

        self.mrope_section = config.rope_scaling.get("mrope_section", [24, 20, 20])

    def apply_interleaved_mrope(self, freqs, mrope_section):
        """Apply interleaved MRoPE to 3D rotary embeddings.
        Reorganizes frequency layout from chunked [TTT...HHH...WWW] to
        interleaved [THTHWHTHW...TT], preserving frequency continuity.
        args:
            x: (3, bs, seq_len, head_dim // 2)
            mrope_section: (3,)
        returns:
            x_t: (bs, seq_len, head_dim // 2)
        """
        freqs_t = freqs[0]  # just overwrite the first dimension T
        for dim, offset in enumerate((1, 2), start=1):  # H, W
            length = mrope_section[dim] * 3
            idx = slice(offset, length, 3)
            freqs_t[..., idx] = freqs[dim, ..., idx]
        return freqs_t

    @torch.no_grad()
    @dynamic_rope_update  # power user: used with advanced RoPE types (e.g. dynamic rope)
    def forward(self, x, position_ids):
        # In contrast to other models, Qwen3ASRThinker has different position ids for the grids
        # So we expand the inv_freq to shape (3, ...)
        if position_ids.ndim == 2:
            position_ids = position_ids[None, ...].expand(3, position_ids.shape[0], -1)
        inv_freq_expanded = self.inv_freq[None, None, :, None].float().expand(3, position_ids.shape[1], -1, 1)
        position_ids_expanded = position_ids[:, :, None, :].float()  # shape (3, bs, 1, positions)

        device_type = x.device.type if isinstance(x.device.type, str) and x.device.type != "mps" else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):  # Force float32
            freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(2, 3)
            freqs = self.apply_interleaved_mrope(freqs, self.mrope_section)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos() * self.attention_scaling
            sin = emb.sin() * self.attention_scaling

        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)


class Qwen3ASRThinkerTextMLP(nn.Module):
    def __init__(self, config, intermediate_size=None):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = intermediate_size if intermediate_size is not None else config.intermediate_size
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x):
        down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        return down_proj


@use_kernel_forward_from_hub("RMSNorm")
class Qwen3ASRThinkerTextRMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        """
        Qwen3ASRThinkerTextRMSNorm is equivalent to T5LayerNorm
        """
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)

    def extra_repr(self):
        return f"{tuple(self.weight.shape)}, eps={self.variance_epsilon}"


class Qwen3ASRThinkerTextAttention(nn.Module):
    """Multi-headed attention from 'Attention Is All You Need' paper"""

    def __init__(self, config, layer_idx):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.scaling = self.head_dim**-0.5
        self.attention_dropout = config.attention_dropout
        self.is_causal = True

        self.q_proj = nn.Linear(
            config.hidden_size, config.num_attention_heads * self.head_dim, bias=config.attention_bias
        )
        self.k_proj = nn.Linear(
            config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.attention_bias
        )
        self.v_proj = nn.Linear(
            config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.attention_bias
        )
        self.o_proj = nn.Linear(
            config.num_attention_heads * self.head_dim, config.hidden_size, bias=config.attention_bias
        )
        self.q_norm = Qwen3ASRThinkerTextRMSNorm(
            self.head_dim, eps=config.rms_norm_eps
        )  # unlike olmo, only on the head dim!
        self.k_norm = Qwen3ASRThinkerTextRMSNorm(
            self.head_dim, eps=config.rms_norm_eps
        )  # thus post q_norm does not need reshape
        self.sliding_window = None

    @deprecate_kwarg("past_key_value", new_name="past_key_values", version="4.58")
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor],
        past_key_values: Optional[Cache] = None,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs: Unpack[FlashAttentionKwargs],
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        query_states = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        if past_key_values is not None:
            # sin and cos are specific to RoPE models; cache_position needed for the static cache
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx, cache_kwargs)

        attention_interface: Callable = eager_attention_forward
        if self.config._attn_implementation != "eager":
            attention_interface = ALL_ATTENTION_FUNCTIONS[self.config._attn_implementation]

        attn_output, attn_weights = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
            sliding_window=self.sliding_window,  # diff with Llama
            **kwargs,
        )

        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = self.o_proj(attn_output)
        return attn_output, attn_weights


@auto_docstring(
    custom_intro=(
        "Text part of Qwen3ASRThinker, "
    )
)
class Qwen3ASRThinkerTextModel(Qwen3ASRPreTrainedModel):
    config: Qwen3ASRConfig
    _no_split_modules = ["Qwen3ASRThinkerTextDecoderLayer"]
    config_class = Qwen3ASRConfig
    _can_record_outputs = {
        "hidden_states": Qwen3ASRThinkerTextDecoderLayer,
        "attentions": Qwen3ASRThinkerTextAttention,
    }

    def __init__(self, config: Qwen3ASRConfig):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList(
            [Qwen3ASRThinkerTextDecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.norm = Qwen3ASRTextRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = Qwen3ASRThinkerTextRotaryEmbedding(config)
        self.gradient_checkpointing = False

        # Initialize weights and apply final processing
        self.post_init()

    @check_model_inputs()
    @auto_docstring
    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs: Unpack[FlashAttentionKwargs],
    ) -> Union[tuple, BaseModelOutputWithPast]:
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        # torch.jit.trace() doesn't support cache objects in the output
        if use_cache and past_key_values is None and not torch.jit.is_tracing():
            past_key_values = DynamicCache(config=self.config)

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        if cache_position is None:
            past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
            cache_position = torch.arange(
                past_seen_tokens, past_seen_tokens + inputs_embeds.shape[1], device=inputs_embeds.device
            )

        # the hard coded `3` is for temporal, height and width.
        if position_ids is None:
            position_ids = cache_position.view(1, 1, -1).expand(3, inputs_embeds.shape[0], -1)
        elif position_ids.ndim == 2:
            position_ids = position_ids[None, ...].expand(3, position_ids.shape[0], -1)

        if position_ids.ndim == 3 and position_ids.shape[0] == 4:
            text_position_ids = position_ids[0]
            position_ids = position_ids[1:]
        else:
            text_position_ids = position_ids[0]

        attention_mask = create_causal_mask(
            config=self.config,
            input_embeds=inputs_embeds,
            attention_mask=attention_mask,
            cache_position=cache_position,
            past_key_values=past_key_values,
            position_ids=text_position_ids,
        )

        hidden_states = inputs_embeds

        # create position embeddings to be shared across the decoder layers
        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        # decoder layers
        for layer_idx, decoder_layer in enumerate(self.layers):
            layer_outputs = decoder_layer(
                hidden_states,
                attention_mask=attention_mask,
                position_ids=text_position_ids,
                past_key_values=past_key_values,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
                **kwargs,
            )
            hidden_states = layer_outputs

        hidden_states = self.norm(hidden_states)

        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values,
        )


@auto_docstring(
    custom_intro="""
    The Qwen3ASRThinker model which consists of a audio backbone and a language model.
    """
)
class Qwen3ASRThinkerForConditionalGeneration(Qwen3ASRPreTrainedModelForConditionalGeneration, GenerationMixin):
    config: Qwen3ASRThinkerConfig
    base_model_prefix = "thinker"
    _tied_weights_keys = ["model.embed_tokens.weight", "lm_head.weight"]
    _no_split_modules = [
        "Qwen3ASRAudioEncoderLayer",
        "Qwen3ASRThinkerTextDecoderLayer",
    ]
    _can_record_outputs = {
        "hidden_states": Qwen3ASRThinkerTextDecoderLayer,
        "attentions": Qwen3ASRThinkerTextAttention,
    }

    def __init__(self, config):
        super().__init__(config)
        self.audio_tower = Qwen3ASRAudioEncoder._from_config(config.audio_config)
        self.vocab_size = config.text_config.vocab_size
        self.model = Qwen3ASRThinkerTextModel._from_config(config.text_config)
        if "forced_aligner" in config.model_type:
            self.lm_head = nn.Linear(config.text_config.hidden_size, config.classify_num, bias=False)
        else:
            self.lm_head = nn.Linear(config.text_config.hidden_size, config.text_config.vocab_size, bias=False)
        self.pad_token_id = self.config.pad_token_id if self.config.pad_token_id is not None else -1
        self.rope_deltas = None
        self.post_init()

    def get_input_embeddings(self):
        return self.model.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.model.set_input_embeddings(value)

    def get_audio_features(
        self,
        input_features: torch.FloatTensor,
        feature_attention_mask: Optional[torch.LongTensor] = None,
        audio_feature_lengths: Optional[torch.LongTensor] = None,
    ):
        """
        Encodes audios into continuous embeddings that can be forwarded to the language model.

        Args:
            input_features (`torch.FloatTensor`):
                The tensors corresponding to the input audios.
            feature_attention_mask (`torch.LongTensor`, *optional*):
                Mask to avoid performing attention on padding feature indices. Mask values selected in `[0, 1]`:
            audio_feature_lengths (`torch.LongTensor` of shape `(num_audios)`, *optional*):
                The length of feature shape of each audio in LLM.
        """

        if feature_attention_mask is not None:
            audio_feature_lengths = torch.sum(feature_attention_mask, dim=1)
        else:
            audio_feature_lengths = None
        feature_lens = audio_feature_lengths if audio_feature_lengths is not None else feature_attention_mask.sum(-1)

        # audio encoder do not support batch inference to keep precision
        audio_features = []
        for input_feature, feature_len in zip(input_features, feature_lens):
            audio_output = self.audio_tower(
                input_feature[:, :feature_len],
                feature_lens=feature_len.unsqueeze(0),
            )
            audio_feature = audio_output.last_hidden_state
            audio_features.append(audio_feature)
        audio_features = torch.cat(audio_features, dim=0)

        return audio_features

    def get_placeholder_mask(
        self,
        input_ids: torch.LongTensor,
        inputs_embeds: torch.FloatTensor,
    ):
        """
        Obtains multimodal placeholder mask from `input_ids` or `inputs_embeds`, and checks that the placeholder token count is
        equal to the length of multimodal features. If the lengths are different, an error is raised.
        """
        if input_ids is None:
            special_audio_mask = (
                inputs_embeds
                == self.get_input_embeddings()(
                    torch.tensor(self.config.audio_token_id, dtype=torch.long, device=inputs_embeds.device)
                )
            ).all(-1)
        else:
            special_audio_mask = input_ids == self.config.audio_token_id

        special_audio_mask = special_audio_mask.unsqueeze(-1).expand_as(inputs_embeds).to(inputs_embeds.device)
        return special_audio_mask

    @can_return_tuple
    @auto_docstring
    def forward(
        self,
        input_ids=None,
        input_features=None,
        attention_mask=None,
        feature_attention_mask=None,
        audio_feature_lengths=None,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
        rope_deltas=None,
        labels=None,
        use_cache=None,
        cache_position=None,
        **kwargs,
    ) -> Union[tuple, Qwen3ASRThinkerCausalLMOutputWithPast]:
        r"""
        feature_attention_mask (`torch.Tensor` of shape `(batch_size, feature_sequence_length)`, *optional*):
            Mask to avoid performing attention on padding feature indices. Mask values selected in `[0, 1]`:
            - 1 for tokens that are **not masked**,
            - 0 for tokens that are **masked**.
        audio_feature_lengths (`torch.LongTensor` of shape `(num_audios)`, *optional*):
            The length of feature shape of each audio in LLM.
        rope_deltas (`torch.LongTensor` of shape `(batch_size, )`, *optional*):
            The rope index difference between sequence length and multimodal rope.
        labels (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
            Labels for computing the masked language modeling loss. Indices should either be in `[0, ...,
            config.vocab_size]` or -100 (see `input_ids` docstring). Tokens with indices set to `-100` are ignored
            (masked), the loss is only computed for the tokens with labels in `[0, ..., config.vocab_size]`.
        """

        for m in self.model.modules():
            if m.__class__.__name__ == "DeepseekMoE_Up":
                m._cur_input_ids = input_ids
                m._cur_labels = labels  # shape [B,T]，prompt一般是 -100

        # ph_id = 151676
        # ph_cnt = (input_ids == ph_id).sum(-1)
        # print("placeholder count per sample:", ph_cnt.tolist())
        # # print(f'attention_mask is : {attention_mask.sum(-1)}')

        # print(f'attention_mask is : {attention_mask.sum(-1)}')

        # print("ignore_ratio", (labels == -100).float().mean().item(),
        #     "non_ignore_tokens", (labels != -100).sum(-1).float().mean().item())
        # exit(0)


        # def debug_mm_insert(input_ids, inputs_embeds, attention_mask,
        #                     audio_features, audio_mask,
        #                     pad_id=None, placeholder_id=None, topk_pos=10):
        #     import torch

        #     B, L, D = inputs_embeds.shape
        #     print(f"[inputs_embeds] shape={inputs_embeds.shape} dtype={inputs_embeds.dtype} device={inputs_embeds.device}")
        #     if input_ids is not None:
        #         print(f"[input_ids] shape={input_ids.shape} dtype={input_ids.dtype} device={input_ids.device}")
        #     if attention_mask is not None:
        #         lens = attention_mask.long().sum(-1)
        #         print(f"[attention_mask] lens={lens.tolist()}  (min={lens.min().item()}, max={lens.max().item()})")

        #     print(f"[audio_features] shape={audio_features.shape} numel={audio_features.numel()} dtype={audio_features.dtype} device={audio_features.device}")

        #     print(f"[audio_mask] shape={audio_mask.shape} true_numel={audio_mask.sum().item()}")

        #     # 1) numel 对齐检查
        #     if audio_mask.sum().item() != audio_features.numel():
        #         print(f"[WARN] numel mismatch: mask_true={audio_mask.sum().item()} vs audio_numel={audio_features.numel()}")

        #     # 2) 看每个 sample mask 了多少“token”（而不是元素）
        #     # audio_mask 通常是 [B, L, D]，一个 token 是否被mask：该 token 的任意维是否 True
        #     if audio_mask.dim() == 3:
        #         token_mask = audio_mask.any(dim=-1)          # [B, L]
        #         tokens_per_sample = token_mask.sum(-1)       # [B]
        #         print(f"[audio token slots] tokens_per_sample={tokens_per_sample.tolist()} "
        #             f"(min={tokens_per_sample.min().item()}, max={tokens_per_sample.max().item()})")

        #         # 3) 打印每个 sample 前/后几个被 mask 的位置
        #         for i in range(min(B, 4)):
        #             pos = torch.nonzero(token_mask[i], as_tuple=False).squeeze(-1).tolist()
        #             head = pos[:topk_pos]
        #             tail = pos[-topk_pos:] if len(pos) > topk_pos else pos
        #             print(f"  sample[{i}] masked token positions count={len(pos)} head={head} tail={tail}")

        #             if input_ids is not None and pad_id is not None:
        #                 # 看这些位置在 input_ids 里是什么 token（方便判断是不是占位符+padding）
        #                 vals = input_ids[i, head].tolist() if len(head) else []
        #                 print(f"    input_ids@head={vals} (pad_id={pad_id})")
        #             if input_ids is not None and placeholder_id is not None:
        #                 ph_pos = (input_ids[i] == placeholder_id).nonzero(as_tuple=False).squeeze(-1).tolist()
        #                 print(f"    placeholder positions={ph_pos} (placeholder_id={placeholder_id})")
        #     else:
        #         print("[audio_mask] not 3D; please check get_placeholder_mask output shape.")




        # print(f"input_ids 111 is : {input_ids.size() if input_ids is not None else None}")
        # print(f"inputs_embeds 111 is : {inputs_embeds.size() if inputs_embeds is not None else None}")
        # print(f"attention_mask 111 is : {attention_mask.sum(-1) if attention_mask is not None else None}")

        if inputs_embeds is None:
            # 1. Extract the input embeddings
            inputs_embeds = self.get_input_embeddings()(input_ids)

        # print(f"input_features 222 is : {input_features.size()}")
        # print(f"inputs_embeds 222 is : {inputs_embeds.size() if inputs_embeds is not None else None}")
        # print(f"audio_feature_lengths 222 is : {audio_feature_lengths if audio_feature_lengths is not None else None}")
        # print(f"feature_attention_mask 222 is : {feature_attention_mask.sum(-1) if feature_attention_mask is not None else None}")
        # exit(0)

        # 2. Merge text, audios
        if input_features is not None:
            audio_features = self.get_audio_features(
                input_features,
                feature_attention_mask=feature_attention_mask,
                audio_feature_lengths=audio_feature_lengths,
            )
            # print(f"audio_features is : {audio_features.size()}")
            # print(f"inputs_embeds is : {inputs_embeds.size()}")

            audio_features = audio_features.to(inputs_embeds.device, inputs_embeds.dtype)
            audio_mask = self.get_placeholder_mask(input_ids, inputs_embeds=inputs_embeds)

            # # before insert
            # debug_mm_insert(
            #     input_ids=input_ids,
            #     inputs_embeds=inputs_embeds,
            #     attention_mask=attention_mask,
            #     audio_features=audio_features,
            #     audio_mask=audio_mask,
            #     pad_id=getattr(self.config, "pad_token_id", None),   # 或 tokenizer.pad_token_id
            #     placeholder_id=getattr(self.config, "audio_token_id", None)  # 你若知道占位符id就填
            # )

            inputs_embeds = inputs_embeds.masked_scatter(audio_mask, audio_features)

            # inputs_embeds2 = inputs_embeds.masked_scatter(audio_mask, audio_features)
            # # print(f"audio_mask after is : {audio_mask}")
            # # print(f"inputs_embeds after is : {inputs_embeds.size()}")

            # # after insert: 重点看是否真的被替换了
            # diff = (inputs_embeds2 - inputs_embeds).abs().sum().item()
            # print(f"[after insert] inputs_embeds shape={inputs_embeds2.shape}, total_abs_diff={diff}")
            # inputs_embeds = inputs_embeds2
            # exit(0)

        kwargs["labels"] = labels

        if feature_attention_mask is not None:
            audio_feature_lengths = torch.sum(feature_attention_mask, dim=1)
        else:
            audio_feature_lengths = None

        if attention_mask is not None and position_ids is None:
            if (
                cache_position is None
                or (cache_position is not None and cache_position[0] == 0)
                or self.rope_deltas is None
            ):
                delta0 = (1 - attention_mask).sum(dim=-1).unsqueeze(1)
                position_ids, rope_deltas = self.get_rope_index(
                    attention_mask,
                )
                rope_deltas = rope_deltas - delta0
                self.rope_deltas = rope_deltas
            else:
                batch_size, seq_length = input_ids.shape
                delta = cache_position[0] + self.rope_deltas if cache_position is not None else 0
                position_ids = torch.arange(seq_length, device=input_ids.device)
                position_ids = position_ids.view(1, -1).expand(batch_size, -1)
                position_ids = position_ids.add(delta)
                position_ids = position_ids.unsqueeze(0).expand(3, -1, -1)

        outputs = self.model(
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            cache_position=cache_position,
            **kwargs,
        )

        hidden_states = outputs[0]
        logits = self.lm_head(hidden_states)


        # from .processing_qwen3_asr import Qwen3ASRProcessor
        # processor = Qwen3ASRProcessor.from_pretrained(model_path, fix_mistral_regex=True)
        # processor.tokenizer.padding_side = "left"
        # i = 0
        # lab = labels[i]
        # keep = lab != -100
        # print("non_ignore_len:", keep.sum().item())
        # print("loss_labels:", processor.tokenizer.decode(lab[keep].tolist(), skip_special_tokens=False))

        # inp = input_ids[i]
        # print("input:", processor.tokenizer.decode(inp.tolist(), skip_special_tokens=False))
        # exit(0)

        # print(f"logits is : {logits.size()}")
        # print(f"labels is : {labels.size()}")
        # exit(0)

        loss = None
        if labels is not None:
            loss = self.loss_function(
                logits=logits, labels=labels, vocab_size=self.config.get_text_config().vocab_size
            )

            # Add each MoE layer's load-balancing loss once. ``isinstance``
            # intentionally includes compatible DeepseekMoE_Up subclasses.
            aux_loss_total = sum_load_balancing_losses(
                self.model.modules(),
                DeepseekMoE_Up,
            )
            if aux_loss_total is not None:
                loss = loss + aux_loss_total

        return Qwen3ASRThinkerCausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            past_key_values=outputs.past_key_values,
            rope_deltas=self.rope_deltas,
        )

    def prepare_inputs_for_generation(
        self,
        input_ids,
        past_key_values=None,
        attention_mask=None,
        inputs_embeds=None,
        cache_position=None,
        position_ids=None,
        use_cache=True,
        input_features=None,
        feature_attention_mask=None,
        **kwargs,
    ):
        model_inputs = super().prepare_inputs_for_generation(
            input_ids,
            past_key_values=past_key_values,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            cache_position=cache_position,
            position_ids=position_ids,
            use_cache=use_cache,
            input_features=input_features,
            feature_attention_mask=feature_attention_mask,
            **kwargs,
        )

        model_inputs["position_ids"] = None

        if cache_position[0] != 0:
            model_inputs["input_features"] = None

        return model_inputs


@auto_docstring
class Qwen3ASRThinkerTextPreTrainedModel(PreTrainedModel):
    config = Qwen3ASRConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["Qwen3ASRThinkerTextDecoderLayer"]
    _skip_keys_device_placement = ["past_key_values"]
    _supports_flash_attn = True
    _supports_sdpa = True
    _supports_flex_attn = True
    _can_compile_fullgraph = False  # MoE models don't work with torch.compile (`torch.where(condition)` not supported)
    _supports_attention_backend = True
    _can_record_outputs = {
        "hidden_states": Qwen3ASRThinkerTextDecoderLayer,
        "attentions": Qwen3ASRThinkerTextAttention,
    }
    config_class = Qwen3ASRConfig


class Qwen3ASRForConditionalGeneration(Qwen3ASRPreTrainedModel, GenerationMixin):
    config_class = Qwen3ASRConfig

    def __init__(self, config: Qwen3ASRConfig):
        super().__init__(config)
        self.config = config

        self.thinker = Qwen3ASRThinkerForConditionalGeneration._from_config(config.thinker_config)
        self.post_init()

    def get_support_languages(self):
        return self.config.support_languages

    ########
    def get_input_embeddings(self):
        # 文本侧 embedding
        return self.thinker.model.embed_tokens

    def set_input_embeddings(self, value):
        self.thinker.model.embed_tokens = value
    ########

    @torch.no_grad()
    def generate(
        self,
        input_ids: Optional[torch.Tensor] = None,
        max_new_tokens: int = 4096,
        eos_token_id: int | list[int] = [151645, 151643],
        **kwargs,
    ):
        shared_kwargs = {}
        thinker_kwargs = {
            "max_new_tokens": max_new_tokens,
            "eos_token_id": eos_token_id,
        }

        for key, value in kwargs.items():
            # Process special input values
            if key == "feature_attention_mask":
                thinker_kwargs[key] = value
            elif key in ("input_features", "attention_mask"):
                thinker_kwargs[key] = value
            # Put other key to shared kwargs
            else:
                shared_kwargs[key] = value

        # Merge kwargs
        for key, value in shared_kwargs.items():
            if key not in thinker_kwargs:
                thinker_kwargs[key] = value

        thinker_result = self.thinker.generate(input_ids=input_ids, return_dict_in_generate=True, **thinker_kwargs)

        return thinker_result

########
# @auto_docstring
# class Qwen3ASRForCausalLM(Qwen3ASRPreTrainedModel, GenerationMixin):
#     _tied_weights_keys = ["lm_head.weight"]
#     _tp_plan = {"lm_head": "colwise_rep"}
#     _pp_plan = {"lm_head": (["hidden_states"], ["logits"])}

#     def __init__(self, config):
#         super().__init__(config)
#         self.model = LlamaModel(config)
#         self.vocab_size = config.vocab_size
#         self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

#         # Initialize weights and apply final processing
#         self.post_init()

#     @can_return_tuple
#     @auto_docstring
#     def forward(
#         self,
#         input_ids: Optional[torch.LongTensor] = None,
#         attention_mask: Optional[torch.Tensor] = None,
#         position_ids: Optional[torch.LongTensor] = None,
#         past_key_values: Optional[Cache] = None,
#         inputs_embeds: Optional[torch.FloatTensor] = None,
#         labels: Optional[torch.LongTensor] = None,
#         use_cache: Optional[bool] = None,
#         cache_position: Optional[torch.LongTensor] = None,
#         logits_to_keep: Union[int, torch.Tensor] = 0,
#         **kwargs: Unpack[TransformersKwargs],
#     ) -> CausalLMOutputWithPast:
#         r"""
#         Example:

#         ```python
#         >>> from transformers import AutoTokenizer, LlamaForCausalLM

#         >>> model = LlamaForCausalLM.from_pretrained("meta-llama/Llama-2-7b-hf")
#         >>> tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-2-7b-hf")

#         >>> prompt = "Hey, are you conscious? Can you talk to me?"
#         >>> inputs = tokenizer(prompt, return_tensors="pt")

#         >>> # Generate
#         >>> generate_ids = model.generate(inputs.input_ids, max_length=30)
#         >>> tokenizer.batch_decode(generate_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
#         "Hey, are you conscious? Can you talk to me?\nI'm not conscious, but I can talk to you."
#         ```"""
#         outputs: BaseModelOutputWithPast = self.model(
#             input_ids=input_ids,
#             attention_mask=attention_mask,
#             position_ids=position_ids,
#             past_key_values=past_key_values,
#             inputs_embeds=inputs_embeds,
#             use_cache=use_cache,
#             cache_position=cache_position,
#             **kwargs,
#         )

#         hidden_states = outputs.last_hidden_state
#         # Only compute necessary logits, and do not upcast them to float if we are not computing the loss
#         slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
#         logits = self.lm_head(hidden_states[:, slice_indices, :])

#         loss = None
#         if labels is not None:
#             loss = self.loss_function(logits=logits, labels=labels, vocab_size=self.config.vocab_size, **kwargs)

#         return CausalLMOutputWithPast(
#             loss=loss,
#             logits=logits,
#             past_key_values=outputs.past_key_values,
#             hidden_states=outputs.hidden_states,
#             attentions=outputs.attentions,
#         )
########

__all__ = [
    "Qwen3ASRForConditionalGeneration",
    "Qwen3ASRThinkerTextModel",
    "Qwen3ASRThinkerForConditionalGeneration",
    "Qwen3ASRPreTrainedModel",
    "Qwen3ASRPreTrainedModelForConditionalGeneration",
    "Qwen3ASRThinkerTextPreTrainedModel",
]
