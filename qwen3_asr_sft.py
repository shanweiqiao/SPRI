# coding=utf-8
# Copyright 2026 The Alibaba Qwen team.
# SPDX-License-Identifier: Apache-2.0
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
import argparse
import json
import os
import re
import shutil
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import librosa
import torch
from datasets import load_dataset
from qwen_asr import Qwen3ASRModel
from qwen_asr.core.transformers_backend.configuration_qwen3_asr import Qwen3ASRConfig
from transformers import (GenerationConfig, Trainer, TrainerCallback,
                          TrainingArguments)

######
import random
import numpy as np
import torch.distributed as dist
from torch.utils.data import Dataset
from datasets import load_from_disk, Audio
import io
from prettytable import PrettyTable
import torch
from safetensors.torch import load_file
import math
import torch.nn.init as init
from torch import nn
from collections import defaultdict
from collections import Counter
from datasets import concatenate_datasets, DatasetDict
from spri.partition import (
    PARTITION_STRATEGIES,
    partition_singular_indices,
    validate_expert_grouping,
)
from spri.training import (
    install_routed_gate_up_freeze_hooks,
    remove_routed_gate_up_freeze_hooks,
    routed_gate_up_unfreeze_due,
)

# 正确方向：代码 -> 语言名
CODE_TO_NAME: Dict[str, str] = {
    "en": "English",
    "fr": "French",
    "de": "German",
    "es": "Spanish",
    "ca": "Catalan",
    "it": "Italian",
    "ru": "Russian",
    "zh-CN": "Chinese",
    "pt": "Portuguese",
    "fa": "Persian",
    "et": "Estonian",
    "mn": "Mongolian",
    "nl": "Dutch",
    "tr": "Turkish",
    "ar": "Arabic",
    "sv-SE": "Swedish",
    "lv": "Latvian",
    "sl": "Slovenian",
    "ta": "Tamil",
    "ja": "Japanese",
    "id": "Indonesian",
    "cy": "Welsh",
}

europarl_name = {
  "en": "English",
  "fr": "French",
  "de": "German",
  "pl": "Polish",
  "it": "Italian",
  "es": "Spanish",
  "ro": "Romanian",
  "pt": "Portuguese",
  "nl": "Dutch",
}

seamless_name = {
#   "caA": "Catalan (ca) — Variant A",
#   "enA": "English (en) — Variant A",
#   "caA": "Catalan",
  "enA": "English",
  "eng": "English",
  "est": "Estonian",
  "jpn": "Japanese",
  "mlt": "Maltese",
  "pol": "Polish",
  "slk": "Slovak",
  "swh": "Swahili",
  "tur": "Turkish",
  "ukr": "Ukrainian",
  "urd": "Urdu",
  "vie": "Vietnamese",
}

CODE_TO_NAME.update(europarl_name)
CODE_TO_NAME.update(seamless_name)

def set_seed(seed, rank):
    # Model upcycling must be identical on every distributed rank.  Callers use
    # rank=0 here; Trainer still handles rank-aware data sampling separately.
    seed = seed + rank
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def is_main_process() -> bool:
    # 先用 torch.distributed
    if dist.is_available() and dist.is_initialized():
        return dist.get_rank() == 0
    # 兼容 DeepSpeed/torchrun 环境变量
    return os.environ.get("RANK", "0") == "0"

def rank0_print(*args, **kwargs):
    if is_main_process():
        print(*args, **kwargs)

def count_parameters(model):
    table = PrettyTable(["Modules", "Parameters"])
    total_params = 0
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        # parameter.requires_grad=False
        params = parameter.numel()
        table.add_row([name, params])
        total_params += params
    rank0_print(table)
    rank0_print(f"Total Trainable Params: {total_params}")
    return total_params
######

def patch_outer_forward(model):
    cls = model.__class__
    if getattr(cls, "_forward_patched", False):
        return

    if not hasattr(model, "thinker") or not hasattr(model.thinker, "forward"):
        raise RuntimeError(
            "Cannot patch forward: model has no `.thinker.forward`. "
            "Your qwen3_asr model may be incompatible."
        )

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        input_features=None,
        feature_attention_mask=None,
        labels=None,
        **kwargs,
    ):
        return self.thinker.forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            input_features=input_features,
            feature_attention_mask=feature_attention_mask,
            labels=labels,
            **kwargs,
        )

    cls.forward = forward
    cls._forward_patched = True


_CKPT_RE = re.compile(r"^checkpoint-(\d+)$")


def find_latest_checkpoint(output_dir: str) -> Optional[str]:
    if not output_dir or not os.path.isdir(output_dir):
        return None
    best_step = None
    best_path = None
    for name in os.listdir(output_dir):
        m = _CKPT_RE.match(name)
        if not m:
            continue
        step = int(m.group(1))
        path = os.path.join(output_dir, name)
        if os.path.isdir(path) and (best_step is None or step > best_step):
            best_step = step
            best_path = path
    return best_path


def load_audio(path: str, sr: int = 16000):
    wav, _ = librosa.load(path, sr=sr, mono=True)
    return wav


def build_prefix_messages(prompt: str, audio_array):
    return [
        {"role": "system", "content": prompt or ""},
        {"role": "user", "content": [{"type": "audio", "audio": audio_array}]},
    ]


# def make_preprocess_fn_prefix_only(processor):
#     def _preprocess(ex: Dict[str, Any]) -> Dict[str, Any]:
#         prompt = ex.get("prompt", "")
#         dummy_audio = None
#         prefix_msgs = build_prefix_messages(prompt, dummy_audio)
#         prefix_text = processor.apply_chat_template(
#             [prefix_msgs], add_generation_prompt=True, tokenize=False
#         )[0]
#         return {
#             "prompt": prompt,
#             "audio": ex["audio"],
#             "target": ex["text"],
#             "prefix_text": prefix_text,
#         }

#     return _preprocess

#######
class AudioDataset(Dataset):
    def __init__(self, label_path, processor, dataset_split, max_samples=None, sample_fraction=0.0, seed=42):
        super().__init__()
        self.processor = processor
        self.dataset_split = dataset_split

        full_dataset = load_from_disk(label_path, keep_in_memory=False)

        # 2. Split 映射处理 (保持不变)
        split_map = {"train": "train", "dev": "validation", "validation": "validation", "test": "test"}
        target_split = split_map.get(dataset_split, dataset_split)

        if target_split not in full_dataset:
            available = list(full_dataset.keys())
            found = False
            for k in available:
                if target_split in k:
                    target_split = k
                    found = True
                    break
            if not found:
                raise ValueError(f"Split '{dataset_split}' not found.")

        self.ds = full_dataset[target_split]

        if sample_fraction and sample_fraction > 0:
            if not (0 < sample_fraction <= 1):
                raise ValueError(f"sample_fraction must be in (0, 1], got {sample_fraction}")
            for col in ("src_lang", "tgt_lang"):
                if col not in self.ds.column_names:
                    raise ValueError(f"Column '{col}' is required for per-direction fraction sampling.")

            rng = np.random.default_rng(seed)
            pair2idx = defaultdict(list)
            for i, (src, tgt) in enumerate(zip(self.ds["src_lang"], self.ds["tgt_lang"])):
                pair2idx[f"{src}->{tgt}"].append(i)

            selected = []
            for pair in sorted(pair2idx.keys()):
                idxs = np.array(pair2idx[pair], dtype=np.int64)
                rng.shuffle(idxs)
                take_n = max(1, int(math.floor(len(idxs) * sample_fraction)))
                selected.extend(idxs[:take_n].tolist())

            rng.shuffle(selected)
            self.ds = self.ds.select(selected)
            rank0_print(
                f"[AudioDataset] Per-direction fraction sample {sample_fraction:.4f} "
                f"from '{dataset_split}': selected {len(selected)} samples across {len(pair2idx)} directions"
            )
        elif max_samples is not None:
            def select_balanced_by_lang(ds, max_samples=300, seed=42, shuffle_within_lang=True):
                """
                在 max_samples 限制下，尽量均匀地从每个语向(src_lang->tgt_lang)抽样。
                """
                if max_samples is None or max_samples >= ds.num_rows:
                    return ds
                for col in ("src_lang", "tgt_lang"):
                    if col not in ds.column_names:
                        raise ValueError(f"Column '{col}' is required for balanced sampling.")

                rng = np.random.default_rng(seed)

                lang2idx = defaultdict(list)
                for i, (src, tgt) in enumerate(zip(ds["src_lang"], ds["tgt_lang"])):
                    lang2idx[f"{src}->{tgt}"].append(i)

                langs = sorted(lang2idx.keys())
                if len(langs) == 0:
                    return ds.select([])

                # 2) 每个语言内部打乱（可选）
                if shuffle_within_lang:
                    for lang in langs:
                        idxs = np.array(lang2idx[lang], dtype=np.int64)
                        rng.shuffle(idxs)
                        lang2idx[lang] = idxs.tolist()

                # 3) 计算均匀配额：先给每个语言 base 个，再把剩余按“还有余量的语言”分配
                n_lang = len(langs)
                base = max_samples // n_lang
                rem = max_samples % n_lang

                take = {lang: min(base, len(lang2idx[lang])) for lang in langs}
                remaining_capacity_langs = [lang for lang in langs if len(lang2idx[lang]) > take[lang]]

                # 把 rem 逐个分配给还有余量的语言（循环分配直到 rem 用完或都满）
                j = 0
                while rem > 0 and remaining_capacity_langs:
                    lang = remaining_capacity_langs[j % len(remaining_capacity_langs)]
                    if take[lang] < len(lang2idx[lang]):
                        take[lang] += 1
                        rem -= 1
                    j += 1
                    # 如果某个语言满了，从可分配列表移除（可选优化）
                    remaining_capacity_langs = [l for l in remaining_capacity_langs if take[l] < len(lang2idx[l])]

                # 4) 汇总 index 并 select
                selected = []
                for lang in langs:
                    selected.extend(lang2idx[lang][:take[lang]])

                # 最后整体打乱一下，避免按语言块排列（可选）
                rng.shuffle(selected)

                return ds.select(selected)

            max_samples = min(max_samples, len(self.ds))
            self.ds = select_balanced_by_lang(self.ds, max_samples=max_samples, seed=seed)
            rank0_print(f"[AudioDataset] Balanced-select {len(self.ds)} samples from '{dataset_split}'")

            # def stat_lang_pairs(ds, src_col="src_lang", tgt_col="tgt_lang"):
            #     pairs = [f"{s}->{t}" for s, t in zip(ds[src_col], ds[tgt_col])]
            #     c = Counter(pairs)
            #     print("num_lang_pairs:", len(c))
            #     for k, v in c.most_common(50):
            #         print(k, v)
            #     return c

            # stat_lang_pairs(self.ds)
            # exit(0)
        else:
            # Defensive shuffle for full training: physical Arrow ordering may be
            # language-clustered, and DataLoader shuffle alone only shuffles within
            # each epoch. A dataset-level shuffle breaks language blocks early.
            self.ds = self.ds.shuffle(seed=seed)
            rank0_print(f"[AudioDataset] Shuffled full '{dataset_split}' to break language ordering")

        if "audio" in self.ds.column_names:
            self.ds = self.ds.cast_column("audio", Audio(decode=False))

        print(f"✅ Loaded {dataset_split} (size: {len(self.ds)})")

        # Build language vocabulary for v2-langbal (always prepared; zero overhead if unused)
        self.lang2id = {}
        if "tgt_lang" in self.ds.column_names:
            raw_langs = self.ds["tgt_lang"]
            norm_langs = [self._norm_lang(l) for l in raw_langs]
            unique_langs = sorted(set(norm_langs))
            self.lang2id = {lang: i for i, lang in enumerate(unique_langs)}
            if is_main_process():
                print(f"[AudioDataset] lang vocab ({len(self.lang2id)} langs): {list(self.lang2id.keys())[:10]}...")

    @staticmethod
    def _norm_lang(lang):
        if lang == "zh":
            return "zh-CN"
        if lang == "sv":
            return "sv-SE"
        return lang

    def __getitem__(self, idx):
        # 1. 获取 Raw Item
        item = self.ds[idx]

        # 2. 手动音频解码与重采样 (更可控的内存管理)
        # 你的预处理数据里通常有 'bytes' (二进制) 或 'path' (路径)
        audio_data = item.get("audio")

        waveform = None
        sr = self.processor.feature_extractor.sampling_rate

        # 使用 soundfile 直接从内存读，通常比 datasets 的 wrapper 更轻量
        audio_bytes = audio_data.get("bytes")
        audio_source = io.BytesIO(audio_bytes) if audio_bytes is not None else audio_data.get("path")
        if not audio_source:
            raise ValueError(f"audio sample {idx} has neither embedded bytes nor a readable path")
        wav, orig_sr = librosa.load(audio_source, sr=None, mono=True)

        # 如果需要重采样 (简单的线性插值，或者使用 torchaudio)
        if orig_sr != sr:
            waveform = librosa.resample(wav, orig_sr=orig_sr, target_sr=sr)
        else:
            waveform = wav

        # # librosa.load 返回可能是 np.ndarray
        # if not isinstance(waveform, np.ndarray):
        #     print("BAD TYPE", idx, type(waveform))

        # if isinstance(waveform, np.ndarray):
        #     if waveform.ndim != 1:
        #         print(f"[BAD AUDIO NDIM] idx={idx} shape={waveform.shape} dtype={waveform.dtype} orig_sr={orig_sr}")
        #         # 额外看一下范围/是否为空
        #         print("min/max/len:", np.min(waveform), np.max(waveform), waveform.size)

        # if isinstance(waveform, np.ndarray) and waveform.ndim != 1:
        #     raise ValueError(f"audio ndim != 1 at idx={idx}, shape={waveform.shape}")

        # 3. 文本处理 (保持不变)
        src_lang = item.get("src_lang", "en")
        tgt_lang = item.get("tgt_lang", "de")
        transcript = item["sentence"].strip()
        translation = item["translation"].strip()

        # 兼容处理
        if src_lang == "zh": src_lang = "zh-CN"
        if src_lang == "sv": src_lang = "sv-SE"
        if tgt_lang == "zh": tgt_lang = "zh-CN"
        if tgt_lang == "sv": tgt_lang = "sv-SE"
        src_name = CODE_TO_NAME.get(src_lang, src_lang)
        tgt_name = CODE_TO_NAME.get(tgt_lang, tgt_lang)

        # prompt = f"Translate the {src_name} speech into"
        prompt = ""

        dummy_audio = None
        prefix_msgs = build_prefix_messages(prompt, dummy_audio)
        prefix_text = self.processor.apply_chat_template(
            [prefix_msgs], add_generation_prompt=True, tokenize=False
        )[0]
        # prefix_text = f"<|im_start|>system\n<|im_end|>\n<|im_start|>user\n<|audio_start|><|audio_pad|><|audio_end|><|im_end|>\n<|im_start|>assistant\nTranslate into language {tgt_name} from language {src_name}<asr_text>"
        # prefix_text = f"<|im_start|>system\n<|im_end|>\n<|im_start|>user\n<|audio_start|><|audio_pad|><|audio_end|><|im_end|>\n<|im_start|>assistant\nTranslate the {src_name} speech into {tgt_name}<asr_text><s2tt_text>"
        prefix_text = f"<|im_start|>system\n<|im_end|>\n<|im_start|>user\n<|audio_start|><|audio_pad|><|audio_end|><|im_end|>\n<|im_start|>assistant\nTranslate the {src_name} speech into {tgt_name}<asr_text>"

        lang_id = self.lang2id.get(self._norm_lang(tgt_lang), 0) if self.lang2id else 0
        return {
            "prompt": prompt,
            "audio": waveform,
            "transcript": transcript,
            "translation": translation,
            "prefix_text": prefix_text,
            "lang_id": lang_id,
        }

    def __len__(self):
        return len(self.ds)
#######


# @dataclass
# class DataCollatorForQwen3ASRFinetuning:
#     processor: Any
#     sampling_rate: int = 16000

#     def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
#         audio_paths = [f["audio"] for f in features]
#         prefix_texts = [f["prefix_text"] for f in features]
#         targets = [f["target"] for f in features]

#         eos = self.processor.tokenizer.eos_token or ""
#         full_texts = [pfx + tgt + eos for pfx, tgt in zip(prefix_texts, targets)]
#         audios = [load_audio(p, sr=self.sampling_rate) for p in audio_paths]

#         full_inputs = self.processor(
#             text=full_texts,
#             audio=audios,
#             return_tensors="pt",
#             padding=True,
#             truncation=False,
#         )
#         prefix_inputs = self.processor(
#             text=prefix_texts,
#             audio=audios,
#             return_tensors="pt",
#             padding=True,
#             truncation=False,
#         )

#         prefix_lens = prefix_inputs["attention_mask"].sum(dim=1).tolist()
#         labels = full_inputs["input_ids"].clone()
#         for i, pl in enumerate(prefix_lens):
#             labels[i, :pl] = -100

#         pad_id = self.processor.tokenizer.pad_token_id
#         if pad_id is not None:
#             labels[labels == pad_id] = -100

#         full_inputs["labels"] = labels
#         return full_inputs


######
@dataclass
class DataCollatorForQwen3ASRFinetuning:
    processor: Any
    sampling_rate: int = 16000
    max_len: int = 512

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        # ensure left padding for correct label masking
        self.processor.tokenizer.padding_side = "left"

        """
        ori operations asr
        """
        # audios = [f["audio"] for f in features]
        # prefix_texts = [f["prefix_text"] for f in features]
        # targets = [f["transcript"] for f in features]

        # eos = self.processor.tokenizer.eos_token or ""
        # # full_texts = [pfx + tgt + eos for pfx, tgt in zip(prefix_texts, targets)]
        # full_texts = [pfx + "language English<asr_text>" + tgt + eos for pfx, tgt in zip(prefix_texts, targets)]

        """
        asr + s2tt
        """
        audios = [f["audio"] for f in features]
        prefix_texts = [f["prefix_text"] for f in features]
        transcripts = [f["transcript"] for f in features]
        translations = [f["translation"] for f in features]

        eos = self.processor.tokenizer.eos_token or ""
        # full_texts = [pfx + f"language {src}<asr_text>" + transc + f"language {tgt}<s2tt_text>" + trans + eos for pfx, transc, trans, src, tgt in zip(prefix_texts, transcripts, translations, src_names, tgt_names)]
        # full_texts = [pfx + f"Translate into language {tgt} from language {src}<asr_text>" + transc + f"<s2tt_text>" + trans + eos for pfx, transc, trans, src, tgt in zip(prefix_texts, transcripts, translations, src_names, tgt_names)]
        # full_texts = [pfx + f"Translate into language {tgt} from language {src}<asr_text>" + transc + f"\n" + trans + eos for pfx, transc, trans, src, tgt in zip(prefix_texts, transcripts, translations, src_names, tgt_names)]
        # full_texts = [pfx + transc + "\n" + trans + eos for pfx, transc, trans in zip(prefix_texts, transcripts, translations,)]
        # full_texts = [pfx + trans + eos for pfx, transc, trans in zip(prefix_texts, transcripts, translations,)]
        full_texts = [pfx + transc + "\n" + trans + eos for pfx, transc, trans in zip(prefix_texts, transcripts, translations,)]

        # full_texts = [pfx + transc + eos for pfx, transc in zip(prefix_texts, transcripts)]

        full_inputs = self.processor(
            text=full_texts,
            audio=audios,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=self.max_len,
        )
        prefix_inputs = self.processor(
            text=prefix_texts,
            audio=audios,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=self.max_len,
        )

        labels = full_inputs["input_ids"].clone()
        full_lens = full_inputs["attention_mask"].sum(dim=1)
        prefix_lens = prefix_inputs["attention_mask"].sum(dim=1)

        # for i, pl in enumerate(prefix_lens):
        #     labels[i, :pl] = -100

        # 假设 tokenizer padding_side == "left"
        for i in range(labels.size(0)):
            fl = int(full_lens[i].item())
            pl = int(prefix_lens[i].item())

            labels[i, :self.max_len - fl + pl] = -100

        pad_id = self.processor.tokenizer.pad_token_id

        if pad_id is not None:
            labels[labels == pad_id] = -100

        full_inputs["labels"] = labels

        # lang_ids for v2-langbal (passed through kwargs to MoEGate)
        if any("lang_id" in f for f in features):
            lang_ids = torch.tensor([f.get("lang_id", 0) for f in features], dtype=torch.long)
            full_inputs["lang_ids"] = lang_ids

        return full_inputs
######


class CastFloatInputsTrainer(Trainer):
    def _prepare_inputs(self, inputs):
        inputs = super()._prepare_inputs(inputs)
        model_dtype = getattr(self.model, "dtype", None)
        if model_dtype is not None:
            for k, v in list(inputs.items()):
                if torch.is_tensor(v) and v.is_floating_point():
                    inputs[k] = v.to(dtype=model_dtype)
        return inputs


def copy_required_hf_files_for_qwen_asr(src_dir: str, dst_dir: str):
    os.makedirs(dst_dir, exist_ok=True)
    required = [
        "config.json",
        "generation_config.json",
        "preprocessor_config.json",
        "processor_config.json",
        "tokenizer_config.json",
        "tokenizer.json",
        "special_tokens_map.json",
        "chat_template.json",
        "merges.txt",
        "vocab.json",
    ]
    for fn in required:
        src = os.path.join(src_dir, fn)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(dst_dir, fn))


class MakeEveryCheckpointInferableCallback(TrainerCallback):
    def __init__(self, base_model_path: str):
        self.base_model_path = base_model_path

    def on_save(self, args: TrainingArguments, state, control, **kwargs):
        if args.process_index != 0:
            return control

        ckpt_dir = os.path.join(args.output_dir, f"checkpoint-{state.global_step}")
        if not os.path.isdir(ckpt_dir):
            ckpt_dir = kwargs.get("checkpoint", ckpt_dir)

        copy_required_hf_files_for_qwen_asr(self.base_model_path, ckpt_dir)

        # Save the current model config (which includes MoE overrides) so that
        # decoding loads the correct architecture.
        model = kwargs.get("model")
        if model is not None and hasattr(model, "config"):
            model.config.save_pretrained(ckpt_dir)

        return control


class MoERouterMonitorAndUnfreezeCallback(TrainerCallback):
    """
    Monitors MoE routing stability and progressively unfreezes routed expert gate_proj/up_proj
    for scheme 2/3 by removing zero-grad hooks at a specified training-step ratio.
    """
    def __init__(self, model, svd_scheme, unfreeze_gateup_ratio, router_log_steps, n_routed_experts=8):
        self.model = model
        self.svd_scheme = svd_scheme
        self.unfreeze_ratio = unfreeze_gateup_ratio
        self.router_log_steps = router_log_steps
        self.n_experts = n_routed_experts
        self.trainer = None
        self._step_counter = 0
        self._unfreeze_done = False
        self._router_buffers = defaultdict(lambda: defaultdict(list))

        # For tracking parameter update norms
        self._prev_down_weights = {}
        self._last_logs = {}
        self._jsonl_path = None

        # Skip registering forward hooks to avoid memory accumulation
        # The stats collection was disabled by setting router_log_steps=999999
        # But hooks would still collect data without cleanup, causing memory leak
        self._hooks = []
        # for name, module in model.named_modules():
        #     if module.__class__.__name__ == "MoEGate":
        #         hook = module.register_forward_hook(self._make_gate_hook(name))
        #         self._hooks.append(hook)

    def _make_gate_hook(self, layer_name):
        def hook(module, input, output):
            if not module.training:
                return
            topk_idx, topk_weight, aux_loss = output
            self._router_buffers[layer_name]["topk_idx"].append(topk_idx.detach().cpu())
            self._router_buffers[layer_name]["topk_weight"].append(topk_weight.detach().cpu())
        return hook

    def on_train_begin(self, args, state, control, **kwargs):
        self._jsonl_path = os.path.join(args.output_dir, "router_stats.jsonl")
        self._step_counter = state.global_step
        # Hooks are installed before Trainer restores a checkpoint.  On resume,
        # remove them before the next optimizer step if stage 1 already ended.
        if (not self._unfreeze_done
                and self.svd_scheme in ("dense-residual", "dense-dimslice")
                and routed_gate_up_unfreeze_due(
                    state.global_step,
                    state.max_steps,
                    self.unfreeze_ratio,
                )):
            self._do_unfreeze()
        if is_main_process() and not os.path.exists(self._jsonl_path):
            open(self._jsonl_path, "a", encoding="utf-8").close()
        return control

    def on_log(self, args, state, control, logs=None, **kwargs):
        self._last_logs = logs or {}
        return control

    @staticmethod
    def _gini(arr):
        arr = np.array(arr, dtype=float) + 1e-12
        arr = np.sort(arr)
        n = len(arr)
        cumsum = np.cumsum(arr)
        return (n + 1 - 2 * np.sum(cumsum) / cumsum[-1]) / n

    def on_step_end(self, args, state, control, **kwargs):
        self._step_counter = state.global_step

        # ---- Progressive unfreeze ----
        if (not self._unfreeze_done
                and self.svd_scheme in ("dense-residual", "dense-dimslice")
                and routed_gate_up_unfreeze_due(
                    state.global_step,
                    state.max_steps,
                    self.unfreeze_ratio,
                )):
            self._do_unfreeze()

        # ---- Router stats logging ----
        if state.global_step % self.router_log_steps == 0 and state.global_step > 0:
            self._log_router_stats()

    def _do_unfreeze(self):
        rank0_print(
            f"[RouterMonitor] Step {self._step_counter}: Removing zero-grad hooks on "
            f"routed expert gate_proj/up_proj..."
        )
        removed = remove_routed_gate_up_freeze_hooks(self.model)

        self._unfreeze_done = True
        rank0_print(
            f"[RouterMonitor] Removed {removed} zero-grad hooks. "
            f"Routed expert gate/up are now fully trainable (standard MoE mode)."
        )

    def _log_router_stats(self):
        if not self._router_buffers:
            return

        # ---- Compute average update norm for routed expert down_proj ----
        total_update_norm = 0.0
        count = 0
        curr_weights = {}
        for name, param in self.model.named_parameters():
            if re.search(r"\.experts\.\d+\.down_proj\.weight$", name):
                w = param.detach().cpu()
                if name in self._prev_down_weights:
                    diff = (w - self._prev_down_weights[name]).float().norm().item()
                    total_update_norm += diff
                    count += 1
                curr_weights[name] = w
        avg_update_norm = (total_update_norm / count) if count > 0 else 0.0
        self._prev_down_weights = curr_weights

        n_layers = 0
        avg_entropy = 0.0
        avg_gini = 0.0
        avg_usage = np.zeros(self.n_experts, dtype=float)
        status = "UNFROZEN" if self._unfreeze_done else "FROZEN"

        for layer_name, buf in self._router_buffers.items():
            if not buf["topk_idx"]:
                continue

            all_idx = torch.cat(buf["topk_idx"], dim=0)
            all_weight = torch.cat(buf["topk_weight"], dim=0)

            counts = torch.zeros(self.n_experts, dtype=torch.float64)
            counts.index_add_(
                0,
                all_idx.view(-1).long(),
                torch.ones_like(all_idx.view(-1), dtype=torch.float64),
            )

            if dist.is_available() and dist.is_initialized():
                counts = counts.cuda()
                dist.all_reduce(counts, op=dist.ReduceOp.SUM)
                counts = counts.cpu()

            total = counts.sum().item()
            usage_arr = (counts / (total + 1e-12)).numpy()

            usage_entropy = -np.sum(usage_arr * np.log(usage_arr + 1e-12))
            normalized_entropy = usage_entropy / (np.log(self.n_experts) + 1e-12)
            avg_entropy += normalized_entropy
            n_layers += 1

            gini = self._gini(usage_arr)
            avg_gini += gini
            avg_usage += usage_arr

            w_mean = all_weight.mean().item()
            w_std = all_weight.std().item()
            w_max = all_weight.max().item()

            usage_str = ", ".join([f"E{i}:{usage_arr[i]:.3f}" for i in range(len(usage_arr))])

            rank0_print(
                f"[RouterMonitor] Step={self._step_counter} [{status}] "
                f"Layer={layer_name} Tokens={int(total)} Entropy={normalized_entropy:.3f} "
                f"Gini={gini:.3f} "
                f"Weight(mean={w_mean:.4f},std={w_std:.4f},max={w_max:.4f}) | Usage=[{usage_str}]"
            )

        if n_layers > 0:
            avg_entropy_val = avg_entropy / n_layers
            avg_gini_val = avg_gini / n_layers
            rank0_print(
                f"[RouterMonitor] Step={self._step_counter} [{status}] "
                f"AvgEntropy={avg_entropy_val:.3f} AvgGini={avg_gini_val:.3f} "
                f"AvgUpdateNorm={avg_update_norm:.6f}"
            )

            if is_main_process() and self._jsonl_path:
                loss = self._last_logs.get("loss")
                grad_norm = self._last_logs.get("grad_norm")
                record = {
                    "step": int(self._step_counter),
                    "status": status,
                    "entropy_avg": round(float(avg_entropy_val), 6),
                    "gini_avg": round(float(avg_gini_val), 6),
                    "update_norm_avg": round(float(avg_update_norm), 6),
                    "loss": round(float(loss), 6) if loss is not None else None,
                    "grad_norm": round(float(grad_norm), 6) if grad_norm is not None else None,
                    "usage_avg": [round(float(x), 6) for x in (avg_usage / n_layers).tolist()],
                }
                with open(self._jsonl_path, "a") as f:
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")

        self._router_buffers.clear()
        self._router_buffers = defaultdict(lambda: defaultdict(list))

    def on_train_end(self, args, state, control, **kwargs):
        for hook in self._hooks:
            hook.remove()
        self._prev_down_weights.clear()


# =============================================================================
# v2 Helpers & Callbacks (new code — does not modify existing classes)
# =============================================================================

class _LoRALinear(nn.Module):
    """
    Minimal LoRA wrapper around an nn.Linear layer.
    Freeze the base weight and add trainable low-rank adapters (A, B).
    """
    def __init__(self, base_layer: nn.Linear, r: int, alpha: int):
        super().__init__()
        self.base = base_layer
        self.r = r
        self.alpha = alpha
        self.scaling = alpha / r
        in_f = base_layer.in_features
        out_f = base_layer.out_features
        self.lora_A = nn.Parameter(torch.zeros(in_f, r))
        self.lora_B = nn.Parameter(torch.zeros(r, out_f))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)
        # freeze base
        self.base.weight.requires_grad = False
        if self.base.bias is not None:
            self.base.bias.requires_grad = False

    def forward(self, x):
        return self.base(x) + (x @ self.lora_A @ self.lora_B) * self.scaling


def apply_lora_to_shared_experts(model, r=8, alpha=16):
    """
    Replace gate_proj/up_proj/down_proj inside every shared_experts with LoRA adapters.
    Used by v2-lora-anchor scheme.
    """
    from qwen_asr.core.transformers_backend.modeling_qwen3_asr import DeepseekMoE_Up
    count = 0
    for name, module in model.named_modules():
        if isinstance(module, DeepseekMoE_Up) and module.n_shared_experts is not None:
            mlp = module.shared_experts
            mlp.gate_proj = _LoRALinear(mlp.gate_proj, r, alpha)
            mlp.up_proj   = _LoRALinear(mlp.up_proj,   r, alpha)
            mlp.down_proj = _LoRALinear(mlp.down_proj, r, alpha)
            count += 1
    rank0_print(f"[v2-lora-anchor] Applied LoRA(r={r},alpha={alpha}) to {count} shared_experts.")


class MoERouterMonitorThreeStageUnfreezeCallback(MoERouterMonitorAndUnfreezeCallback):
    """
    Three-stage progressive unfreeze (v2-3stage).
      Stage 1 (0 - stage1_ratio): routed gate/up frozen via zero-grad hooks.
      Stage 2 (stage1_ratio - stage2_ratio): gate/up unfrozen; shared_expert frozen.
      Stage 3 (stage2_ratio - end): shared_expert unfrozen.
    """
    def __init__(self, model, svd_scheme, stage1_ratio, stage2_ratio, router_log_steps, n_routed_experts=8):
        # Parent init with dummy unfreeze_ratio=0 to avoid its single-stage logic firing
        super().__init__(model, svd_scheme, 0.0, router_log_steps, n_routed_experts)
        self.stage1_ratio = stage1_ratio
        self.stage2_ratio = stage2_ratio
        self._stage = 1
        self._unfreeze_gateup_done = False
        self._unfreeze_shared_done = False
        self._unfreeze_done = False

    def on_step_end(self, args, state, control, **kwargs):
        self._step_counter = state.global_step
        max_steps = state.max_steps
        if max_steps <= 0:
            return control

        # Stage 1 -> 2
        if self._stage == 1 and not self._unfreeze_gateup_done:
            threshold = max(1, int(self.stage1_ratio * max_steps))
            if state.global_step >= threshold:
                self._do_unfreeze_gateup()
                self._stage = 2

        # Stage 2 -> 3
        if self._stage == 2 and not self._unfreeze_shared_done:
            threshold = max(1, int(self.stage2_ratio * max_steps))
            if state.global_step >= threshold:
                self._do_unfreeze_shared()
                self._stage = 3

        if state.global_step % self.router_log_steps == 0 and state.global_step > 0:
            self._log_router_stats()

    def _do_unfreeze_gateup(self):
        rank0_print(
            f"[RouterMonitor] Step {self._step_counter}: Stage 1->2 — "
            "removing zero-grad hooks on routed expert gate/up..."
        )
        removed = 0
        if hasattr(self.model, "_gateup_grad_zero_hooks"):
            for handle in self.model._gateup_grad_zero_hooks:
                handle.remove()
                removed += 1
            delattr(self.model, "_gateup_grad_zero_hooks")
        for name, param in self.model.named_parameters():
            if re.search(r"\.experts\.\d+\.(gate_proj|up_proj)", name):
                param.requires_grad = True
        self._unfreeze_gateup_done = True
        self._unfreeze_done = True
        rank0_print(f"[RouterMonitor] Removed {removed} gate/up zero-grad hooks.")

    def _do_unfreeze_shared(self):
        rank0_print(
            f"[RouterMonitor] Step {self._step_counter}: Stage 2->3 — "
            "removing zero-grad hooks on shared_expert..."
        )
        removed = 0
        if hasattr(self.model, "_shared_exp_grad_zero_hooks"):
            for handle in self.model._shared_exp_grad_zero_hooks:
                handle.remove()
                removed += 1
            delattr(self.model, "_shared_exp_grad_zero_hooks")
        for name, param in self.model.named_parameters():
            if "shared_experts" in name:
                param.requires_grad = True
        self._unfreeze_shared_done = True
        rank0_print(f"[RouterMonitor] Removed {removed} shared_expert zero-grad hooks.")



def parse_args():
    p = argparse.ArgumentParser("Qwen3-ASR Finetuning")

    # Paths
    p.add_argument(
        "--model_path",
        type=str,
        required=True,
        help="Local Qwen3-ASR model directory containing model.safetensors.",
    )
    p.add_argument(
        "--train_file",
        type=str,
        required=True,
        help="Hugging Face DatasetDict saved to disk.",
    )
    p.add_argument("--eval_file", type=str, default="")
    p.add_argument("--output_dir", type=str, default="./qwen3-asr-finetuning-out")

    # Audio
    p.add_argument("--sr", type=int, default=16000)

    # Train hyper-params
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--grad_acc", type=int, default=4)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--epochs", type=float, default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log_steps", type=int, default=10)
    p.add_argument("--lr_scheduler_type", type=str, default="linear")
    p.add_argument("--warmup_ratio", type=float, default=0.02)

    # DataLoader
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--pin_memory", type=int, default=1)
    p.add_argument("--persistent_workers", type=int, default=1)
    p.add_argument("--prefetch_factor", type=int, default=2)

    # Save
    p.add_argument("--save_strategy", type=str, default="steps")
    p.add_argument("--save_steps", type=int, default=200)
    p.add_argument("--save_total_limit", type=int, default=5)

    # Resume
    p.add_argument("--resume_from", type=str, default="")
    p.add_argument("--resume", type=int, default=0)

    ### my
    p.add_argument("--logging_steps", type=int, default=0)
    p.add_argument("--report_to", type=str, default="tensorboard")
    p.add_argument("--model_max_length", type=int, default=0)
    p.add_argument("--processor_path", type=str, default="")

    ### SVD MOE Upcycling方案选择
    p.add_argument("--svd_scheme", type=str, default="dense-residual",
                   help='svd-drop: SVD前缀保留+尾部50%%随机drop; svd-group: SVD按能量均等分4组; naive-upcycling: dense FFN直接copy到所有routed experts; dense-residual: dense锚定+SVD微幅残差(渐进解冻); dense-dimslice: dense锚定+维度切片残差(渐进解冻); drop-upcycling: dense列shuffle后50%%重新随机初始化')
    p.add_argument("--load_moe_upcycling", type=int, default=1,
                   help="1=将 dense FFN upcycle 为 MoE；0=保持原 dense 模型结构直接微调。")
    p.add_argument("--svd_prefix_ratio", type=float, default=0.01,
                   help="旧版 svd-group 初始化的 SVD 前缀比例；论文主方法 dense-residual 不使用该参数。")
    p.add_argument("--svd_top_k", type=int, default=2,
                   help="SPRI 分组大小 k；dense-residual 下必须等于模型前向的 num_experts_per_tok。")
    p.add_argument("--num_experts_per_tok", type=int, default=None,
                   help="MoE 每层路由激活的 expert 数量 (top_k)。默认 None 即从 model config 读取。")
    p.add_argument("--disable_shared_expert", type=int, default=0,
                   help="1=MoE层不构造 shared_experts，用于 no-shared ablation。")
    p.add_argument("--drop_upcycling_ratio", type=float, default=0.5,
                   help='drop-upcycling 专用: dense列shuffle后重新随机初始化的比例。0.5=drop一半。')
    p.add_argument("--moe_layer_interval", type=int, default=None,
                   help="MoE层间隔，默认None即从model config读取。如设为2则表示每2层一个MoE层（即%%2）。")
    p.add_argument("--n_routed_experts", type=int, default=None,
                   help="MoE 中 routed expert 的总数，默认None即从model config读取。")
    p.add_argument("--n_routed_experts_per_layer", type=str, default=None,
                   help='JSON字符串，指定每层MoE的expert数量。例如: \'{"1": 8, "3": 16, "5": 32}\'。不传则所有层使用n_routed_experts。')
    p.add_argument("--svd_unfreeze_gateup_ratio", type=float, default=0.1,
                   help="论文两阶段训练：前该比例步数冻结 routed gate_proj/up_proj，之后解冻。")
    p.add_argument("--svd_router_log_steps", type=int, default=10,
                   help="每隔多少步打印一次router稳定性统计信息。")
    p.add_argument("--svd_residual_ratio", type=float, default=1e-3,
                   help="dense-residual/dense-dimslice 的 routed residual Frobenius 范数比例。")
    p.add_argument("--svd_partition_strategy", type=str, default="contiguous",
                   choices=PARTITION_STRATEGIES,
                   help="dense-residual 中奇异向量分组策略。contiguous 为论文主实验默认设置。")
    p.add_argument("--max_steps", type=int, default=0,
                   help="最大训练步数。大于0时覆盖 epochs。用于快速验证。")
    p.add_argument("--max_train_samples", type=int, default=0,
                   help="训练集最大样本数。大于0时从训练集中均匀抽样。用于快速验证。")
    p.add_argument("--train_sample_fraction", type=float, default=0.0,
                   help="低资源实验专用：按每个语向(src_lang->tgt_lang)分别抽取该比例训练样本。大于0时优先于max_train_samples。")

    # ------------------------------------------------------------------
    # v2 Advanced MoE Upcycling Schemes (common prefix: v2-)
    # Supported: v2-lora-anchor, v2-svd-router, v2-3stage,
    #            v2-langbal, v2-hierarchical, v2-adaptive-rank
    # All v2 schemes reuse dense-residual FFN init by default.
    # ------------------------------------------------------------------
    p.add_argument("--v2_lora_rank", type=int, default=8,
                   help="v2-lora-anchor: LoRA rank for shared_expert adapters.")
    p.add_argument("--v2_lora_alpha", type=int, default=16,
                   help="v2-lora-anchor: LoRA scaling alpha.")
    p.add_argument("--v2_stage1_ratio", type=float, default=0.2,
                   help="v2-3stage: ratio of steps with frozen routed gate/up.")
    p.add_argument("--v2_stage2_ratio", type=float, default=0.5,
                   help="v2-3stage: ratio of steps with frozen shared_expert.")
    p.add_argument("--v2_langbal_weight", type=float, default=0.01,
                   help="v2-langbal: weight for per-language usage balancing loss.")
    p.add_argument("--v2_langbal_num_lang", type=int, default=128,
                   help="v2-langbal: language embedding table size.")

    return p.parse_args()


def main():
    args_cli = parse_args()
    if not args_cli.processor_path:
        args_cli.processor_path = args_cli.model_path
    global_rank = dist.get_rank() if dist.is_initialized() else int(os.environ.get("RANK", "0"))
    if torch.cuda.is_available():
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    # Every rank must construct the same upcycled tensors before DDP starts.
    set_seed(args_cli.seed, 0)
    if not 0.0 <= args_cli.svd_unfreeze_gateup_ratio < 1.0:
        raise ValueError("--svd_unfreeze_gateup_ratio must be in [0, 1)")
    if global_rank == 0:
        os.makedirs(args_cli.output_dir, exist_ok=True)
        with open(os.path.join(args_cli.output_dir, "run_args.json"), "w", encoding="utf-8") as f:
            json.dump(vars(args_cli), f, indent=2, sort_keys=True)

    use_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8

    load_moe_upcycling = args_cli.load_moe_upcycling

    # Load config first so we can override moe_layer_interval / n_routed_experts before model instantiation
    model_config = Qwen3ASRConfig.from_pretrained(args_cli.model_path)
    text_cfg = model_config.thinker_config.text_config
    if load_moe_upcycling == 0:
        text_cfg.moe_layer_interval = text_cfg.num_hidden_layers + 1
        text_cfg.n_routed_experts_per_layer = None
        rank0_print(
            f"[Dense Config] load_moe_upcycling=0; disable MoE layers by setting "
            f"moe_layer_interval={text_cfg.moe_layer_interval} before model init"
        )
    elif args_cli.moe_layer_interval is not None:
        text_cfg.moe_layer_interval = args_cli.moe_layer_interval
        rank0_print(f"[MoE Config] Override moe_layer_interval = {text_cfg.moe_layer_interval} before model init")
    if args_cli.n_routed_experts is not None:
        text_cfg.n_routed_experts = args_cli.n_routed_experts
        rank0_print(f"[MoE Config] Override n_routed_experts = {text_cfg.n_routed_experts} before model init")
    if args_cli.num_experts_per_tok is not None:
        text_cfg.num_experts_per_tok = args_cli.num_experts_per_tok
        rank0_print(f"[MoE Config] Override num_experts_per_tok = {text_cfg.num_experts_per_tok} before model init")
    if args_cli.disable_shared_expert:
        text_cfg.n_shared_experts = None
        rank0_print("[MoE Config] disable_shared_expert=1; set n_shared_experts=None before model init")
    if args_cli.n_routed_experts_per_layer is not None:
        # 解析 JSON 字符串，将字符串 key 转为 int key
        per_layer_dict = json.loads(args_cli.n_routed_experts_per_layer)
        text_cfg.n_routed_experts_per_layer = {int(k): v for k, v in per_layer_dict.items()}
        rank0_print(f"[MoE Config] Override n_routed_experts_per_layer = {text_cfg.n_routed_experts_per_layer}")

    if load_moe_upcycling and args_cli.svd_scheme == "dense-residual":
        routing_top_k = int(text_cfg.num_experts_per_tok)
        if args_cli.svd_top_k != routing_top_k:
            raise ValueError(
                "Paper SPRI requires --svd_top_k to equal the model routing "
                f"top-k; got {args_cli.svd_top_k} and {routing_top_k}"
            )
        if getattr(text_cfg, "n_shared_experts", None) != 1:
            raise ValueError("Paper SPRI requires exactly one shared expert")

    asr_wrapper = Qwen3ASRModel.from_pretrained(
        args_cli.model_path,
        config=model_config,
        dtype=torch.bfloat16 if use_bf16 else torch.float16,
        device_map=None,
        processor_path=args_cli.processor_path
    )
    model = asr_wrapper.model

    #######
    all_tensors = load_file(os.path.join(args_cli.model_path, "model.safetensors"), device="cpu")

    svd_scheme = getattr(args_cli, 'svd_scheme', "svd-drop")
    n_experts = getattr(model.config.thinker_config.text_config, "n_routed_experts", 8)
    if load_moe_upcycling:
        per_layer_experts = getattr(model.config.thinker_config.text_config, "n_routed_experts_per_layer", None)
        has_shared_expert = getattr(model.config.thinker_config.text_config, "n_shared_experts", 1) is not None

        def get_layer_n_experts(layer_idx):
            """获取指定层的 expert 数量，支持 per-layer 配置"""
            if isinstance(per_layer_experts, dict) and layer_idx in per_layer_experts:
                return per_layer_experts[layer_idx]
            return n_experts

        """
        直接copy FFN 到 expert
        """
        # need_combined_weights = {}
        # for item_name, tensor in all_tensors.items():
        #     if "gate_proj" in item_name or "up_proj" in item_name or "down_proj" in item_name:
        #         name_split = str(item_name).split(".")
        #         layer_num = int(name_split[3])
        #         # if (layer_num + 1) % 4 == 0:
        #         if 1:
        #             prefix_name = name_split[:5]
        #             last_name = name_split[5:]
        #             for expert_id in range(n_experts):
        #                 tensor_name = ".".join(prefix_name) + ".experts.{}.".format(str(expert_id)) + ".".join(last_name)
        #                 print(f"tensor_name is : {tensor_name}")
        #                 need_combined_weights[tensor_name] = tensor.clone().detach()


        #                 # tensor_name = ".".join(prefix_name) + ".shared_experts." + ".".join(last_name)
        #                 # print(f"tensor_name is : {tensor_name}")
        #                 # need_combined_weights[tensor_name] = tensor.clone().detach()

        #             # 我的gate初始化
        #             # if "up_proj" in item_name:
        #             #     # ====== gate 置零：softmax -> 均匀 1/E；要求 top_k == E ======
        #             #     base = name_split[:5]
        #             #     base.append("gate")
        #             #     base.append("weight")
        #             #     gate_name = ".".join(base)      # MoELinear 内部 gate 的参数名
        #             #     need_combined_weights[gate_name] = torch.zeros(2, tensor.size(1), dtype=tensor.dtype, device=tensor.device)

        #             #     base = name_split[:5]
        #             #     base.append("gate")
        #             #     base.append("expert_scale")
        #             #     gate_name = ".".join(base)      # MoELinear 内部 gate 的参数名
        #             #     need_combined_weights[gate_name] = torch.zeros(2, dtype=tensor.dtype, device=tensor.device)

        #             # deepseekmoe gate初始化
        #             if "up_proj" in item_name:
        #                 # ====== gate 置零：softmax -> 均匀 1/E；要求 top_k == E ======
        #                 base = name_split[:5]
        #                 layer_idx = int(base[3])
        #                 base.append("gate")
        #                 base.append("weight")
        #                 gate_name = ".".join(base)      # MoELinear 内部 gate 的参数名
        #                 weight_tensor = nn.Parameter(torch.empty_like(model.thinker.model.layers[layer_idx].mlp.gate.weight))
        #                 init.kaiming_uniform_(weight_tensor, a=math.sqrt(5))
        #                 need_combined_weights[gate_name] = weight_tensor.to(tensor.device).to(tensor.dtype)

        #         else:
        #             need_combined_weights[item_name] = tensor
        #     else:
        #         need_combined_weights[item_name] = tensor

        """
        SVD FFN
        """
        # need_combined_weights = {}
        # for item_name, tensor in all_tensors.items():
        #     if any(x in item_name for x in ["gate_proj", "up_proj", "down_proj"]):
        #         name_split = item_name.split(".")
        #         layer_num = int(name_split[3])
        #         if (layer_num + 1) % 8 == 0:

        #             prefix_name = name_split[:5]
        #             last_name = name_split[5:]

        #             # ====== gate 置零：softmax -> 均匀 1/E；要求 top_k == E ======
        #             if "up_proj" in item_name:
        #                 base = name_split[:5]
        #                 base.append("gate")
        #                 base.append("weight")
        #                 gate_name = ".".join(base)      # MoELinear 内部 gate 的参数名
        #                 need_combined_weights[gate_name] = torch.zeros(2, tensor.size(1), dtype=tensor.dtype, device=tensor.device)

        #                 base = name_split[:5]
        #                 base.append("gate")
        #                 base.append("expert_scale")
        #                 gate_name = ".".join(base)      # MoELinear 内部 gate 的参数名
        #                 need_combined_weights[gate_name] = torch.zeros(2, dtype=tensor.dtype, device=tensor.device)

        #             """
        #             不分解gate
        #             """
        #             if any(x in item_name for x in ["gate_proj"]):
        #                 expert0_name = ".".join(prefix_name) + f".experts.0." + ".".join(last_name)
        #                 expert1_name = ".".join(prefix_name) + f".experts.1." + ".".join(last_name)
        #                 need_combined_weights[expert0_name] = tensor
        #                 need_combined_weights[expert1_name] = tensor
        #                 continue

        #             """
        #             不执行svd分解
        #             """
        #             # if any(x in item_name for x in ["gate_proj", "up_proj", "down_proj"]):
        #             #     expert0_name = ".".join(prefix_name) + f".experts.0." + ".".join(last_name)
        #             #     expert1_name = ".".join(prefix_name) + f".experts.1." + ".".join(last_name)
        #             #     need_combined_weights[expert0_name] = tensor
        #             #     need_combined_weights[expert1_name] = tensor
        #             #     continue

        #             tensor_device = tensor.device

        #             # 进行SVD分解
        #             U, S, Vh = torch.linalg.svd(tensor.cuda().double(), full_matrices=False)
        #             cumulative_energy = torch.cumsum(S, dim=0)
        #             total_energy = S.sum()
        #             half_energy = total_energy / 2

        #             # 自动找平衡点
        #             rank = torch.argmin(torch.abs(cumulative_energy - half_energy)).item() + 1

        #             # # 分解前半部分
        #             # U1 = U[:, :rank]
        #             # S1 = torch.diag(S[:rank])
        #             # Vh1 = Vh[:rank, :]
        #             # W1 = U1 @ S1 @ Vh1  # expert.0

        #             # # 分解后半部分
        #             # U2 = U[:, rank:]
        #             # S2 = torch.diag(S[rank:])
        #             # Vh2 = Vh[rank:, :]
        #             # W2 = U2 @ S2 @ Vh2  # expert.1

        #             W1 = (U[:, :rank] * S[:rank].unsqueeze(0)) @ Vh[:rank, :]
        #             W2 = (U[:, rank:] * S[rank:].unsqueeze(0)) @ Vh[rank:, :]

        #             # 分别保存
        #             expert0_name = ".".join(prefix_name) + f".experts.0." + ".".join(last_name)
        #             expert1_name = ".".join(prefix_name) + f".experts.1." + ".".join(last_name)

        #             need_combined_weights[expert0_name] = W1.to(tensor.dtype).to(tensor_device)
        #             need_combined_weights[expert1_name] = W2.to(tensor.dtype).to(tensor_device)

        #             # 验证误差
        #             error = (torch.linalg.norm((W1 + W2).double() - tensor.cuda().double())
        #                     / torch.linalg.norm(tensor.cuda().double())).item()
        #             rank0_print(f"[{item_name}] rank split: {rank}/{S.size(0)} | recon error: {error:.2e}")

        #         else:
        #             need_combined_weights[item_name] = tensor
        #     else:
        #         need_combined_weights[item_name] = tensor

        """
        SVD FFN keep main
        """
        # def build_multi_experts_from_svd(
        #     tensor: torch.Tensor,
        #     num_experts: int,
        #     tau_keep: float = 0.55,    # 阈值1：共享前缀能量占比
        #     tau_total: float = 0.85,   # 阈值2：每个expert最终能量占比（前缀+剩余未drop）
        #     drop_ratio: float = 0.5,   # 每个expert在“尾部集合”里随机drop的比例
        #     seed: int = 0,             # 用于复现；每个expert会用 seed+expert_id
        # ):
        #     """
        #     返回: weights(list[Tensor]), meta(dict)
        #     - 每个 expert 权重 = 前缀必保留 + 尾部随机保留（尾部随机drop不同）
        #     - 使用 sum(S) 作为“能量”度量（与你当前代码一致）
        #     """
        #     assert num_experts >= 1
        #     assert 0 < tau_keep <= tau_total <= 1.0
        #     assert 0.0 <= drop_ratio < 1.0

        #     device, dtype = tensor.device, tensor.dtype
        #     X = tensor.cuda().double()
        #     U, S, Vh = torch.linalg.svd(X, full_matrices=False)

        #     total = S.sum()
        #     cum = torch.cumsum(S, dim=0)

        #     # 共享前缀：最小 r 使得 sum(S[:r])/sum(S) >= tau_keep
        #     r_keep = int(torch.searchsorted(cum, tau_keep * total).item()) + 1
        #     r_keep = min(r_keep, S.numel())
        #     idx_prefix = torch.arange(0, r_keep, device=S.device)

        #     idx_tail = torch.arange(r_keep, S.numel(), device=S.device)

        #     prefix_sum = S[idx_prefix].sum()
        #     need_total = tau_total * total
        #     required_from_tail = torch.clamp(need_total - prefix_sum, min=0.0)

        #     # 如果尾部总能量都不足以达到 tau_total，则每个expert只能全保留尾部（无法drop）
        #     tail_sum = S[idx_tail].sum() if idx_tail.numel() > 0 else torch.tensor(0.0, device=S.device)
        #     force_keep_all_tail = (prefix_sum + tail_sum < need_total) or (idx_tail.numel() == 0)

        #     weights = []
        #     kept_tail_counts = []
        #     final_energy_ratios = []

        #     for e in range(num_experts):
        #         if force_keep_all_tail:
        #             idx_tail_keep = idx_tail
        #         else:
        #             # 1) 对尾部随机打乱，每个expert不同随机性
        #             # 固定用 CPU generator + CPU randperm，避免 generator/device 兼容性问题
        #             g = torch.Generator(device='cpu')
        #             g.manual_seed(seed + e)
        #             # 在 CPU 上生成随机排列
        #             rp = torch.randperm(idx_tail.numel(), generator=g, device='cpu')
        #             # 把 idx_tail 搬到 CPU 上做 gather，然后再搬回原 device
        #             perm = idx_tail.to('cpu')[rp].to(idx_tail.device)

        #             # 2) 先按drop_ratio随机drop（在perm顺序里drop前N个）
        #             target_drop_n = int(drop_ratio * perm.numel())
        #             drop_mask = torch.zeros(perm.numel(), dtype=torch.bool, device=S.device)
        #             drop_mask[:target_drop_n] = True
        #             dropped = perm[drop_mask]
        #             kept = perm[~drop_mask]

        #             # 3) 若 kept 的尾部能量不足 required_from_tail，则从 dropped 中按奇异值大优先补回
        #             kept_energy = S[kept].sum()
        #             if kept_energy < required_from_tail:
        #                 need = required_from_tail - kept_energy
        #                 dropped_sorted = dropped[torch.argsort(S[dropped], descending=True)]
        #                 acc = torch.tensor(0.0, device=S.device)
        #                 add_list = []
        #                 for j in range(dropped_sorted.numel()):
        #                     add_list.append(dropped_sorted[j].item())
        #                     acc = acc + S[dropped_sorted[j]]
        #                     if acc >= need:
        #                         break
        #                 add_idx = torch.tensor(add_list, dtype=torch.long, device=S.device) if len(add_list) > 0 else torch.empty(0, dtype=torch.long, device=S.device)
        #                 idx_tail_keep = torch.cat([kept, add_idx], dim=0)
        #             else:
        #                 idx_tail_keep = kept

        #         # expert 的最终奇异值索引 = 共享前缀 + 各自尾部保留
        #         idx = torch.cat([idx_prefix, idx_tail_keep], dim=0)

        #         W = (U[:, idx] * S[idx].unsqueeze(0)) @ Vh[idx, :]
        #         W = W.to(dtype).to(device)
        #         weights.append(W)

        #         kept_tail_counts.append(int(idx_tail_keep.numel()))
        #         final_energy_ratios.append(((S[idx_prefix].sum() + (S[idx_tail_keep].sum() if idx_tail_keep.numel() > 0 else 0.0)) / total).item())

        #     meta = {
        #         "r_keep": int(r_keep),
        #         "prefix_energy_ratio": (prefix_sum / total).item(),
        #         "force_keep_all_tail": bool(force_keep_all_tail),
        #         "kept_tail_counts": kept_tail_counts,
        #         "final_energy_ratios": final_energy_ratios,
        #     }
        #     return weights, meta

        # need_combined_weights = {}
        # for item_name, tensor in all_tensors.items():
        #     if any(x in item_name for x in ["gate_proj", "up_proj", "down_proj"]):
        #         name_split = item_name.split(".")
        #         layer_num = int(name_split[3])
        #         if (layer_num + 1) % 4 == 0:

        #             prefix_name = name_split[:5]
        #             last_name = name_split[5:]

        #             expert_name = ".".join(prefix_name) + f".shared_experts." + ".".join(last_name)
        #             need_combined_weights[expert_name] = tensor.clone().detach()

        #             # ====== gate 置零：softmax -> 均匀 1/E；要求 top_k == E ======
        #             if "up_proj" in item_name:
        #                 base = name_split[:5]
        #                 base.append("gate")
        #                 base.append("weight")
        #                 gate_name = ".".join(base)      # MoELinear 内部 gate 的参数名
        #                 need_combined_weights[gate_name] = torch.zeros(n_experts, tensor.size(1), dtype=tensor.dtype, device=tensor.device)

        #             """
        #             不分解gate
        #             """
        #             if any(x in item_name for x in ["gate_proj"]):
        #                 for e in range(n_experts):
        #                     expert_name = ".".join(prefix_name) + f".experts.{e}." + ".".join(last_name)
        #                     need_combined_weights[expert_name] = tensor
        #                 continue

        #             tensor_device = tensor.device

        #             # 进行SVD分解
        #             U, S, Vh = torch.linalg.svd(tensor.cuda().double(), full_matrices=False)
        #             cumulative_energy = torch.cumsum(S, dim=0)
        #             total_energy = S.sum()
        #             half_energy = total_energy / 2

        #             Ws, meta = build_multi_experts_from_svd(
        #                 tensor,
        #                 num_experts=n_experts,
        #                 tau_keep=0.6,
        #                 tau_total=0.9,
        #                 drop_ratio=0.5,
        #                 seed=layer_num * 1000,  # 每层不同
        #             )

        #             for e in range(n_experts):
        #                 expert_name = ".".join(prefix_name) + f".experts.{e}." + ".".join(last_name)
        #                 need_combined_weights[expert_name] = Ws[e]

        #             rank0_print(
        #                 f"[{item_name}] r_keep={meta['r_keep']} | prefix={meta['prefix_energy_ratio']:.3f} | "
        #                 f"force_keep_all_tail={meta['force_keep_all_tail']} | "
        #                 f"kept_tail(avg)={sum(meta['kept_tail_counts'])/len(meta['kept_tail_counts']):.1f} | "
        #                 f"final(avg)={sum(meta['final_energy_ratios'])/len(meta['final_energy_ratios']):.3f}"
        #             )

        #         else:
        #             need_combined_weights[item_name] = tensor
        #     else:
        #         need_combined_weights[item_name] = tensor

        """
        ========================================
        三种SVD MOE Upcycling方案
        ========================================
        方案1: 1%→shared expert, 99%分组
               - shared_expert = 前1%奇异向量
               - 每组2个expert，共同持有完整99%
               - 选择同组2个expert时 ≈ Dense
        方案2: 1%+99%嵌入每个expert（类似SD-MoE）
               - 每个expert = shared(1%) + unique(99%)
               - 梯度解耦更新（这里只实现初始化）
        方案3: 分层shared
               - 第一层: 1% → shared expert
               - 第二层: 99% → 分为多组
        ========================================
        """

        def build_multi_experts_scheme1(
            tensor: torch.Tensor,
            num_experts: int,
            top_k: int = 2,
            prefix_ratio: float = 0.01,
            match_fro_norm: bool = True,
            seed: int = 0,
        ):
            """
            方案1: 1%→shared expert, 99%分组
            - shared_expert: 前prefix_ratio的奇异向量
            - 剩余99%分为num_experts/top_k组，每组2个expert共同持有完整99%
            - 选择同组top_k个expert时 ≈ Dense
            """
            device, dtype = tensor.device, tensor.dtype
            X = tensor.cuda().double()
            U, S, Vh = torch.linalg.svd(X, full_matrices=False)

            total = S.sum()
            cum = torch.cumsum(S, dim=0)

            # 共享前缀：前prefix_ratio的能量
            r_keep = int(torch.searchsorted(cum, prefix_ratio * total).item()) + 1
            r_keep = min(r_keep, S.numel())
            idx_prefix = torch.arange(0, r_keep, device=S.device)
            idx_tail = torch.arange(r_keep, S.numel(), device=S.device)

            # dense的F范数
            dense_frob = torch.linalg.norm(tensor.float(), ord='fro').to(device)

            # 构造shared_expert: 只保留前prefix_ratio
            W_shared = (U[:, idx_prefix] * S[idx_prefix].unsqueeze(0)) @ Vh[idx_prefix, :]
            W_shared = W_shared.to(dtype).to(device)
            if match_fro_norm:
                w_frob = torch.linalg.norm(W_shared.float(), ord='fro').to(device)
                scale = (dense_frob * prefix_ratio / (w_frob + 1e-12)).to(dtype=W_shared.dtype)
                W_shared = W_shared * scale

            # 构造unique experts: 完整尾部99%，但每组内两个expert完全相同
            # 不同组之间使用不同的随机扰动来区分
            num_groups = num_experts // top_k  # 8个expert，top-2选择 → 4组
            weights = []

            for g in range(num_groups):
                # 为每组生成不同的随机扰动
                torch.manual_seed(seed + g * 1000)
                noise = torch.randn_like(tensor, device=device, dtype=X.dtype) * 1e-4

                # 每组内的expert完全相同（都是完整尾部 + 随机扰动）
                for _ in range(top_k):
                    W_tail = (U[:, idx_tail] * S[idx_tail].unsqueeze(0)) @ Vh[idx_tail, :]
                    W_tail = W_tail.to(dtype).to(device)
                    # 添加组内独特的扰动来区分不同组
                    W_tail = W_tail + noise.to(dtype)
                    if match_fro_norm:
                        w_frob = torch.linalg.norm(W_tail.float(), ord='fro').to(device)
                        scale = (dense_frob * (1 - prefix_ratio) / (w_frob + 1e-12)).to(dtype=W_tail.dtype)
                        W_tail = W_tail * scale
                    weights.append(W_tail)

            meta = {
                "scheme": 1,
                "r_keep": int(r_keep),
                "prefix_energy_ratio": (S[idx_prefix].sum() / total).item(),
                "num_groups": num_groups,
            }
            return W_shared, weights, meta

        def build_multi_experts_scheme2(
            dense_tensor: torch.Tensor,
            num_experts: int,
            top_k: int = 2,
            match_fro_norm: bool = True,
            seed: int = 0,
            residual_ratio: float = 1e-3,
            partition_strategy: str = "contiguous",
        ):
            """
            Dense-Anchored Residual (Scheme 2):
            - shared_expert down_proj = dense_down (copied outside this func)
            - routed_expert_i down_proj = residual_i from SVD tail subspaces

            Freeze routed gate/up to dense; only down_proj is trainable.
            At init: shared(dense) + sum(w_i * residual_i) ≈ dense, loss ≈ baseline.
            """
            device, dtype = dense_tensor.device, dense_tensor.dtype

            num_groups = validate_expert_grouping(num_experts, top_k)

            # Run the expensive decomposition on this process's local GPU.  An
            # unqualified ``.cuda()`` sends every torchrun rank to cuda:0.
            svd_device = (
                torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
                if torch.cuda.is_available()
                else dense_tensor.device
            )
            X = dense_tensor.to(device=svd_device, dtype=torch.float64)
            U, S, Vh = torch.linalg.svd(X, full_matrices=False)

            dense_frob = torch.linalg.norm(
                dense_tensor.to(device=svd_device, dtype=torch.float32),
                ord='fro',
            )
            target_residual_frob = dense_frob * residual_ratio

            chunks = partition_singular_indices(
                S,
                num_groups=num_groups,
                strategy=partition_strategy,
                seed=seed,
            )

            weights = []

            for g in range(num_groups):
                idx_g = chunks[g]

                # Extract this group's subspace from SVD
                W_g = (U[:, idx_g] * S[idx_g].unsqueeze(0)) @ Vh[idx_g, :]

                if match_fro_norm:
                    frob_g = torch.linalg.norm(W_g, ord='fro')
                    W_g = W_g * (
                        target_residual_frob / (frob_g + 1e-12)
                    ).to(dtype=W_g.dtype)

                for expert_offset in range(top_k):
                    # Tiny deterministic perturbations distinguish experts that
                    # share a subspace.  This follows W_i = alpha_g R_g + eps_i:
                    # scale the group residual first, then add epsilon.
                    generator = torch.Generator(device=W_g.device)
                    generator.manual_seed(seed + g * top_k + expert_offset)
                    noise = torch.randn(
                        W_g.shape,
                        generator=generator,
                        device=W_g.device,
                        dtype=W_g.dtype,
                    ) * 1e-5
                    weights.append((W_g + noise).to(device=device, dtype=dtype))

            meta = {
                "scheme": 2,
                "num_groups": num_groups,
                "residual_ratio": residual_ratio,
                "partition_strategy": partition_strategy,
            }
            return weights, meta

        def build_multi_experts_scheme3(
            dense_tensor: torch.Tensor,
            num_experts: int,
            top_k: int = 2,
            match_fro_norm: bool = True,
            seed: int = 0,
            residual_ratio: float = 1e-3,
            residual_rank: int = 16,
        ):
            """
            Dimension-Sliced Residual (Scheme 3):
            - shared_expert down_proj = dense_down (copied outside this func)
            - routed_expert_i down_proj = residual_i from hidden-dimension blocks

            Freeze routed gate/up to dense; only down_proj is trainable.
            Divide hidden output dimension into num_groups blocks.
            Each group adds a low-rank perturbation to its block.
            At init: shared(dense) + sum(w_i * residual_i) ≈ dense, loss ≈ baseline.
            """
            device, dtype = dense_tensor.device, dense_tensor.dtype
            hidden_size, intermediate_size = dense_tensor.shape

            num_groups = num_experts // top_k
            block_h = hidden_size // num_groups

            dense_frob = torch.linalg.norm(dense_tensor.float(), ord='fro').to(device)
            target_residual_frob = dense_frob * residual_ratio

            weights = []

            for g in range(num_groups):
                start = g * block_h
                end = start + block_h

                # Low-rank perturbation for this block: A [block_h, r] @ B [intermediate_size, r].T
                torch.manual_seed(seed + g * 1000)
                A = torch.randn(block_h, residual_rank, dtype=torch.float64, device=device) * 1e-3
                B = torch.randn(intermediate_size, residual_rank, dtype=torch.float64, device=device) * 1e-3
                block_residual = (A @ B.T).to(dtype).to(device)  # [block_h, intermediate_size]

                # Full matrix with only this block non-zero
                W_g = torch.zeros(hidden_size, intermediate_size, dtype=dtype, device=device)
                W_g[start:end, :] = block_residual

                if match_fro_norm:
                    frob_g = torch.linalg.norm(W_g.float(), ord='fro').to(device)
                    scale = target_residual_frob / (frob_g + 1e-12)
                    W_g = W_g * scale.to(dtype=W_g.dtype)

                for _ in range(top_k):
                    noise = torch.randn_like(W_g) * 1e-5
                    weights.append((W_g + noise).to(dtype))

            meta = {
                "scheme": 3,
                "num_groups": num_groups,
                "block_h": block_h,
                "residual_rank": residual_rank,
                "residual_ratio": residual_ratio,
            }
            return weights, meta


        # ========================================
        # 原始方案（保持兼容）
        # ========================================
        def build_multi_experts_from_svd(
            tensor: torch.Tensor,
            num_experts: int,
            tau_keep: float = 0.55,    # 阈值1：共享前缀能量占比
            tau_total: float = 0.85,   # 阈值2：每个expert最终能量占比（前缀+剩余未drop）
            drop_ratio: float = 0.5,   # 每个expert在“尾部集合”里随机drop的比例
            seed: int = 0,             # 用于复现；每个expert会用 seed+expert_id
            match_fro_norm: bool = True,  # 新增：对齐每个expert矩阵F范数到dense
        ):
            """
            返回: weights(list[Tensor]), meta(dict)
            - 每个 expert 权重 = 前缀必保留 + 尾部随机保留（尾部随机drop不同）
            - 使用 sum(S) 作为“能量”度量（与你当前代码一致）
            - 新增：对每个 expert 的 W 做 Frobenius norm 对齐，稳定幅值
            """
            assert num_experts >= 1
            assert 0 < tau_keep <= tau_total <= 1.0
            assert 0.0 <= drop_ratio < 1.0

            device, dtype = tensor.device, tensor.dtype
            X = tensor.cuda().double()
            U, S, Vh = torch.linalg.svd(X, full_matrices=False)

            total = S.sum()
            cum = torch.cumsum(S, dim=0)

            # 共享前缀：最小 r 使得 sum(S[:r])/sum(S) >= tau_keep
            r_keep = int(torch.searchsorted(cum, tau_keep * total).item()) + 1
            r_keep = min(r_keep, S.numel())
            idx_prefix = torch.arange(0, r_keep, device=S.device)

            idx_tail = torch.arange(r_keep, S.numel(), device=S.device)

            prefix_sum = S[idx_prefix].sum()
            need_total = tau_total * total
            required_from_tail = torch.clamp(need_total - prefix_sum, min=0.0)

            # 如果尾部总能量都不足以达到 tau_total，则每个expert只能全保留尾部（无法drop）
            tail_sum = S[idx_tail].sum() if idx_tail.numel() > 0 else torch.tensor(0.0, device=S.device)
            force_keep_all_tail = (prefix_sum + tail_sum < need_total) or (idx_tail.numel() == 0)

            # 新增：dense 的 Frobenius norm（用 float 算更稳）
            dense_frob = torch.linalg.norm(tensor.float(), ord='fro').to(device)

            weights = []
            kept_tail_counts = []
            final_energy_ratios = []

            for e in range(num_experts):
                if force_keep_all_tail:
                    idx_tail_keep = idx_tail
                else:
                    # 1) 对尾部随机打乱，每个expert不同随机性
                    g = torch.Generator(device='cpu')
                    g.manual_seed(seed + e)

                    rp = torch.randperm(idx_tail.numel(), generator=g, device='cpu')
                    perm = idx_tail.to('cpu')[rp].to(idx_tail.device)

                    # 2) 先按drop_ratio随机drop（在perm顺序里drop前N个）
                    target_drop_n = int(drop_ratio * perm.numel())
                    drop_mask = torch.zeros(perm.numel(), dtype=torch.bool, device=S.device)
                    drop_mask[:target_drop_n] = True
                    dropped = perm[drop_mask]
                    kept = perm[~drop_mask]

                    # 3) 若 kept 的尾部能量不足 required_from_tail，则从 dropped 中按奇异值大优先补回
                    kept_energy = S[kept].sum()
                    if kept_energy < required_from_tail:
                        need = required_from_tail - kept_energy
                        dropped_sorted = dropped[torch.argsort(S[dropped], descending=True)]
                        acc = torch.tensor(0.0, device=S.device)
                        add_list = []
                        for j in range(dropped_sorted.numel()):
                            add_list.append(dropped_sorted[j].item())
                            acc = acc + S[dropped_sorted[j]]
                            if acc >= need:
                                break
                        add_idx = (
                            torch.tensor(add_list, dtype=torch.long, device=S.device)
                            if len(add_list) > 0 else torch.empty(0, dtype=torch.long, device=S.device)
                        )
                        idx_tail_keep = torch.cat([kept, add_idx], dim=0)
                    else:
                        idx_tail_keep = kept

                # expert 的最终奇异值索引 = 共享前缀 + 各自尾部保留
                idx = torch.cat([idx_prefix, idx_tail_keep], dim=0)

                W = (U[:, idx] * S[idx].unsqueeze(0)) @ Vh[idx, :]
                W = W.to(dtype).to(device)

                # 新增：F范数对齐到 dense，缓解SVD截断/随机drop导致的幅值漂移
                if match_fro_norm:
                    w_frob = torch.linalg.norm(W.float(), ord='fro').to(device)
                    scale = (dense_frob / (w_frob + 1e-12)).to(dtype=W.dtype)
                    W = W * scale

                weights.append(W)

                kept_tail_counts.append(int(idx_tail_keep.numel()))
                final_energy_ratios.append(
                    ((S[idx_prefix].sum() + (S[idx_tail_keep].sum() if idx_tail_keep.numel() > 0 else 0.0)) / total).item()
                )

            meta = {
                "r_keep": int(r_keep),
                "prefix_energy_ratio": (prefix_sum / total).item(),
                "force_keep_all_tail": bool(force_keep_all_tail),
                "kept_tail_counts": kept_tail_counts,
                "final_energy_ratios": final_energy_ratios,
            }
            return weights, meta


        # ========================================
        # Drop Upcycling helpers (ported from drop-init project)
        # ========================================
        def _drop_initialize_weights(size, std=0.02, mean=0):
            return torch.normal(mean=mean, std=std, size=size)

        def _drop_shuffle_and_partially_initialize(
            tensor, perm, target_size, is_down_proj, ffn_init_ratio
        ):
            dtype = tensor.dtype
            if is_down_proj:
                shuffled = tensor.index_select(1, perm[:target_size])
            else:
                shuffled = tensor.index_select(0, perm[:target_size])

            init_size = int(target_size * ffn_init_ratio)
            init_indices = torch.randperm(target_size)[:init_size]

            if is_down_proj:
                init_part = shuffled[:, init_indices]
                init_mean = init_part.mean().item()
                init_std = init_part.std().item()
                init_tensor = _drop_initialize_weights(
                    (tensor.size(0), init_size), std=init_std, mean=init_mean
                ).to(dtype=dtype)
                shuffled[:, init_indices] = init_tensor
            else:
                init_part = shuffled[init_indices, :]
                init_mean = init_part.mean().item()
                init_std = init_part.std().item()
                init_tensor = _drop_initialize_weights(
                    (init_size, tensor.size(1)), std=init_std, mean=init_mean
                ).to(dtype=dtype)
                shuffled[init_indices, :] = init_tensor

            return shuffled

        def _drop_replace_model_parameters(
            source_name,
            prefix_name,
            last_name,
            target_intermediate_size,
            source_tensor,
            ffn_init_ratio=0.5,
        ):
            layer_idx = int(prefix_name[3])

            gate_weight = None
            if "gate_proj" in source_name:
                gate_weight = torch.rand(
                    model.thinker.model.layers[layer_idx].mlp.gate.weight.size()
                )

            shuffled_and_init_tensor_list = []
            for expert_idx in range(n_experts):
                perm = torch.randperm(target_intermediate_size)
                is_down_proj = "down_proj" in source_name
                shuffled = _drop_shuffle_and_partially_initialize(
                    source_tensor,
                    perm,
                    target_intermediate_size,
                    is_down_proj,
                    ffn_init_ratio,
                )
                shuffled_and_init_tensor_list.append(shuffled.clone())

            return shuffled_and_init_tensor_list, gate_weight

        # 统一读取MoE层间隔，保证upcycling与模型结构一致（已在模型初始化前设置）
        moe_interval = getattr(model.config.thinker_config.text_config, "moe_layer_interval", 4)
        rank0_print(f"[MoE Config] moe_layer_interval = {moe_interval}")

        # ========================================
        # Drop Upcycling: apply drop upcycling to need_combined_weights dict
        # ========================================
        def _apply_drop_upcycling(all_tensors_dict, ffn_init_ratio=0.5):
            result = {}
            for item_name, tensor in all_tensors_dict.items():
                if "gate_proj" in item_name or "up_proj" in item_name or "down_proj" in item_name:
                    name_split = str(item_name).split(".")
                    layer_num = int(name_split[3])
                    if (layer_num + 1) % moe_interval == 0:
                        prefix_name = name_split[:5]
                        last_name = name_split[5:]

                        shuffled_list, gate_tensor = _drop_replace_model_parameters(
                            source_name=item_name,
                            prefix_name=prefix_name.copy(),
                            last_name=last_name,
                            target_intermediate_size=model_config.thinker_config.text_config.intermediate_size,
                            source_tensor=tensor,
                            ffn_init_ratio=ffn_init_ratio,
                        )

                        # shared_expert = dense copy
                        if has_shared_expert:
                            shared_name = ".".join(prefix_name) + ".shared_experts." + ".".join(last_name)
                            result[shared_name] = tensor.clone().detach()

                        for expert_id in range(len(shuffled_list)):
                            expert_name = (
                                ".".join(prefix_name) + f".experts.{expert_id}." + ".".join(last_name)
                            )
                            result[expert_name] = shuffled_list[expert_id].clone().detach()

                        if gate_tensor is not None:
                            gate_name = ".".join(prefix_name) + ".gate.weight"
                            result[gate_name] = gate_tensor
                    else:
                        result[item_name] = tensor
                else:
                    result[item_name] = tensor
            return result


        # ===========================
        # 下面是你的主循环：尽量保持结构/变量名一致
        # ===========================
        # 获取方案参数
        svd_prefix_ratio = getattr(args_cli, 'svd_prefix_ratio', 0.01)
        svd_top_k = getattr(args_cli, 'svd_top_k', 2)
        drop_upcycling_ratio = getattr(args_cli, 'drop_upcycling_ratio', 0.5)
        svd_residual_ratio = getattr(args_cli, 'svd_residual_ratio', 1e-3)
        svd_partition_strategy = getattr(args_cli, 'svd_partition_strategy', "contiguous")

        rank0_print(
            f"[SVD Scheme] Using scheme: {svd_scheme}, prefix_ratio: {svd_prefix_ratio}, "
            f"top_k: {svd_top_k}, residual_ratio: {svd_residual_ratio}, "
            f"partition_strategy: {svd_partition_strategy}"
        )

        if svd_scheme == "drop-upcycling":
            need_combined_weights = _apply_drop_upcycling(
                all_tensors, ffn_init_ratio=drop_upcycling_ratio
            )
            rank0_print(
                f"[DropUpcycling] Applied drop upcycling with ffn_init_ratio={drop_upcycling_ratio}. "
                f"Total params prepared: {len(need_combined_weights)}"
            )
        else:
            need_combined_weights = {}
            router_noise_std = 1e-3          # 你可以调大/调小
            svd_gate_proj = True             # 默认 gate_proj 也做 SVD upcycling（如需copy，设 False）

            # ------------------------------------------------------------------
            # v2-svd-router: precompute SVD-guided gate weights from down_proj
            # ------------------------------------------------------------------
            svd_router_gate_weights = {}
            if svd_scheme == "v2-svd-router":
                for _name, _tensor in all_tensors.items():
                    if "down_proj" in _name:
                        _split = _name.split(".")
                        _layer_num = int(_split[3])
                        if (_layer_num + 1) % moe_interval == 0:
                            _n_experts = get_layer_n_experts(_layer_num)
                            U, S, Vh = torch.linalg.svd(_tensor.float(), full_matrices=False)
                            group_size = max(1, U.size(1) // _n_experts)
                            gate_vecs = []
                            for e in range(_n_experts):
                                start = e * group_size
                                end = min(start + group_size, U.size(1))
                                if end > start:
                                    vec = U[:, start:end].mean(dim=1)
                                else:
                                    vec = U[:, -1]
                                vec = vec / (vec.norm() + 1e-12)
                                gate_vecs.append(vec)
                            gate_weight = torch.stack(gate_vecs, dim=0).to(dtype=_tensor.dtype, device=_tensor.device)
                            _base = _split[:5]
                            _base.append("gate")
                            _base.append("weight")
                            _gate_name = ".".join(_base)
                            svd_router_gate_weights[_gate_name] = gate_weight
                rank0_print(f"[v2-svd-router] Precomputed {len(svd_router_gate_weights)} SVD-guided gate weights.")
            # ------------------------------------------------------------------

            for item_name, tensor in all_tensors.items():
                if any(x in item_name for x in ["gate_proj", "up_proj", "down_proj"]):
                    name_split = item_name.split(".")
                    layer_num = int(name_split[3])
                    layer_seed = args_cli.seed + layer_num * 1000

                    if (layer_num + 1) % moe_interval == 0:
                        prefix_name = name_split[:5]
                        last_name = name_split[5:]
                        layer_n_experts = get_layer_n_experts(layer_num)

                        # gate_proj：直接copy到每个expert和shared_expert（不参与SVD分解）
                        if ("gate_proj" in item_name):
                            for e in range(layer_n_experts):
                                expert_name = ".".join(prefix_name) + f".experts.{e}." + ".".join(last_name)
                                need_combined_weights[expert_name] = tensor.clone().detach()
                            if has_shared_expert:
                                shared_name = ".".join(prefix_name) + f".shared_experts." + ".".join(last_name)
                                need_combined_weights[shared_name] = tensor.clone().detach()
                            continue

                        # router gate 初始化
                        if "up_proj" in item_name:
                            base = name_split[:5]
                            base.append("gate")
                            base.append("weight")
                            gate_name = ".".join(base)
                            if svd_scheme == "v2-svd-router" and gate_name in svd_router_gate_weights:
                                need_combined_weights[gate_name] = svd_router_gate_weights[gate_name]
                                rank0_print(f"[{gate_name}] v2-svd-router gate init from SVD principal directions")
                            elif svd_scheme == "naive-upcycling":
                                need_combined_weights[gate_name] = torch.rand(
                                    layer_n_experts, tensor.size(1), dtype=tensor.dtype, device=tensor.device
                                )
                            else:
                                need_combined_weights[gate_name] = (
                                    torch.randn(layer_n_experts, tensor.size(1), dtype=tensor.dtype, device=tensor.device)
                                    * router_noise_std
                                )

                        # 根据方案选择不同的初始化方法
                        if svd_scheme == "svd-drop":
                            # 原始方案：能量55%共享+随机drop
                            W_shared, Ws, meta = None, None, None
                            # shared expert：直接 copy dense
                            expert_name = ".".join(prefix_name) + f".shared_experts." + ".".join(last_name)
                            need_combined_weights[expert_name] = tensor.clone().detach()

                            Ws, meta = build_multi_experts_from_svd(
                                tensor,
                                num_experts=layer_n_experts,
                                tau_keep=0.5,
                                tau_total=0.8,
                                drop_ratio=0.5,
                                seed=layer_seed,
                                match_fro_norm=True,
                            )

                            for e in range(layer_n_experts):
                                expert_name = ".".join(prefix_name) + f".experts.{e}." + ".".join(last_name)
                                need_combined_weights[expert_name] = Ws[e]

                            rank0_print(
                                f"[{item_name}] scheme=svd-drop r_keep={meta['r_keep']} | prefix={meta['prefix_energy_ratio']:.3f} | "
                                f"kept_tail(avg)={sum(meta['kept_tail_counts'])/len(meta['kept_tail_counts']):.1f}"
                            )

                        elif svd_scheme == "svd-group":
                            # 方案1: 1%→shared expert, 99%分组
                            W_shared, Ws, meta = build_multi_experts_scheme1(
                                tensor,
                                num_experts=layer_n_experts,
                                top_k=svd_top_k,
                                prefix_ratio=svd_prefix_ratio,
                                match_fro_norm=True,
                                seed=layer_seed,
                            )
                            # shared expert
                            expert_name = ".".join(prefix_name) + f".shared_experts." + ".".join(last_name)
                            need_combined_weights[expert_name] = W_shared

                            for e in range(layer_n_experts):
                                expert_name = ".".join(prefix_name) + f".experts.{e}." + ".".join(last_name)
                                need_combined_weights[expert_name] = Ws[e]

                            rank0_print(
                                f"[{item_name}] scheme=svd-group r_keep={meta['r_keep']} | prefix={meta['prefix_energy_ratio']:.3f} | "
                                f"num_groups={meta['num_groups']}"
                            )

                        elif svd_scheme == "naive-upcycling":
                            # Naive MoE upcycling: copy dense FFN weights to every routed expert.
                            if has_shared_expert:
                                shared_name = ".".join(prefix_name) + f".shared_experts." + ".".join(last_name)
                                need_combined_weights[shared_name] = tensor.clone().detach()
                            for e in range(layer_n_experts):
                                expert_name = ".".join(prefix_name) + f".experts.{e}." + ".".join(last_name)
                                need_combined_weights[expert_name] = tensor.clone().detach()
                            rank0_print(
                                f"[{item_name}] scheme=naive-upcycling copied dense weight to "
                                f"{layer_n_experts} routed experts"
                            )

                        elif svd_scheme == "dense-residual":
                            # Dense-Anchored Residual (Scheme 2):
                            # gate_proj: dense copy (handled above by continue)
                            # up_proj: dense copy to all experts + shared (freeze, not SVD)
                            # down_proj: residual from SVD tail subspaces
                            if "up_proj" in item_name:
                                for e in range(layer_n_experts):
                                    expert_name = ".".join(prefix_name) + f".experts.{e}." + ".".join(last_name)
                                    need_combined_weights[expert_name] = tensor.clone().detach()
                                shared_name = ".".join(prefix_name) + f".shared_experts." + ".".join(last_name)
                                need_combined_weights[shared_name] = tensor.clone().detach()
                            elif "down_proj" in item_name:
                                shared_name = ".".join(prefix_name) + f".shared_experts." + ".".join(last_name)
                                need_combined_weights[shared_name] = tensor.clone().detach()

                                Ws, meta = build_multi_experts_scheme2(
                                    tensor,
                                    num_experts=layer_n_experts,
                                    top_k=svd_top_k,
                                    match_fro_norm=True,
                                    seed=layer_seed,
                                    residual_ratio=svd_residual_ratio,
                                    partition_strategy=svd_partition_strategy,
                                )
                                for e in range(layer_n_experts):
                                    expert_name = ".".join(prefix_name) + f".experts.{e}." + ".".join(last_name)
                                    need_combined_weights[expert_name] = Ws[e]

                                rank0_print(
                                    f"[{item_name}] scheme=dense-residual groups={meta['num_groups']} | "
                                    f"residual_ratio={meta['residual_ratio']} | partition={meta['partition_strategy']}"
                                )

                        elif svd_scheme == "dense-dimslice":
                            # Dimension-Sliced Residual (Scheme 3):
                            # gate_proj: dense copy (handled above by continue)
                            # up_proj: dense copy to all experts + shared (freeze, not SVD)
                            # down_proj: residual from hidden-dimension low-rank blocks
                            if "up_proj" in item_name:
                                for e in range(layer_n_experts):
                                    expert_name = ".".join(prefix_name) + f".experts.{e}." + ".".join(last_name)
                                    need_combined_weights[expert_name] = tensor.clone().detach()
                                shared_name = ".".join(prefix_name) + f".shared_experts." + ".".join(last_name)
                                need_combined_weights[shared_name] = tensor.clone().detach()
                            elif "down_proj" in item_name:
                                shared_name = ".".join(prefix_name) + f".shared_experts." + ".".join(last_name)
                                need_combined_weights[shared_name] = tensor.clone().detach()

                                Ws, meta = build_multi_experts_scheme3(
                                    tensor,
                                    num_experts=layer_n_experts,
                                    top_k=svd_top_k,
                                    match_fro_norm=True,
                                    seed=layer_seed,
                                    residual_ratio=svd_residual_ratio,
                                )
                                for e in range(layer_n_experts):
                                    expert_name = ".".join(prefix_name) + f".experts.{e}." + ".".join(last_name)
                                    need_combined_weights[expert_name] = Ws[e]

                                rank0_print(
                                    f"[{item_name}] scheme=dense-dimslice groups={meta['num_groups']} | block_h={meta['block_h']} | "
                                    f"residual_rank={meta['residual_rank']} | residual_ratio={meta['residual_ratio']}"
                                )

                        elif svd_scheme.startswith("v2-"):
                            # All v2 schemes reuse dense-residual FFN init as foundation.
                            # v2-lora-anchor, v2-svd-router, v2-3stage, v2-langbal,
                            # v2-hierarchical, v2-adaptive-rank only differ in
                            # post-init surgery / callback / aux-loss, not in weight init.
                            if "up_proj" in item_name:
                                for e in range(layer_n_experts):
                                    expert_name = ".".join(prefix_name) + f".experts.{e}." + ".".join(last_name)
                                    need_combined_weights[expert_name] = tensor.clone().detach()
                                shared_name = ".".join(prefix_name) + f".shared_experts." + ".".join(last_name)
                                need_combined_weights[shared_name] = tensor.clone().detach()
                            elif "down_proj" in item_name:
                                shared_name = ".".join(prefix_name) + f".shared_experts." + ".".join(last_name)
                                need_combined_weights[shared_name] = tensor.clone().detach()

                                Ws, meta = build_multi_experts_scheme2(
                                    tensor,
                                    num_experts=layer_n_experts,
                                    top_k=svd_top_k,
                                    match_fro_norm=True,
                                    seed=layer_seed,
                                    residual_ratio=svd_residual_ratio,
                                    partition_strategy=svd_partition_strategy,
                                )
                                for e in range(layer_n_experts):
                                    expert_name = ".".join(prefix_name) + f".experts.{e}." + ".".join(last_name)
                                    need_combined_weights[expert_name] = Ws[e]

                                rank0_print(
                                    f"[{item_name}] scheme={svd_scheme} groups={meta['num_groups']} | "
                                    f"residual_ratio={meta['residual_ratio']} | partition={meta['partition_strategy']}"
                                )

                        else:
                            raise ValueError(f"Unknown svd_scheme: {svd_scheme}. Choose from: svd-drop, svd-group, naive-upcycling, dense-residual, dense-dimslice, drop-upcycling, v2-lora-anchor, v2-svd-router, v2-3stage, v2-langbal, v2-hierarchical, v2-adaptive-rank")

                    else:
                        need_combined_weights[item_name] = tensor
                else:
                    need_combined_weights[item_name] = tensor


        """
        SVD n FFN
        """
        # # ===== 可调参数 =====
        # n_experts = 2               # 你想要的 expert 个数
        # use_squared_energy = True  # True=按 S^2 等能量；False=按 S 等"能量"（与你现有代码一致）

        # def _equal_energy_slices(S: torch.Tensor, n: int, squared: bool = False):
        #     """
        #     将奇异值 S 划分为 n 段，使得每段的“能量”尽量相等。
        #     squared=False -> 按 sum(S) 等分（与你现有实现一致）
        #     squared=True  -> 按 sum(S**2) 等分（更常用的F范数能量）
        #     返回 [(s0,e0), (s1,e1), ...]，半开区间切片。
        #     """
        #     r = S.numel()
        #     if r == 0 or n <= 1:
        #         return [(0, r)]

        #     n_eff = min(n, r)  # 可实际分的段数（至少 1 个奇异值/段）
        #     w = S**2 if squared else S
        #     total = w.sum()
        #     target = total / n

        #     slices = []
        #     start = 0
        #     for i in range(n_eff - 1):
        #         acc = S.new_zeros(())
        #         end = start
        #         # 预留每个剩余分段至少 1 个奇异值
        #         max_end = r - (n_eff - 1 - i)
        #         while end < max_end and (acc + w[end]) <= target:
        #             acc = acc + w[end]
        #             end += 1
        #         if end == start:  # 至少吃一个
        #             end = start + 1
        #             acc = acc + w[start]
        #         slices.append((start, end))
        #         start = end
        #     slices.append((start, r))  # 最后一段吃完

        #     # 若 n > r，补充空切片（对应零块）
        #     while len(slices) < n:
        #         slices.append((r, r))
        #     return slices

        # need_combined_weights = {}
        # for item_name, tensor in all_tensors.items():
        #     if any(x in item_name for x in ["gate_proj", "up_proj", "down_proj"]):

        #         name_split = item_name.split(".")
        #         layer_num = int(name_split[3])
        #         if (layer_num + 1) % 8 != 0:
        #             need_combined_weights[item_name] = tensor
        #             continue  # 仅处理你指定的层

        #         prefix_name = name_split[:5]
        #         last_name = name_split[5:]
        #         tensor_device = tensor.device
        #         tensor_dtype = tensor.dtype

        #         expert_name = ".".join(prefix_name) + f".shared_experts." + ".".join(last_name)
        #         need_combined_weights[expert_name] = tensor

        #         # ====== gate 置零：softmax -> 均匀 1/E；要求 top_k == E ======
        #         # 仅在处理 up_proj 时创建/覆盖 gate.weight（与原逻辑一致）
        #         if "up_proj" in item_name:
        #             base = name_split[:5] + ["gate", "weight"]
        #             gate_name = ".".join(base)  # MoELinear 内部 gate 的参数名
        #             in_features = tensor.size(1)  # 线性层的输入维度
        #             need_combined_weights[gate_name] = torch.zeros(
        #                 n_experts, in_features, dtype=tensor_dtype, device=tensor_device
        #             )

        #         # ===== 不分解 gate_proj：复制到每个 expert =====
        #         if "gate_proj" in item_name:
        #             for e in range(n_experts):
        #                 expert_name = ".".join(prefix_name) + f".experts.{e}." + ".".join(last_name)
        #                 need_combined_weights[expert_name] = tensor
        #             continue

        #         # ===== 对 up_proj / down_proj 做 SVD 并等能量分段 =====
        #         # SVD 用 double 做分解，设备沿用原 tensor 所在设备
        #         W = tensor.to(dtype=torch.float64, device=tensor_device)
        #         U, S, Vh = torch.linalg.svd(W, full_matrices=False)

        #         # 切分区间
        #         slices = _equal_energy_slices(S, n_experts, squared=use_squared_energy)

        #         # 初始化 learnable_gate_weight 与 gate_weight（只做一次/层，这里放在 up_proj 分支）
        #         if "up_proj" in item_name:
        #             # weight_tensor = torch.ones(n_experts, dtype=torch.float16, device=tensor_device)
        #             # # 你的 forward 里会用到这个属性
        #             # model.language_model.model.layers[int(prefix_name[3])].mlp.gate_weight = weight_tensor
        #             learnable_gate_weight_name = ".".join(prefix_name) + ".learnable_gate_weight"
        #             need_combined_weights[learnable_gate_weight_name] = torch.zeros(1, device=tensor_device)

        #         # 生成各 expert 的权重块
        #         Ws = []
        #         for (s, e) in slices:
        #             if s == e:  # 空段：放零块
        #                 Wi = torch.zeros_like(W)
        #             else:
        #                 # Wi = U[:, s:e] @ diag(S[s:e]) @ Vh[s:e,:]
        #                 Wi = (U[:, s:e] * S[s:e].unsqueeze(0)) @ Vh[s:e, :]
        #             Ws.append(Wi)

        #         # 回写到 need_combined_weights
        #         for e_idx, Wi in enumerate(Ws):
        #             expert_name = ".".join(prefix_name) + f".experts.{e_idx}." + ".".join(last_name)
        #             need_combined_weights[expert_name] = Wi.to(dtype=tensor_dtype, device=tensor_device)

        #         # 验证重构误差
        #         recon = sum(Ws)
        #         error = (torch.linalg.norm((recon - W)) / torch.linalg.norm(W)).item()
        #         ranks = [f"[{s}:{e}]" for (s, e) in slices]
        #         rank0_print(f"[{item_name}] slices: {ranks} | recon error: {error:.2e}")
        #     else:
        #         need_combined_weights[item_name] = tensor

    else:
        need_combined_weights = {}
        for item_name, tensor in all_tensors.items():
            need_combined_weights[item_name] = tensor

    state_dict = load_file(os.path.join(args_cli.processor_path, "model.safetensors"))
    if "thinker.lm_head.weight" in state_dict:
        need_combined_weights["thinker.lm_head.weight"] = state_dict["thinker.lm_head.weight"]

    missing, unexpected = model.load_state_dict(need_combined_weights, strict=False)
    if missing:
        print(f"[WARNING] Missing keys in state_dict ({len(missing)}): {missing[:5]}{' ...' if len(missing) > 5 else ''}")
    if unexpected:
        print(f"[WARNING] Unexpected keys in state_dict ({len(unexpected)}): {unexpected[:5]}{' ...' if len(unexpected) > 5 else ''}")

    # Fix MoEGate instances created before default change
    for module in model.modules():
        if hasattr(module, 'norm_topk_prob'):
            module.norm_topk_prob = True
        if hasattr(module, 'output_scale'):
            module.output_scale = 1.0

    # For scheme 2/3: keep dense non-linear path fixed initially by zero-grading routed gate/up.
    # Using zero-grad hooks (instead of requires_grad=False) ensures DDP / optimizer include
    # these params from the start, so they can be safely unfrozen mid-training.
    # ratio==0.0 means no freezing at all.
    if args_cli.svd_unfreeze_gateup_ratio > 0.0:
        if svd_scheme in ("dense-residual", "dense-dimslice") or (
            svd_scheme.startswith("v2-") and svd_scheme != "v2-adaptive-rank"
        ):
            frozen_count = install_routed_gate_up_freeze_hooks(model)
            if frozen_count > 0:
                rank0_print(
                    f"[Scheme {svd_scheme}] Zero-graded {frozen_count} routed expert gate/up parameters "
                    f"(ratio={args_cli.svd_unfreeze_gateup_ratio})."
                )

    # v2-3stage additionally freezes shared_expert during stage 1 & 2
    if svd_scheme == "v2-3stage":
        shared_frozen = 0
        shared_hooks = []
        for name, param in model.named_parameters():
            if "shared_experts" in name:
                handle = param.register_hook(lambda grad: torch.zeros_like(grad))
                shared_hooks.append(handle)
                shared_frozen += 1
        if shared_frozen > 0:
            model._shared_exp_grad_zero_hooks = shared_hooks
            rank0_print(
                f"[v2-3stage] Zero-graded {shared_frozen} shared_expert parameters."
            )

    # v2-lora-anchor: freeze shared_expert base weights and inject LoRA adapters
    if svd_scheme == "v2-lora-anchor":
        apply_lora_to_shared_experts(
            model,
            r=args_cli.v2_lora_rank,
            alpha=args_cli.v2_lora_alpha,
        )

    # v2-langbal / v2-hierarchical / v2-adaptive-rank: swap gate / mlp modules
    if svd_scheme.startswith("v2-"):
        from qwen_asr.core.transformers_backend.modeling_qwen3_asr import (
            DeepseekMoE_Up,
            MoEGateLangBalanced,
            MoEGateHierarchical,
            DeepseekMoE_UpAdaptiveRank,
        )
        for layer_idx, layer in enumerate(model.thinker.model.layers):
            if not getattr(layer, "is_moe_layer", False):
                continue
            mlp = layer.mlp
            if not isinstance(mlp, DeepseekMoE_Up):
                continue

            # v2-langbal: replace gate with language-balanced variant
            if svd_scheme == "v2-langbal":
                new_gate = MoEGateLangBalanced(
                    mlp.gate.config,
                    num_experts_per_tok=mlp.gate.top_k,
                    n_routed_experts=mlp.gate.n_routed_experts,
                    scoring_func=mlp.gate.scoring_func,
                    aux_loss_alpha=mlp.gate.alpha,
                    seq_aux=mlp.gate.seq_aux,
                    norm_topk_prob=mlp.gate.norm_topk_prob,
                    lang_balanced_weight=args_cli.v2_langbal_weight,
                    num_languages=args_cli.v2_langbal_num_lang,
                )
                new_gate.weight.data.copy_(mlp.gate.weight.data)
                mlp.gate = new_gate
                rank0_print(f"[v2-langbal] Replaced gate at layer {layer_idx}")

            # v2-hierarchical: replace gate with depth-conditioned variant
            elif svd_scheme == "v2-hierarchical":
                new_gate = MoEGateHierarchical(
                    mlp.gate.config,
                    num_experts_per_tok=mlp.gate.top_k,
                    n_routed_experts=mlp.gate.n_routed_experts,
                    scoring_func=mlp.gate.scoring_func,
                    aux_loss_alpha=mlp.gate.alpha,
                    seq_aux=mlp.gate.seq_aux,
                    norm_topk_prob=mlp.gate.norm_topk_prob,
                )
                new_gate.weight.data.copy_(mlp.gate.weight.data)
                new_gate.layer_idx = layer_idx
                mlp.gate = new_gate
                rank0_print(f"[v2-hierarchical] Replaced gate at layer {layer_idx}")

            # v2-adaptive-rank: replace entire MoE module with adaptive-rank variant
            elif svd_scheme == "v2-adaptive-rank":
                new_mlp = DeepseekMoE_UpAdaptiveRank(
                    mlp.config,
                    num_experts_per_tok=mlp.num_experts_per_tok,
                    n_routed_experts=len(mlp.experts),
                    n_shared_experts=mlp.n_shared_experts,
                )
                # Copy weights
                new_mlp.load_state_dict(mlp.state_dict(), strict=False)
                layer.mlp = new_mlp
                rank0_print(f"[v2-adaptive-rank] Replaced MoE module at layer {layer_idx}")

    # def init_moe_gate_gaussian(m):
    #     if hasattr(m, "weight") and isinstance(m.weight, torch.nn.Parameter):
    #         # std = 1.0 / math.sqrt(m.gating_dim)
    #         std = 0.5 / math.sqrt(m.gating_dim)
    #         torch.nn.init.normal_(m.weight, mean=0.0, std=std)
    #     if hasattr(m, "bias") and m.bias is not None:
    #         torch.nn.init.zeros_(m.bias)

    # # 用在整个模型上（只对 MoEGate 生效）
    # MoE_gate_name_list = ["MoEGate", "MoEGate_Up", "MoEAllGate"]
    # for module in model.modules():
    #     if module.__class__.__name__ in MoE_gate_name_list:  # 或者直接 isinstance(module, MoEGate)
    #         init_moe_gate_gaussian(module)
    #######


    processor = asr_wrapper.processor

    patch_outer_forward(model)
    model.generation_config = GenerationConfig.from_model_config(model.config)

    # raw_ds = load_dataset(
    #     "json",
    #     data_files={
    #         "train": args_cli.train_file,
    #         **({"validation": args_cli.eval_file} if args_cli.eval_file else {}),
    #     },
    # )
    # ds = raw_ds.map(make_preprocess_fn_prefix_only(processor), num_proc=1)

    ######
    train_max = args_cli.max_train_samples if args_cli.max_train_samples > 0 else None
    train_dataset = AudioDataset(
        label_path=args_cli.train_file,
        processor=processor,
        dataset_split="train",
        max_samples=train_max,
        sample_fraction=args_cli.train_sample_fraction,
        seed=args_cli.seed,
    )
    eval_dataset = AudioDataset(
        label_path=args_cli.train_file,
        processor=processor,
        dataset_split="dev",
        max_samples=300,
        seed=args_cli.seed,
    )

    # for name, parameter in model.named_parameters():
    #     if "model.layers." in name:
    #         if "mlp" in name or "post_attention_layernorm" in name:
    #             parameter.requires_grad = True
    #         else:
    #             parameter.requires_grad = False
    #     else:
    #         parameter.requires_grad = False
    count_parameters(model)
    ######

    # keep = {"prompt", "audio", "target", "prefix_text"}
    # for split in ds.keys():
    #     drop = [c for c in ds[split].column_names if c not in keep]
    #     if drop:
    #         ds[split] = ds[split].remove_columns(drop)

    collator = DataCollatorForQwen3ASRFinetuning(processor=processor, sampling_rate=args_cli.sr, max_len=args_cli.model_max_length)

    training_args = TrainingArguments(
        output_dir=args_cli.output_dir,
        per_device_train_batch_size=args_cli.batch_size,
        gradient_accumulation_steps=args_cli.grad_acc,
        learning_rate=args_cli.lr,
        num_train_epochs=args_cli.epochs,
        logging_steps=args_cli.log_steps,
        lr_scheduler_type=args_cli.lr_scheduler_type,
        warmup_ratio=args_cli.warmup_ratio,
        dataloader_num_workers=args_cli.num_workers,
        dataloader_pin_memory=(args_cli.pin_memory == 1),
        dataloader_persistent_workers=(args_cli.persistent_workers == 1),
        dataloader_prefetch_factor=args_cli.prefetch_factor if args_cli.num_workers > 0 else None,
        save_strategy=args_cli.save_strategy,
        save_steps=args_cli.save_steps,
        save_total_limit=args_cli.save_total_limit,
        save_safetensors=True,
        eval_strategy="steps",
        eval_steps=args_cli.save_steps,
        do_eval=bool(args_cli.eval_file),
        bf16=use_bf16,
        fp16=not use_bf16,
        ddp_find_unused_parameters=False,
        remove_unused_columns=False,
        ####
        report_to=args_cli.report_to,
        max_steps=(args_cli.max_steps if args_cli.max_steps > 0 else -1),
        seed=args_cli.seed,
        data_seed=args_cli.seed,
        # deepspeed="./config/ds_config_zero2.json"
        ####
    )

    # Disable router stats logging by setting a very large log_steps value
    # This keeps the unfreeze functionality but avoids potential OOM from stats collection
    disabled_router_log_steps = 999999

    router_callback = None
    if load_moe_upcycling and svd_scheme == "v2-3stage":
        router_callback = MoERouterMonitorThreeStageUnfreezeCallback(
            model=model,
            svd_scheme=svd_scheme,
            stage1_ratio=args_cli.v2_stage1_ratio,
            stage2_ratio=args_cli.v2_stage2_ratio,
            router_log_steps=disabled_router_log_steps,
            n_routed_experts=n_experts,
        )
    elif load_moe_upcycling:
        router_callback = MoERouterMonitorAndUnfreezeCallback(
            model=model,
            svd_scheme=svd_scheme,
            unfreeze_gateup_ratio=args_cli.svd_unfreeze_gateup_ratio,
            router_log_steps=disabled_router_log_steps,
            n_routed_experts=n_experts,
        )

    callbacks = [MakeEveryCheckpointInferableCallback(base_model_path=args_cli.model_path)]
    if router_callback is not None:
        callbacks.append(router_callback)

    trainer = CastFloatInputsTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=collator,
        tokenizer=processor.tokenizer,
        callbacks=callbacks,
    )
    if router_callback is not None:
        router_callback.trainer = trainer

    resume_from = (args_cli.resume_from or "").strip()
    if not resume_from and args_cli.resume == 1:
        resume_from = find_latest_checkpoint(training_args.output_dir) or ""

    if resume_from:
        if trainer.args.process_index == 0:
            print(f"[resume] resume_from_checkpoint = {resume_from}")
        trainer.train(resume_from_checkpoint=resume_from)
    else:
        trainer.train()


if __name__ == "__main__":
    main()
