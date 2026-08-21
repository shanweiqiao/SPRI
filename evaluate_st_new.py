import argparse
import fcntl
import json
import os
import random
import time
from functools import partial
import sacrebleu
import torch
from tqdm import tqdm
from io import BytesIO
from typing import Dict
import librosa
from datasets import load_from_disk, Audio
from torch.utils.data import Dataset
from collections import defaultdict
import datetime
import glob
from qwen_asr import Qwen3ASRModel
from qwen_asr.core.transformers_backend.configuration_qwen3_asr import Qwen3ASRConfig

# MoE stats
from moe_deepseek_stats import DeepseekMoEStats, DeepseekMoEHook


# 正确方向：代码 -> 语言名
CODE_TO_NAME: Dict[str, str] = {
    "en": "English", "fr": "French", "de": "German", "es": "Spanish",
    "ca": "Catalan", "it": "Italian", "ru": "Russian", "zh-CN": "Chinese",
    "pt": "Portuguese", "fa": "Persian", "et": "Estonian", "mn": "Mongolian",
    "nl": "Dutch", "tr": "Turkish", "ar": "Arabic", "sv-SE": "Swedish",
    "lv": "Latvian", "sl": "Slovenian", "ta": "Tamil", "ja": "Japanese",
    "id": "Indonesian", "cy": "Welsh",
}


class AudioDataset(Dataset):
    def __init__(self, label_path, processor, dataset_split="test", max_samples=None, sampling_rate=None):
        super().__init__()
        self.processor = processor
        self.dataset_split = dataset_split
        self.sampling_rate = sampling_rate

        print(f"Dataset path: {label_path}")
        full_dataset = load_from_disk(label_path, keep_in_memory=False)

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

        if "audio" in self.ds.column_names:
            self.ds = self.ds.cast_column("audio", Audio(decode=False))

        # 按语向截断（确定性）
        if max_samples is not None:
            print(f"✂️  Applying max_samples={max_samples} per language direction...")
            try:
                src_langs = self.ds['src_lang']
                tgt_langs = self.ds['tgt_lang']

                lang_indices = defaultdict(list)
                for idx, (s, t) in enumerate(zip(src_langs, tgt_langs)):
                    if s == "zh": s = "zh-CN"
                    if s == "sv": s = "sv-SE"
                    if t == "zh": t = "zh-CN"
                    if t == "sv": t = "sv-SE"
                    pair_key = f"{s}->{t}"
                    lang_indices[pair_key].append(idx)

                final_indices = []
                sorted_keys = sorted(lang_indices.keys())
                print(f"{'Direction':<20} | {'Original':<10} | {'Selected'}")
                print("-" * 45)

                for key in sorted_keys:
                    indices = lang_indices[key]
                    original_count = len(indices)
                    selected_indices = indices[:max_samples]
                    final_indices.extend(selected_indices)
                    print(f"{key:<20} | {original_count:<10} | {len(selected_indices)}")

                final_indices.sort()
                self.ds = self.ds.select(final_indices)
                print("-" * 45)

            except KeyError:
                print("⚠️ Warning: 'src_lang' or 'tgt_lang' columns missing. Falling back to global truncation.")
                self.ds = self.ds.select(range(min(max_samples, self.ds.num_rows)))

        print(f"✅ Loaded Inference Data {dataset_split} (Final size: {len(self.ds)})")

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        item = self.ds[idx]

        audio_data = item.get("audio")
        sr = self.sampling_rate
        audio_bytes = audio_data.get("bytes")
        audio_source = BytesIO(audio_bytes) if audio_bytes is not None else audio_data.get("path")
        if not audio_source:
            raise ValueError(f"audio sample {idx} has neither embedded bytes nor a readable path")
        wav, orig_sr = librosa.load(audio_source, sr=None, mono=True)

        if orig_sr != sr:
            waveform = librosa.resample(wav, orig_sr=orig_sr, target_sr=sr)
        else:
            waveform = wav

        src_lang = item.get("src_lang", "en")
        tgt_lang = item.get("tgt_lang", "de")

        if src_lang == "zh": src_lang = "zh-CN"
        if src_lang == "sv": src_lang = "sv-SE"
        if tgt_lang == "zh": tgt_lang = "zh-CN"
        if tgt_lang == "sv": tgt_lang = "sv-SE"

        raw_trans = item.get("translation", item.get("sentence", ""))
        if isinstance(raw_trans, dict):
            gt_text = raw_trans.get(tgt_lang, list(raw_trans.values())[0])
        else:
            gt_text = raw_trans
        gt_text = str(gt_text).strip()
        src_text = str(item.get("sentence", "")).strip()

        src_name = CODE_TO_NAME.get(src_lang, src_lang)
        tgt_name = CODE_TO_NAME.get(tgt_lang, tgt_lang)

        prompt = (
            f"<|im_start|>system\n<|im_end|>\n<|im_start|>user\n"
            f"<|audio_start|><|audio_pad|><|audio_end|><|im_end|>\n"
            f"<|im_start|>assistant\nTranslate the {src_name} speech into {tgt_name}<asr_text>"
        )

        source_tag = f"covost_{src_lang}_{tgt_lang}"

        return {
            'sample_id': idx,
            'input_features': waveform,
            'prompt': prompt,
            'source': source_tag,
            'src_text': src_text,
            'gt': gt_text,
            'audio_path': item["audio"].get("path", "")
        }


def collate_fn(inputs, processor, sampling_rate):
    input_texts = [_['prompt'] for _ in inputs]
    input_audios = [_['input_features'] for _ in inputs]
    source = [_['source'] for _ in inputs]
    src_text = [_['src_text'] for _ in inputs]
    gt = [_['gt'] for _ in inputs]
    audio_path = [_['audio_path'] for _ in inputs]
    sample_ids = [_['sample_id'] for _ in inputs]

    batch = processor(
        text=input_texts,
        audio=input_audios,
        return_tensors="pt",
        padding=True,
        sampling_rate=sampling_rate,
    )
    return batch, sample_ids, audio_path, source, src_text, gt


class InferenceSampler(torch.utils.data.sampler.Sampler):
    def __init__(self, size, completed_ids=None, batch_size=1):
        self._size = int(size)
        assert size > 0
        self._rank = torch.distributed.get_rank()
        self._world_size = torch.distributed.get_world_size()
        completed_ids = completed_ids or set()
        remaining_indices = [idx for idx in range(size) if idx not in completed_ids]

        # The MoE generate path contains distributed collectives. After a partial
        # run, independently filtering each rank's old range can give ranks
        # different batch counts. A rank that finishes early then leaves the
        # others stuck in NCCL. Re-shard all unfinished ids and pad to complete
        # global batches so every rank makes the same generate() calls. Duplicate
        # ids are harmless because resume and final merge are keyed by sample_id.
        global_batch_size = self._world_size * int(batch_size)
        if remaining_indices and len(remaining_indices) % global_batch_size:
            pad_size = global_batch_size - len(remaining_indices) % global_batch_size
            remaining_indices.extend(
                remaining_indices[i % len(remaining_indices)] for i in range(pad_size)
            )
        # CoVoST is grouped by language and duration. Contiguous chunks gave
        # rank6 a >4 hour lead over rank0 even though their sample counts matched.
        # Striding distributes every region of the dataset across all ranks.
        self._local_indices = remaining_indices[self._rank::self._world_size]

    @staticmethod
    def _get_local_indices(total_size, world_size, rank):
        shard_size = total_size // world_size
        left = total_size % world_size
        shard_sizes = [shard_size + int(r < left) for r in range(world_size)]
        begin = sum(shard_sizes[:rank])
        end = min(sum(shard_sizes[:rank + 1]), total_size)
        return range(begin, end)

    def __iter__(self):
        yield from self._local_indices

    def __len__(self):
        return len(self._local_indices)


def _is_valid_text(x):
    return isinstance(x, str) and len(x.strip()) > 0


def _load_jsonl(path):
    """Load committed records, skipping lines damaged by a hard kill/CPFS write."""
    records = {}
    if not os.path.exists(path):
        return records
    # Read as bytes so one non-UTF8/truncated line cannot discard an otherwise
    # valid shard during resume.
    with open(path, "rb") as f:
        for lineno, raw_line in enumerate(f, 1):
            if not raw_line.strip():
                continue
            try:
                line = raw_line.decode("utf-8")
                item = json.loads(line)
                required = (
                    "sample_id", "src_text", "gt", "response", "source", "audio_path"
                )
                if not isinstance(item, dict) or any(key not in item for key in required):
                    raise ValueError("prediction record is missing required fields")
                if not all(
                    isinstance(item[key], str)
                    for key in ("src_text", "gt", "response", "source")
                ):
                    raise ValueError("prediction record has invalid field types")
                if item["audio_path"] is not None and not isinstance(item["audio_path"], str):
                    raise ValueError("prediction record has an invalid audio_path")
                sample_id = int(item["sample_id"])
                if sample_id < 0:
                    raise ValueError("prediction record has a negative sample_id")
                records[sample_id] = item
            except (UnicodeDecodeError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
                print(f"[Resume] ignore invalid JSONL line {path}:{lineno}: {exc}")
    return records


def _atomic_json_dump(obj, path):
    tmp_path = f"{path}.tmp.{os.getpid()}"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--dataset', type=str, default='')
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--num-workers', type=int, default=1)
    parser.add_argument('--seed', type=int, default=0)

    parser.add_argument('--processor_model', type=str, required=True)
    parser.add_argument('--covost_data_path', type=str, required=True)
    parser.add_argument('--moe_model', type=int, default=0)
    parser.add_argument('--dense_model', type=int, default=0)
    parser.add_argument('--out_path', type=str, default=None)
    parser.add_argument('--max_samples', type=int, default=None)
    parser.add_argument('--resume', action='store_true', help='Resume from per-rank JSONL prediction shards')
    parser.add_argument('--save_every_batches', type=int, default=1)
    parser.add_argument('--run_id', type=str, default=None, help='Shared unique id for this torchrun invocation')

    args = parser.parse_args()

    torch.distributed.init_process_group(
        backend='nccl',
        world_size=int(os.getenv('WORLD_SIZE', '1')),
        rank=int(os.getenv('RANK', '0')),
        timeout=datetime.timedelta(hours=24),
    )
    torch.cuda.set_device(int(os.getenv('LOCAL_RANK', 0)))
    rank = torch.distributed.get_rank()
    world_size = torch.distributed.get_world_size()

    if args.save_every_batches < 1:
        parser.error("--save_every_batches must be >= 1")
    if args.resume and not args.out_path:
        parser.error("--resume requires --out_path")
    run_id = args.run_id or time.strftime('%Y%m%d_%H%M%S', time.localtime())

    if args.out_path:
        base_out_name = args.out_path
        out_dir = os.path.dirname(base_out_name)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
    else:
        base_out_name = f"{args.dataset}_{time.strftime('%y%m%d%H%M%S', time.localtime())}"

    # Prevent two torchrun invocations (including jobs on different hosts sharing
    # CPFS) from appending to the same rank JSONL files. flock is released by the
    # OS automatically when rank0 exits, including abnormal termination.
    output_lock_fp = None
    lock_error = None
    if rank == 0:
        lock_file = f"{base_out_name}_decode.lock"
        output_lock_fp = open(lock_file, "a+", encoding="utf-8")
        try:
            fcntl.flock(output_lock_fp.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            output_lock_fp.seek(0)
            output_lock_fp.truncate()
            output_lock_fp.write(
                json.dumps({"run_id": run_id, "host": os.uname().nodename, "pid": os.getpid()}) + "\n"
            )
            output_lock_fp.flush()
            os.fsync(output_lock_fp.fileno())
        except BlockingIOError:
            output_lock_fp.seek(0)
            owner = output_lock_fp.read().strip() or "unknown owner"
            lock_error = (
                f"Decode output is already locked: {lock_file}; owner={owner}. "
                "Do not run the same --out_path from two machines."
            )
    lock_status = [lock_error]
    torch.distributed.broadcast_object_list(lock_status, src=0)
    if lock_status[0] is not None:
        raise RuntimeError(lock_status[0])

    manifest_file = f"{base_out_name}_resume_manifest.json"
    manifest = {
        "version": 2,
        "checkpoint": os.path.realpath(args.checkpoint),
        "processor_model": os.path.realpath(args.processor_model),
        "dataset": args.dataset,
        "covost_data_path": os.path.realpath(args.covost_data_path),
        "world_size": world_size,
        "batch_size": args.batch_size,
        "max_samples": args.max_samples,
        "seed": args.seed,
        "moe_model": args.moe_model,
        "dense_model": args.dense_model,
    }
    manifest_error = None
    if rank == 0:
        if args.resume and os.path.exists(manifest_file):
            with open(manifest_file, "r", encoding="utf-8") as f:
                old_manifest = json.load(f)
            if old_manifest != manifest:
                manifest_error = (
                    f"Resume manifest mismatch for {manifest_file}. "
                    "Use the original settings or a new --out_path."
                )
        else:
            _atomic_json_dump(manifest, manifest_file)
    manifest_status = [manifest_error]
    torch.distributed.broadcast_object_list(manifest_status, src=0)
    if manifest_status[0] is not None:
        raise RuntimeError(manifest_status[0])

    model_config = None
    if args.dense_model:
        model_config = Qwen3ASRConfig.from_pretrained(args.checkpoint)
        text_cfg = model_config.thinker_config.text_config
        text_cfg.moe_layer_interval = text_cfg.num_hidden_layers + 1
        text_cfg.n_routed_experts_per_layer = None
        if rank == 0:
            print(
                f"[Dense Config] dense_model=1; disable MoE layers by setting "
                f"moe_layer_interval={text_cfg.moe_layer_interval} before model init"
            )

    model = Qwen3ASRModel.from_pretrained(
        args.checkpoint,
        **({"config": model_config} if model_config is not None else {}),
        dtype=torch.float32,
        device_map="cuda",
        max_inference_batch_size=32,
        max_new_tokens=256,
        processor_path=args.processor_model
    )

    processor = model.processor
    model_sample_rate = model.samlpe_rate

    random.seed(args.seed)

    dataset = AudioDataset(
        label_path=args.covost_data_path,
        processor=processor,
        dataset_split="test",
        max_samples=args.max_samples,
        sampling_rate=model_sample_rate,
    )

    shard_file = f"{base_out_name}_predictions_rank{rank}.jsonl"
    if not args.resume and os.path.exists(shard_file):
        os.remove(shard_file)
    completed_ids = set()
    if args.resume:
        # A restarted rank may receive ids owned by another rank in the previous
        # invocation, so completion must be the union of every committed shard.
        for completed_shard in glob.glob(f"{base_out_name}_predictions_rank*.jsonl"):
            completed_ids.update(_load_jsonl(completed_shard))
    if rank == 0:
        remaining = len(dataset) - len(completed_ids)
        print(
            f"[Resume] enabled={args.resume}; globally completed "
            f"{len(completed_ids)}/{len(dataset)} samples; remaining={remaining}"
        )

    inference_sampler = InferenceSampler(
        len(dataset), completed_ids=completed_ids, batch_size=args.batch_size
    )
    data_loader = torch.utils.data.DataLoader(
        dataset=dataset,
        sampler=inference_sampler,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False,
        collate_fn=partial(collate_fn, processor=processor, sampling_rate=model_sample_rate),
    )

    # ===== MoE stats =====
    # Auto-detect n_routed_experts from model
    _detected_n_experts = 8
    _detected_top_k = 2
    for _, module in model.model.named_modules():
        if module.__class__.__name__ == "DeepseekMoE_Up":
            _detected_n_experts = module.gate.weight.shape[0]
            _detected_top_k = module.gate.top_k
            break
    moe_stats = DeepseekMoEStats(
        n_routed_experts=_detected_n_experts,
        top_k=_detected_top_k,
    )
    _CUR_GROUP = {"v": "unknown"}

    def group_getter():
        return _CUR_GROUP["v"]

    hook = DeepseekMoEHook(model.model, moe_stats, group_getter)
    matched = hook.register()
    if rank == 0:
        print(f"[MoEStats] hooked DeepseekMoE_Up modules: {len(matched)}")
    # =====================

    if os.path.exists(shard_file) and os.path.getsize(shard_file) > 0:
        with open(shard_file, "rb") as f:
            f.seek(-1, os.SEEK_END)
            ends_with_newline = f.read(1) == b"\n"
        if not ends_with_newline:
            with open(shard_file, "ab") as f:
                f.write(b"\n")
    shard_fp = open(shard_file, "a", encoding="utf-8")
    batches_since_sync = 0
    progress_desc = f"decode remaining (completed={len(completed_ids)}/{len(dataset)})"
    for _, (inputs, sample_ids, audio_path, source, src_text, gt) in tqdm(
        enumerate(data_loader),
        total=len(data_loader),
        desc=progress_desc,
        disable=(rank != 0),
    ):
        inputs['input_ids'] = inputs['input_ids'].to('cuda')
        inputs['attention_mask'] = inputs['attention_mask'].to('cuda')
        inputs['input_features'] = inputs['input_features'].to('cuda')

        # group
        if isinstance(source, list) and len(source) > 0:
            parts = source[0].split("_")
            tgt = parts[2] if len(parts) >= 3 else "unk"
            _CUR_GROUP["v"] = f"tgt={tgt}"
        else:
            _CUR_GROUP["v"] = "unknown"

        with torch.no_grad():
            generated = model.model.generate(
                **inputs,
                max_new_tokens=256,
                min_new_tokens=1,
                do_sample=False
            )

        # The bundled Qwen3-ASR implementation returns a ModelOutput, while a
        # standard Transformers model may return the sequence tensor directly.
        output_ids = generated.sequences if hasattr(generated, "sequences") else generated
        output_ids = output_ids[:, inputs["input_ids"].size(1):]
        output = processor.batch_decode(output_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        real_s2tt = [text.rsplit("\n", 1)[-1].strip() for text in output]

        for sample_id, src_item, gt_item, response, source_item, audio_path_item in zip(
            sample_ids, src_text, gt, real_s2tt, source, audio_path
        ):
            shard_fp.write(json.dumps({
                "sample_id": int(sample_id),
                "src_text": src_item,
                "gt": gt_item,
                "response": response,
                "source": source_item,
                "audio_path": audio_path_item,
            }, ensure_ascii=False) + "\n")
        batches_since_sync += 1
        if batches_since_sync >= args.save_every_batches:
            shard_fp.flush()
            os.fsync(shard_fp.fileno())
            batches_since_sync = 0
    shard_fp.flush()
    os.fsync(shard_fp.fileno())
    shard_fp.close()

    # Keep fast ranks alive until every rank has completed its equally-sized
    # decode shard. Without this synchronization, an early process can tear down
    # its NCCL communicator while slower ranks are still running.
    torch.distributed.barrier()

    # --------- MoE stats：不做 distributed_sync_，避免 all_reduce mismatch ---------
    # 每个 rank 单独写一份
    # Routing counters only cover samples processed by this invocation. Keep them
    # run-scoped so a resumed partial run cannot overwrite or masquerade as full stats.
    moe_file_rank = f"{base_out_name}_moe_routing_run{run_id}_rank{rank}.json"
    moe_stats.report(out_path=moe_file_rank)

    done_file = f"{base_out_name}_done_{run_id}_rank{rank}"
    _atomic_json_dump({"rank": rank, "run_id": run_id}, done_file)
    torch.distributed.barrier()

    # --------- rank0 评估 ---------
    if rank == 0:
        expected_done = [f"{base_out_name}_done_{run_id}_rank{r}" for r in range(world_size)]
        while not all(os.path.exists(path) for path in expected_done):
            missing = [r for r, path in enumerate(expected_done) if not os.path.exists(path)]
            print(f"[Merge] waiting for ranks: {missing}", flush=True)
            time.sleep(30)

        merged = {}
        for shard_path in glob.glob(f"{base_out_name}_predictions_rank*.jsonl"):
            merged.update(_load_jsonl(shard_path))
        missing_ids = sorted(set(range(len(dataset))) - set(merged))
        if missing_ids:
            raise RuntimeError(
                f"Cannot evaluate: {len(missing_ids)} predictions are missing; "
                f"first missing ids: {missing_ids[:20]}"
            )
        ordered = [merged[idx] for idx in range(len(dataset))]
        merged_gts = [item["gt"] for item in ordered]
        merged_src_texts = [item["src_text"] for item in ordered]
        merged_sources = [item["source"] for item in ordered]
        merged_audio_paths = [item["audio_path"] for item in ordered]
        merged_responses = [item["response"] for item in ordered]

        print(f"Evaluating {args.dataset} ... Total samples: {len(merged_gts)}")

        results = []
        for src_text, gt, response, source, audio_path in zip(
            merged_src_texts,
            merged_gts,
            merged_responses,
            merged_sources,
            merged_audio_paths,
        ):
            results.append({
                # COMET-ready field names (src=transcript, mt=hypothesis,
                # ref=reference).  Legacy names remain for BLEU/resume tools.
                'src': src_text,
                'mt': response,
                'ref': gt,
                'gt': gt,
                'response': response,
                'source': source,
                'audio_path': audio_path,
            })

        results_file = f'{base_out_name}_predictions.json'
        json.dump(results, open(results_file, 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
        print(f"📝 Predictions saved to: {results_file}")

        # 分组
        results_dict = {}
        for item in tqdm(results, desc="Grouping results"):
            src = item["source"]
            results_dict.setdefault(src, []).append(item)

        final_scores = {}

        total_samples_all = 0
        total_ok_all = 0
        total_skipped_all = 0
        per_direction_stats = {}
        skipped_records = []

        for source in results_dict:
            parts = source.split("_")
            if len(parts) >= 3:
                src_code = parts[1]
                tgt_code = parts[2]
            else:
                src_code, tgt_code = "unknown", "unknown"

            eval_lang = tgt_code
            if "ja" in eval_lang:
                sacre_lang = "ja-mecab"
            elif "zh" in eval_lang:
                sacre_lang = "zh"
            else:
                sacre_lang = "13a"

            refs, hyps = [], []
            results_list = results_dict[source]

            detail_file = f"{base_out_name}_{src_code}2{tgt_code}.txt"

            total_cnt = len(results_list)
            ok_cnt = 0
            skipped_cnt = 0
            total_samples_all += total_cnt

            with open(detail_file, "w", encoding="utf-8") as output_txt:
                for result in results_list:
                    gt = result["gt"]
                    response = result["response"]
                    valid_gt = _is_valid_text(gt)
                    valid_resp = _is_valid_text(response)
                    if (not valid_gt) or (not valid_resp):
                        skipped_cnt += 1
                        skipped_records.append({
                            "source": source,
                            "src_lang": src_code,
                            "tgt_lang": tgt_code,
                            "reason": f"invalid_gt={not valid_gt}, invalid_resp={not valid_resp}",
                            "gt": gt,
                            "response": response,
                            "audio_path": result.get("audio_path", None),
                        })
                        continue

                    gt_clean = gt.replace('\n', ' ')
                    resp_clean = response.replace('\n', ' ')
                    output_txt.write(resp_clean + "\t" + gt_clean + "\n")
                    refs.append(gt_clean)
                    hyps.append(resp_clean)
                    ok_cnt += 1

            total_ok_all += ok_cnt
            total_skipped_all += skipped_cnt
            per_direction_stats[source] = {
                "src_lang": src_code,
                "tgt_lang": tgt_code,
                "total": total_cnt,
                "ok": ok_cnt,
                "skipped": skipped_cnt,
                "tokenizer": sacre_lang,
            }

            if len(refs) == 0:
                print(f"Direction: {src_code}->{tgt_code:<10} | Count: {len(refs):<5} | BLEU: N/A | BLEU (lc): N/A")
                final_scores[source] = {
                    "src_lang": src_code,
                    "tgt_lang": tgt_code,
                    "count": 0,
                    "total": total_cnt,
                    "skipped": skipped_cnt,
                    "bleu": None,
                    "bleu_lowercase": None,
                    "tokenizer": sacre_lang
                }
                continue

            bleu = sacrebleu.corpus_bleu(hyps, [refs], tokenize=sacre_lang).score
            bleu_lowercase = sacrebleu.corpus_bleu(hyps, [refs], tokenize=sacre_lang, lowercase=True).score
            print(f"Direction: {src_code}->{tgt_code:<10} | Count: {len(refs):<5} | BLEU: {bleu:.4f} | BLEU (lc): {bleu_lowercase:.4f}")

            final_scores[source] = {
                "src_lang": src_code,
                "tgt_lang": tgt_code,
                "count": len(refs),
                "total": total_cnt,
                "skipped": skipped_cnt,
                "bleu": bleu,
                "bleu_lowercase": bleu_lowercase,
                "tokenizer": sacre_lang
            }

        scores_file = f'{base_out_name}_all_scores.json'
        with open(scores_file, 'w', encoding='utf-8') as f:
            json.dump(final_scores, f, ensure_ascii=False, indent=4)
        print(f"\n✅ All evaluation scores saved to: {scores_file}")

        print("\n========== Summary ==========")
        print(f"Total samples (all directions): {total_samples_all}")
        print(f"Total OK for BLEU:             {total_ok_all}")
        print(f"Total skipped:                {total_skipped_all}")

        skipped_file = f"{base_out_name}_skipped.json"
        with open(skipped_file, "w", encoding="utf-8") as f:
            json.dump({
                "total_samples": total_samples_all,
                "total_ok": total_ok_all,
                "total_skipped": total_skipped_all,
                "per_direction": per_direction_stats,
                "skipped_records": skipped_records,
            }, f, ensure_ascii=False, indent=2)
        print(f"🧾 Skipped details saved to: {skipped_file}")

    hook.remove()
    torch.distributed.destroy_process_group()
