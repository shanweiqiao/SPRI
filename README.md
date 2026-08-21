**English** | [中文](README_CN.md)

# SPRI: SVD-Partitioned Residual Initialization for Data-Constrained MoE Upcycling

[Paper (arXiv)](https://arxiv.org/abs/2606.16456) |
[Base model](https://huggingface.co/Qwen/Qwen3-ASR-0.6B) |
[CoVoST 2 data](https://huggingface.co/datasets/fixie-ai/covost2) |
[Europarl-ST data](https://huggingface.co/datasets/tj-solergibert/Europarl-ST)

This repository contains the main Qwen3-ASR speech-to-text translation (S2TT)
training and evaluation code for SPRI.

## Architecture and main results

![SPRI architecture](assets/spri_pipeline.png)

![Main CoVoST 2 results](assets/main_results.png)

## Environment

The reference setup is Python 3.12, PyTorch 2.8.0 with CUDA 12.8,
Transformers 4.57.6, and Accelerate 1.12.0.

Install the system audio libraries first:

```bash
sudo apt-get update
sudo apt-get install -y ffmpeg libsndfile1
```

Create the environment from the repository root:

```bash
conda create -n qwen3-asr python=3.12 pip -y
conda activate qwen3-asr

pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
pip install -e ".[research]"
```

If the machine uses another CUDA version, replace the PyTorch command with the
matching command from the official PyTorch installer. Verify the environment:

```bash
python -c "import torch, transformers, accelerate, sacrebleu; \
print(torch.__version__, torch.version.cuda, transformers.__version__, \
accelerate.__version__, sacrebleu.__version__)"
```

Download the base model. `MODEL_PATH` and `PROCESSOR_PATH` used below should
point to this directory, which must contain `model.safetensors`:

```bash
hf download Qwen/Qwen3-ASR-0.6B \
  --local-dir /path/to/Qwen3-ASR-0.6B
```

## Data

The main training mixture uses English-source S2TT pairs from CoVoST 2 and
Europarl-ST. Evaluation uses all 15 English-to-X CoVoST 2 directions.

| Source | Main-experiment use |
|---|---|
| [CoVoST 2](https://huggingface.co/datasets/fixie-ai/covost2) | 6,451.9 training hours, 15 target languages, and CoVoST 2 test sets |
| [Europarl-ST](https://huggingface.co/datasets/tj-solergibert/Europarl-ST) | 482.0 training hours for `de`, `pt`, `fr`, `es`, `nl`, `pl`, `it`, and `ro` |

The linked `fixie-ai/covost2` repository is a partial processed mirror; by
itself it does not contain the complete 15-direction training split. See the
[canonical CoVoST 2 card](https://huggingface.co/datasets/facebook/covost2/blob/main/README.md)
for the corpus definition. This repository does not distribute the final
processed mixture or a raw-to-mixture conversion script.

Both training and evaluation load a Hugging Face `DatasetDict` saved with
`DatasetDict.save_to_disk`. Use the following schema:

| Field | Content |
|---|---|
| `audio` | Audio object with embedded `bytes` or a readable local `path` |
| `src_lang` | Source language code; `en` for the main experiment |
| `tgt_lang` | Target language code, such as `de`, `zh-CN`, or `sv-SE` |
| `sentence` | Source-language transcript |
| `translation` | Target-language reference translation |

The training path must contain `train` and `validation` splits. The evaluation
path must contain a `test` split. To match the paper data, filter audio longer
than 15 seconds and examples whose tokenized prompt exceeds 512 tokens before
calling `save_to_disk`. Audio is resampled to 16 kHz by the loaders.

## Training

Set these machine-specific paths when launching a run:

| Variable | Meaning | Default |
|---|---|---|
| `MODEL_PATH` | Local Qwen3-ASR-0.6B directory | required |
| `PROCESSOR_PATH` | Processor/tokenizer directory | `MODEL_PATH` |
| `TRAIN_FILE` | Saved training `DatasetDict` | required |
| `OUTPUT_BASE_DIR` | Parent directory for checkpoints and logs | `./outputs` |
| `DEVICE_LIST` | CUDA device IDs | `0,1,2,3,4,5,6,7` |
| `GPU_NUM` | Number of distributed processes | `8` |
| `PY` | Python executable | `python` from the active environment |

Run the paper-default SPRI experiment:

```bash
MODEL_PATH=/path/to/Qwen3-ASR-0.6B \
PROCESSOR_PATH=/path/to/Qwen3-ASR-0.6B \
TRAIN_FILE=/path/to/processed_s2tt_dataset \
OUTPUT_BASE_DIR=/path/to/outputs \
DEVICE_LIST=0,1,2,3,4,5,6,7 \
GPU_NUM=8 \
bash train_spri.sh
```

The main launchers share the same path and runtime variables:

| Experiment | Launcher |
|---|---|
| SPRI | `train_spri.sh` |
| Dense fine-tuning | `train_dense_baseline.sh` |
| Naive Upcycling | `train_naive_upcycling.sh` |
| Drop-Upcycling | `train_drop_upcycling.sh` |

Paper-default training parameters:

| Parameter | Value |
|---|---:|
| Base model | Qwen3-ASR-0.6B |
| Hardware / precision | 8 × H800 80 GB / bf16 |
| MoE placement | every 4 decoder layers |
| Routed / shared experts | 8 / 1 |
| Routing Top-k | 2 |
| Epochs | 1 |
| Per-device batch size | 8 for MoE; 16 for Dense |
| Gradient accumulation | 16 for MoE; 8 for Dense |
| Global batch size | 1024 |
| Optimizer | AdamW |
| Peak learning rate | `2e-5` |
| Scheduler / warmup ratio | linear / `0.02` |
| Maximum sequence length | 768 |
| SPRI residual ratio `rho` | `1e-3` |
| SPRI stage-1 ratio `tau` | `0.1` |
| SVD partition | contiguous |
| Load-balancing coefficient | `1e-2`, added once |
| Router z-loss | disabled |
| Drop-Upcycling reset ratio | `0.5` |
| Seed | 42 |
| DataLoader workers | 8 |
| Logging / checkpoint interval | 10 / 1000 steps |
| Maximum retained checkpoints | 100 |

Launcher defaults can be overridden with environment variables. For example:

```bash
LR=1e-5 BATCH_SIZE=4 GRAD_ACC=32 SAVE_STEPS=500 \
SVD_RESIDUAL_RATIO=1e-3 SVD_UNFREEZE_GATEUP_RATIO=0.1 \
bash train_spri.sh
```

For a construction and one-step optimizer smoke test:

```bash
GPU_NUM=2 DEVICE_LIST=0,1 MAX_TRAIN_SAMPLES=4 MAX_STEPS=1 \
NUM_WORKERS=0 bash train_spri.sh
```

Resume from the newest checkpoint in the same output directory, or specify one:

```bash
RESUME=1 bash train_spri.sh

RESUME=1 \
RESUME_FROM=/path/to/outputs/qwen3asr_spri/checkpoint-9000 \
bash train_spri.sh
```

## Inference and BLEU evaluation

Replace the following paths in the command:

- `--checkpoint`: a saved training checkpoint directory.
- `--processor_model`: the base Qwen3-ASR-0.6B directory.
- `--covost_data_path`: a saved `DatasetDict` containing the CoVoST 2 `test` split.
- `--out_path`: an output file prefix; do not reuse it for concurrent runs.

Run distributed decoding for an MoE checkpoint:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
python -m torch.distributed.run \
  --nproc_per_node 8 \
  --master_port 29582 \
  evaluate_st_new.py \
  --checkpoint /path/to/outputs/qwen3asr_spri/checkpoint-10298 \
  --processor_model /path/to/Qwen3-ASR-0.6B \
  --covost_data_path /path/to/covost2_saved_dataset \
  --dataset covost2 \
  --batch-size 16 \
  --num-workers 8 \
  --moe_model 1 \
  --out_path /path/to/decode/spri_test \
  --resume
```

Use `--dense_model 1` instead of `--moe_model 1` for a Dense checkpoint. Add
`--max_samples 10` for a quick per-direction decoding test.

The evaluator writes resumable per-rank JSONL shards, merged
`*_predictions.json`, and per-direction sacreBLEU results in
`*_all_scores.json`. Each merged prediction contains `src`, `mt`, and `ref`, so
COMET can be computed later without decoding again.

## Checks

```bash
python -m pytest -q tests
python -m compileall -q qwen_asr spri qwen3_asr_sft.py evaluate_st_new.py
bash -n train_spri.sh train_common.sh
```

The code is released under Apache License 2.0 and builds on
[Qwen3-ASR](https://github.com/QwenLM/Qwen3-ASR).
