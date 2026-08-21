[English](README.md) | **中文**

# SPRI：面向数据受限 MoE Upcycling 的 SVD 分区残差初始化

[论文（arXiv）](https://arxiv.org/abs/2606.16456) |
[基础模型](https://huggingface.co/Qwen/Qwen3-ASR-0.6B) |
[CoVoST 2 数据](https://huggingface.co/datasets/fixie-ai/covost2) |
[Europarl-ST 数据](https://huggingface.co/datasets/tj-solergibert/Europarl-ST)

本仓库提供 SPRI 基于 Qwen3-ASR 的语音到文本翻译（S2TT）主训练和评测代码。

## 模型结构与主实验结果

![SPRI 模型结构](assets/spri_pipeline.png)

![CoVoST 2 主实验结果](assets/main_results.png)

## 环境配置

参考配置为 Python 3.12、PyTorch 2.8.0 + CUDA 12.8、Transformers 4.57.6 和
Accelerate 1.12.0。

先安装系统音频依赖：

```bash
sudo apt-get update
sudo apt-get install -y ffmpeg libsndfile1
```

在仓库根目录创建环境：

```bash
conda create -n qwen3-asr python=3.12 pip -y
conda activate qwen3-asr

pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
pip install -e ".[research]"
```

如果机器使用其他 CUDA 版本，请将 PyTorch 命令替换为官方安装页面给出的匹配命令。
安装后检查环境：

```bash
python -c "import torch, transformers, accelerate, sacrebleu; \
print(torch.__version__, torch.version.cuda, transformers.__version__, \
accelerate.__version__, sacrebleu.__version__)"
```

下载基础模型。下文的 `MODEL_PATH` 和 `PROCESSOR_PATH` 都应指向这个目录，且目录
中必须包含 `model.safetensors`：

```bash
hf download Qwen/Qwen3-ASR-0.6B \
  --local-dir /path/to/Qwen3-ASR-0.6B
```

## 数据

主训练集使用 CoVoST 2 和 Europarl-ST 中以英语为源语言的 S2TT 数据，评测使用
CoVoST 2 全部 15 个 English-to-X 翻译方向。

| 数据源 | 主实验用途 |
|---|---|
| [CoVoST 2](https://huggingface.co/datasets/fixie-ai/covost2) | 6,451.9 小时训练数据、15 个目标语言及 CoVoST 2 测试集 |
| [Europarl-ST](https://huggingface.co/datasets/tj-solergibert/Europarl-ST) | 482.0 小时训练数据，目标语言为 `de`、`pt`、`fr`、`es`、`nl`、`pl`、`it` 和 `ro` |

所链接的 `fixie-ai/covost2` 是不完整的处理后镜像，单独使用它无法获得完整的 15
方向训练集。语料定义见 [CoVoST 2 官方数据集卡](https://huggingface.co/datasets/facebook/covost2/blob/main/README.md)。
本仓库不分发最终处理后的混合数据，也不包含从原始数据构建该混合数据的脚本。

训练和评测均读取通过 `DatasetDict.save_to_disk` 保存的 Hugging Face
`DatasetDict`，字段要求如下：

| 字段 | 内容 |
|---|---|
| `audio` | 包含内嵌 `bytes` 或可读取本地 `path` 的音频对象 |
| `src_lang` | 源语言代码；主实验为 `en` |
| `tgt_lang` | 目标语言代码，例如 `de`、`zh-CN` 或 `sv-SE` |
| `sentence` | 源语言转写文本 |
| `translation` | 目标语言参考翻译 |

训练数据路径必须包含 `train` 和 `validation` split；评测数据路径必须包含 `test`
split。为了匹配论文数据，在调用 `save_to_disk` 前应过滤音频超过 15 秒或分词后
prompt 超过 512 tokens 的样本。数据加载器会将音频重采样到 16 kHz。

## 训练

启动训练时需要设置以下机器相关路径：

| 环境变量 | 含义 | 默认值 |
|---|---|---|
| `MODEL_PATH` | 本地 Qwen3-ASR-0.6B 目录 | 必填 |
| `PROCESSOR_PATH` | Processor/tokenizer 目录 | `MODEL_PATH` |
| `TRAIN_FILE` | 保存后的训练 `DatasetDict` | 必填 |
| `OUTPUT_BASE_DIR` | checkpoint 和日志的上级目录 | `./outputs` |
| `DEVICE_LIST` | CUDA 设备编号 | `0,1,2,3,4,5,6,7` |
| `GPU_NUM` | 分布式进程数 | `8` |
| `PY` | Python 可执行文件 | 当前环境中的 `python` |

启动论文默认 SPRI 实验：

```bash
MODEL_PATH=/path/to/Qwen3-ASR-0.6B \
PROCESSOR_PATH=/path/to/Qwen3-ASR-0.6B \
TRAIN_FILE=/path/to/processed_s2tt_dataset \
OUTPUT_BASE_DIR=/path/to/outputs \
DEVICE_LIST=0,1,2,3,4,5,6,7 \
GPU_NUM=8 \
bash train_spri.sh
```

以下主实验启动脚本使用相同的路径和运行环境变量：

| 实验 | 启动脚本 |
|---|---|
| SPRI | `train_spri.sh` |
| Dense fine-tuning | `train_dense_baseline.sh` |
| Naive Upcycling | `train_naive_upcycling.sh` |
| Drop-Upcycling | `train_drop_upcycling.sh` |

论文默认训练参数：

| 参数 | 数值 |
|---|---:|
| 基础模型 | Qwen3-ASR-0.6B |
| 硬件 / 精度 | 8 × H800 80 GB / bf16 |
| MoE 层位置 | 每隔 4 个解码器层 |
| 路由 / 共享专家数 | 8 / 1 |
| 路由 Top-k | 2 |
| Epochs | 1 |
| 每设备 batch size | MoE 为 8；Dense 为 16 |
| 梯度累积 | MoE 为 16；Dense 为 8 |
| 全局 batch size | 1024 |
| 优化器 | AdamW |
| 最大学习率 | `2e-5` |
| 调度器 / warmup 比例 | linear / `0.02` |
| 最大序列长度 | 768 |
| SPRI 残差比例 `rho` | `1e-3` |
| SPRI 第一阶段比例 `tau` | `0.1` |
| SVD 分区 | contiguous |
| 负载均衡系数 | `1e-2`，只加入一次 |
| Router z-loss | 关闭 |
| Drop-Upcycling 重置比例 | `0.5` |
| 随机种子 | 42 |
| DataLoader workers | 8 |
| 日志 / checkpoint 间隔 | 10 / 1000 steps |
| 最多保留 checkpoint 数 | 100 |

可以通过环境变量覆盖启动脚本默认值，例如：

```bash
LR=1e-5 BATCH_SIZE=4 GRAD_ACC=32 SAVE_STEPS=500 \
SVD_RESIDUAL_RATIO=1e-3 SVD_UNFREEZE_GATEUP_RATIO=0.1 \
bash train_spri.sh
```

模型构造和单步优化器冒烟测试：

```bash
GPU_NUM=2 DEVICE_LIST=0,1 MAX_TRAIN_SAMPLES=4 MAX_STEPS=1 \
NUM_WORKERS=0 bash train_spri.sh
```

从相同输出目录下最新的 checkpoint 恢复，或显式指定 checkpoint：

```bash
RESUME=1 bash train_spri.sh

RESUME=1 \
RESUME_FROM=/path/to/outputs/qwen3asr_spri/checkpoint-9000 \
bash train_spri.sh
```

## 推断与 BLEU 评测

需要在命令中替换以下路径：

- `--checkpoint`：训练保存的 checkpoint 目录。
- `--processor_model`：基础 Qwen3-ASR-0.6B 目录。
- `--covost_data_path`：包含 CoVoST 2 `test` split 的已保存 `DatasetDict`。
- `--out_path`：输出文件前缀；不要让并发任务使用相同前缀。

对 MoE checkpoint 运行分布式解码：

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

Dense checkpoint 使用 `--dense_model 1` 代替 `--moe_model 1`。快速测试可以增加
`--max_samples 10`，它会限制每个语言方向的解码样本数。

评测脚本会生成可恢复的各 rank JSONL 分片、合并后的 `*_predictions.json`，以及
包含各语言方向 sacreBLEU 的 `*_all_scores.json`。合并后的每条预测都包含 `src`、
`mt` 和 `ref`，因此后续计算 COMET 无需重新解码。

## 检查

```bash
python -m pytest -q tests
python -m compileall -q qwen_asr spri qwen3_asr_sft.py evaluate_st_new.py
bash -n train_spri.sh train_common.sh
```

代码使用 Apache License 2.0 发布，并基于
[Qwen3-ASR](https://github.com/QwenLM/Qwen3-ASR)。
