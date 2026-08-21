#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

device_list=${DEVICE_LIST:-0,1,2,3,4,5,6,7}
gpu_num=${GPU_NUM:-8}

mode=${MODE:-spri}
exp_name=${EXP_NAME:?EXP_NAME is required}
output_suffix=${OUTPUT_SUFFIX:-qwen3asr_${exp_name}}

model_path=${MODEL_PATH:?Set MODEL_PATH to a local Qwen3-ASR model directory}
processor_path=${PROCESSOR_PATH:-${model_path}}
train_file=${TRAIN_FILE:?Set TRAIN_FILE to a Hugging Face dataset saved to disk}
output_tag="${OUTPUT_BASE_DIR:-${script_dir}/outputs}/${output_suffix}"
train_script="${script_dir}/qwen3_asr_sft.py"

seed=${SEED:-42}
max_train_samples=${MAX_TRAIN_SAMPLES:-0}
train_sample_fraction=${TRAIN_SAMPLE_FRACTION:-0}
master_port=${MASTER_PORT:-6987}
py=${PY:-python}
disable_shared_expert=${DISABLE_SHARED_EXPERT:-0}
n_routed_experts=${N_ROUTED_EXPERTS:-0}
num_experts_per_tok=${NUM_EXPERTS_PER_TOK:-0}
resume=${RESUME:-0}
resume_from=${RESUME_FROM:-}

batch_size=${BATCH_SIZE:-8}
grad_acc=${GRAD_ACC:-16}
if [[ "${mode}" == "dense" ]]; then
  batch_size=${BATCH_SIZE:-16}
  grad_acc=${GRAD_ACC:-8}
fi

mkdir -p "${output_tag}"
code_save_path="${output_tag}/code_save"
mkdir -p "${code_save_path}"

export CUDA_VISIBLE_DEVICES="${device_list}"

common_args=(
  --model_path "${model_path}"
  --processor_path "${processor_path}"
  --train_file "${train_file}"
  --output_dir "${output_tag}"
  --batch_size "${batch_size}"
  --grad_acc "${grad_acc}"
  --lr "${LR:-2e-5}"
  --epochs "${EPOCHS:-1}"
  --save_steps "${SAVE_STEPS:-1000}"
  --save_total_limit "${SAVE_TOTAL_LIMIT:-100}"
  --log_steps "${LOG_STEPS:-10}"
  --report_to "${REPORT_TO:-tensorboard}"
  --model_max_length "${MODEL_MAX_LENGTH:-768}"
  --num_workers "${NUM_WORKERS:-8}"
  --seed "${seed}"
)

if [[ "${max_train_samples}" != "0" ]]; then
  common_args+=(--max_train_samples "${max_train_samples}")
fi
if [[ "${train_sample_fraction}" != "0" ]]; then
  common_args+=(--train_sample_fraction "${train_sample_fraction}")
fi
if [[ "${disable_shared_expert}" != "0" ]]; then
  common_args+=(--disable_shared_expert "${disable_shared_expert}")
fi
if [[ "${n_routed_experts}" != "0" ]]; then
  common_args+=(--n_routed_experts "${n_routed_experts}")
fi
if [[ "${num_experts_per_tok}" != "0" ]]; then
  common_args+=(--num_experts_per_tok "${num_experts_per_tok}")
fi
if [[ "${resume}" != "0" ]]; then
  common_args+=(--resume "${resume}")
fi
if [[ -n "${resume_from}" ]]; then
  common_args+=(--resume_from "${resume_from}")
fi

case "${mode}" in
  dense)
    method_args=(--load_moe_upcycling 0)
    ;;
  naive)
    method_args=(
      --load_moe_upcycling 1
      --svd_scheme naive-upcycling
    )
    ;;
  drop)
    method_args=(
      --load_moe_upcycling 1
      --svd_scheme drop-upcycling
      --drop_upcycling_ratio "${DROP_UPCYCLING_RATIO:-0.5}"
    )
    ;;
  spri)
    method_args=(
      --load_moe_upcycling 1
      --svd_scheme dense-residual
      --svd_top_k "${SVD_TOP_K:-2}"
      --svd_unfreeze_gateup_ratio "${SVD_UNFREEZE_GATEUP_RATIO:-0.1}"
      --svd_residual_ratio "${SVD_RESIDUAL_RATIO:-1e-3}"
      --svd_partition_strategy contiguous
      --svd_router_log_steps "${SVD_ROUTER_LOG_STEPS:-10}"
    )
    ;;
  *)
    echo "Unknown MODE=${mode}; expected dense, naive, drop, or spri" >&2
    exit 2
    ;;
esac

script_path=$(realpath "${BASH_SOURCE[1]:-$0}")
common_path=$(realpath "${BASH_SOURCE[0]}")
cp "${script_path}" "${code_save_path}/"
cp "${common_path}" "${code_save_path}/"

timestamp=$(date +"%Y%m%d_%H%M%S")
save_cmd="${output_tag}/train_${timestamp}.log"

echo "[SPRI] Python command: ${py}"
"${py}" -c "import sys; print('[SPRI] Python executable:', sys.executable)"

cmd=(
  "${py}" -m torch.distributed.run
  --nproc_per_node "${gpu_num}"
  --nnodes 1
  --node_rank 0
  --master_addr localhost
  --master_port "${master_port}"
  "${train_script}"
  "${common_args[@]}"
  "${method_args[@]}"
)

printf '%q ' "${cmd[@]}"
printf '\n'
"${cmd[@]}" 2>&1 | tee "${save_cmd}"
