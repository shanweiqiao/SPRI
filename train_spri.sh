#!/bin/bash
export EXP_NAME=${EXP_NAME:-spri}
export OUTPUT_SUFFIX=${OUTPUT_SUFFIX:-qwen3asr_spri}
export MODE=spri
export MASTER_PORT=${MASTER_PORT:-7100}
source "$(dirname "$(realpath "$0")")/train_common.sh"
