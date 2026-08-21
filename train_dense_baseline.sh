#!/bin/bash
export EXP_NAME=${EXP_NAME:-dense}
export OUTPUT_SUFFIX=${OUTPUT_SUFFIX:-qwen3asr_dense}
export MODE=dense
export MASTER_PORT=${MASTER_PORT:-7101}
source "$(dirname "$(realpath "$0")")/train_common.sh"
