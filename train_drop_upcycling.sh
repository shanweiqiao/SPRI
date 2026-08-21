#!/bin/bash
export EXP_NAME=${EXP_NAME:-drop_upcycling}
export OUTPUT_SUFFIX=${OUTPUT_SUFFIX:-qwen3asr_drop_upcycling}
export MODE=drop
export MASTER_PORT=${MASTER_PORT:-7103}
source "$(dirname "$(realpath "$0")")/train_common.sh"
