#!/bin/bash
export EXP_NAME=${EXP_NAME:-naive_upcycling}
export OUTPUT_SUFFIX=${OUTPUT_SUFFIX:-qwen3asr_naive_upcycling}
export MODE=naive
export MASTER_PORT=${MASTER_PORT:-7102}
source "$(dirname "$(realpath "$0")")/train_common.sh"
