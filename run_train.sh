#!/bin/bash
# ============================================================
# CADmium Reversed Training - Launch Script
# JSON CAD Sequence -> Text Description
# Based on: https://arxiv.org/abs/2507.09792
# ============================================================

set -e

# ── Install dependencies ──
echo "=== Installing dependencies ==="
pip install -r requirements.txt

# ── Single GPU training ──
echo "=== Starting training ==="
python train.py --config config.yaml

# ── For multi-GPU with accelerate, use instead: ──
# accelerate launch --num_processes=4 train.py --config config.yaml

# ── For multi-GPU with FSDP (as in the paper): ──
# accelerate launch \
#   --multi_gpu \
#   --num_processes=4 \
#   --use_fsdp \
#   --fsdp_sharding_strategy=FULL_SHARD \
#   --fsdp_auto_wrap_policy=TRANSFORMER_BASED_WRAP \
#   --fsdp_backward_prefetch=BACKWARD_PRE \
#   --fsdp_state_dict_type=SHARDED_STATE_DICT \
#   train.py --config config.yaml
