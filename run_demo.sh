#!/bin/bash
# Trail demo on the laptop (CPU), new model segmentation_public.pt
cd "$(dirname "$0")"
PYTHONWARNINGS=ignore exec .venv/bin/python demo_realsense.py realsense --front "${TRAIL_CAMERA:-944122073900}" \
  --checkpoint data/checkpoints/segmentation_public.pt --residual data/checkpoints/residual_policy_gate_best.onnx "$@"
