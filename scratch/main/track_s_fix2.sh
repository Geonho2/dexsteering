#!/bin/bash
# Track S fix #2 — csdf build failed: system nvcc (CUDA 12.8, matches the
# main .venv) mismatches torch cu118's compiled CUDA version. /usr/local has
# a cuda-11.8 toolkit installed alongside 12.8 -- point CUDA_HOME/PATH at it
# for the csdf/pytorch_kinematics builds only. Also fixes the previous
# script's directory-corruption bug (relative cd after a failed && chain)
# and import-order bug (isaacgym must be imported before torch).
set -e
cd /workspace/dexter
source .venv-isaacgym/bin/activate

export CUDA_HOME=/usr/local/cuda-11.8
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:$LD_LIBRARY_PATH"
nvcc --version | tail -3

echo "[track_s_fix2] $(date) rebuilding csdf against cuda-11.8"
(cd /workspace/dexter/thirdparty/csdf && uv pip install --force-reinstall --no-deps -e . --no-build-isolation)

echo "[track_s_fix2] $(date) rebuilding pytorch_kinematics against cuda-11.8"
(cd /workspace/dexter/thirdparty/pytorch_kinematics && uv pip install --force-reinstall --no-deps -e . --no-build-isolation)

python -c "
import isaacgym
import torch, pytorch3d, csdf, pytorch_kinematics
print('[track_s_fix2] all imports ok, torch', torch.__version__, torch.version.cuda)
"

echo "[track_s_fix2] $(date) running completion check: 1 GT grasp -> SimSuccess"
CUDA_VISIBLE_DEVICES=3 python benchmark/dexgys/success_rate.py \
  --data-path /root/data/dexgys_final \
  --pred-path /workspace/dexter/test_output/dexter_repo_fixed_merged_predictions.json \
  --object_code s10122 --index 0 --no_force --gpu 0
echo "[track_s_fix2] $(date) DONE"
