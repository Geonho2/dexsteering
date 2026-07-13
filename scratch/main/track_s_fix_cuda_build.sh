#!/bin/bash
# Track S fix — this machine's driver is 515.43.04 (CUDA 11.7 max), but the
# generic `uv pip install torch` in track_s_setup_isaacgym.sh resolved
# torch==2.4.1+cu121 (CUDA 12.1 build) -- incompatible ("driver too old,
# found version 11070"). Reinstall torch==2.4.1+cu118 (matches the main
# .venv's proven-working cu118 build) and rebuild pytorch3d/csdf/
# pytorch_kinematics against it (they link the torch ABI at build time).
set -e
cd /workspace/dexter
source .venv-isaacgym/bin/activate

echo "[track_s_fix] $(date) reinstalling torch==2.4.1+cu118"
uv pip uninstall torch torchvision
uv pip install "torch==2.4.1+cu118" "torchvision==0.19.1+cu118" --index-url https://download.pytorch.org/whl/cu118

python -c "import torch; print('[track_s_fix] torch', torch.__version__, torch.version.cuda)"

echo "[track_s_fix] $(date) rebuilding pytorch3d against new torch ABI"
uv pip install --force-reinstall --no-deps --no-build-isolation "git+https://github.com/facebookresearch/pytorch3d.git"

echo "[track_s_fix] $(date) rebuilding csdf"
cd thirdparty/csdf && uv pip install --force-reinstall --no-deps -e . --no-build-isolation && cd /workspace/dexter

echo "[track_s_fix] $(date) rebuilding pytorch_kinematics"
cd thirdparty/pytorch_kinematics && uv pip install --force-reinstall --no-deps -e . --no-build-isolation && cd /workspace/dexter

python -c "import torch, pytorch3d, csdf, pytorch_kinematics, isaacgym; print('[track_s_fix] all imports ok')"

echo "[track_s_fix] $(date) running completion check: 1 GT grasp -> SimSuccess"
CUDA_VISIBLE_DEVICES=3 python benchmark/dexgys/success_rate.py \
  --data-path /root/data/dexgys_final \
  --pred-path /workspace/dexter/test_output/dexter_repo_fixed_merged_predictions.json \
  --object_code s10122 --index 0 --no_force --gpu 0
echo "[track_s_fix] $(date) DONE"
