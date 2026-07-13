#!/bin/bash
# Track S — Isaac Gym env setup (GPU 3, timeboxed 3h via `timeout`).
# Follows benchmark/dexgys/README.md Part B + docs/documents/table-reproduce.md
# (TITAN RTX GPU-PhysX segfault workaround: CPU PhysX + graphics device -1).
set -e
cd /workspace/dexter

echo "[track_s] $(date) starting isaacgym venv setup"
uv venv --python 3.8 .venv-isaacgym
source .venv-isaacgym/bin/activate
uv pip install torch numpy scipy

if [ ! -d /tmp/isaacgym ]; then
  echo "[track_s] copying prebuilt isaacgym python pkg from /workspace/isaacgym"
  cp -r /workspace/isaacgym /tmp/isaacgym
fi
uv pip install -e /tmp/isaacgym/python

uv pip install setuptools
uv pip install "git+https://github.com/facebookresearch/pytorch3d.git" --no-build-isolation
uv pip install trimesh lxml open3d six fire rich

cd thirdparty/csdf && uv pip install -e . --no-build-isolation && cd /workspace/dexter
cd thirdparty/pytorch_kinematics && uv pip install -e . --no-build-isolation && cd /workspace/dexter

python -c "import isaacgym; print('[track_s] isaacgym import ok')"

echo "[track_s] $(date) checking validator.py TITAN RTX PhysX patch (should already be applied, uncommitted from a prior session)"
grep -n "physx.use_gpu = False" benchmark/dexgys/validator.py && grep -n "create_sim(self.gpu, -1" benchmark/dexgys/validator.py \
  && echo "[track_s] patch already present, no action needed" \
  || echo "[track_s] WARNING: patch not found in validator.py -- apply docs/documents/table-reproduce.md's fix manually before the completion check"

echo "[track_s] $(date) running completion check: 1 GT grasp -> SimSuccess (via the real success_rate.py CLI, single-object debug mode)"
CUDA_VISIBLE_DEVICES=3 python benchmark/dexgys/success_rate.py \
  --data-path /root/data/dexgys_final \
  --pred-path /workspace/dexter/test_output/dexter_repo_fixed_merged_predictions.json \
  --object_code s10122 --index 0 --no_force --gpu 0
echo "[track_s] $(date) DONE"
