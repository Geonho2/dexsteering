# New server migration (2026-07-07)

Repo moved to a second bare-metal box (also **4x NVIDIA TITAN RTX, 24GB, Turing
sm_75** — same GPU generation as the [original box](environment-setup.md), 96 cores,
220GB RAM). All 4 GPUs were idle/shared here (no fixed "ours" subset like the
2,3-only split on the old machine) — check `nvidia-smi` before picking one, since
this is still a shared host and other users' jobs come and go (e.g. mid-session,
GPUs 1-3 filled up with another user's job, leaving only GPU 0 free).

## Blocker: driver too old for torch 2.8.0's default cu128 build

`nvidia-smi` reports **driver 515.43.04 (CUDA 11.7 max)** on this host, vs. the
535+ driver on the original box. `pyproject.toml` pins `torch==2.8.0`, which PyPI
resolves to a `cu128` build by default — that build requires driver **>=525.60.13**
(CUDA 12 support) and fails outright:

```
RuntimeError: Unexpected error from cudaGetDeviceCount(). ... Error 803: system has
unsupported display driver / cuda driver combination
```

**Tried and ruled out:** NVIDIA's forward-compatibility packages (`cuda-compat-12-8`,
which drop a newer userspace `libcuda.so` into `LD_LIBRARY_PATH` without touching the
kernel driver) — same Error 803. Forward compat is documented as a datacenter-GPU
feature; it does not work on this consumer TITAN RTX. Upgrading the actual system
driver was ruled out on purpose: this is a shared machine and a driver upgrade needs
the nvidia kernel module reloaded, which would kill any other user's active CUDA
contexts (one was mid-job on GPU 3 at the time) — not attempted without explicit
sign-off, and wasn't needed once the torch-downgrade path worked.

## Fix: pin torch to the latest release still shipping a cu118 wheel

Checked `download.pytorch.org/whl/{cu118,cu121,cu124,cu126}/torch/` — no cu118/121
build exists for 2.8.0; the last torch version with a **cu118** wheel is **2.6.0**.
`transformers>=4.53` only requires `torch>=2.2`, and this is inference-only (loading
`safetensors`), so downgrading is safe for eval purposes (not validated for training).

```bash
apt-get install -y cuda-toolkit-11-8   # for building extensions; toolkit != driver, safe to add
```

`pyproject.toml` changes (local to this machine; revert the `torch`/`torchvision`
version + index bits if moving to a driver >=525 host):

```toml
dependencies = [
    "torch==2.6.0",   # was 2.8.0
    ...
]

[tool.uv.sources]
torch = { index = "pytorch-cu118" }
torchvision = { index = "pytorch-cu118" }
# torch-scatter's pyg index URL also bumped: torch-2.6.0+cu118.html (was 2.8.0+cu128)

[[tool.uv.index]]
name = "pytorch-cu118"
url = "https://download.pytorch.org/whl/cu118"
explicit = true
```

**Gotcha 1 — `uv sync` silently reverts to the default (cu12x) build.** Without the
`tool.uv.sources` override above, `uv sync` re-resolves `torch==2.6.0` from plain
PyPI (which is a cu124-tagged build), clobbering a manually-`uv pip install`ed cu118
wheel. The override must be in `pyproject.toml`, not just a one-off `uv pip install`.
Same applies to `torchvision` — it has no explicit pin in the deps list at all (pulled
in transitively), so it needs the same `tool.uv.sources` treatment or it silently
mismatches torch's CUDA major version (torchvision raises this one loudly at import
time; torch itself does not).

**Gotcha 2 — stale extension wheels survive an index change.** After fixing the
index, `chamferdist` and `torch-fpsample` (both no-build-isolation, compiled against
torch) kept importing a **cached wheel built against the earlier cu124 attempt** —
`uv pip install --reinstall-package X` alone reuses the build cache and doesn't
recompile. Symptom: `undefined symbol: _ZN3c105ErrorC2E...` at import. Fix: add
`--no-cache` (or `uv cache clean <pkg>` first) to force an actual rebuild:

```bash
export CUDA_HOME=/usr/local/cuda-11.8
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH
export FORCE_CUDA=1
export TORCH_CUDA_ARCH_LIST="7.5"
uv pip install --reinstall-package chamferdist --no-build-isolation --no-cache chamferdist
uv pip install --reinstall-package torch-fpsample --no-build-isolation --no-cache \
  "torch-fpsample @ git+https://github.com/leonardodalinky/pytorch_fpsample"
```

`csdf` and `pytorch3d` didn't need the `--no-cache` treatment — they're git/path
sources that `uv sync` rebuilds on its own once the torch pin is right.

## Verified working

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
# 2.6.0+cu118 True
python -c "import dexter.utils.shadowhand"   # csdf/pointops/chamferdist/pytorch3d/torch_fpsample/pytorch_kinematics/torch_scatter chain
```

Full `scripts/test.py` smoke test (2 scenes, `--save-pred`) ran end-to-end on GPU
before committing to the full test-set run — see [table-reproduce.md](table-reproduce.md)
for the `dexter_repo_fixed` checkpoint comparison this setup was done for.

## Throughput note (batch size vs. OOM, single TITAN RTX 24GB)

`scripts/test.py` eval batch size: `batch_size=32` OOM'd (tried to allocate 9GiB more
on top of 16GB already used — PartField's self-attention is the culprit, scales
quadratically with points-per-batch). `batch_size=16` fit comfortably and gave the
best throughput measured (~0.63s/sample vs. ~0.8s/sample at `batch_size=8` and
~1.8s/sample at `batch_size=2`) — used for the full-test-set run.
