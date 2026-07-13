# Environment setup (native, non-Docker)

Set up 2026-06-23/24 on a bare-metal box with **4x NVIDIA TITAN RTX** (Turing, sm_75,
24GB each). Only GPU indices **2,3** are ours to use — 0,1 belong to other work on this
shared machine. No `docker` binary available, so this is a native `uv` install rather
than the repo's `docker/Dockerfile` path.

## Install

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh   # -> ~/.local/bin, then: source ~/.local/bin/env
```

The system only had CUDA 11.7 (`nvcc`), but `torch==2.8.0` resolves to the `cu128` build
by default on PyPI. Installed `cuda-toolkit-12-8` via apt (the NVIDIA repo was already
configured at `/etc/apt/sources.list.d/cuda-ubuntu2204-x86_64.list`) so nvcc matches
torch's CUDA version for the source-built extensions (pointops, torch-fpsample,
chamferdist, pytorch3d, csdf). Lives at `/usr/local/cuda-12.8`; CUDA 11.7 is still at
`/usr/local/cuda-11.7` (kept — needed again for the Isaac Gym env, see
[baseline-validation.md](baseline-validation.md)).

The repo's `docker/Dockerfile` sets `TORCH_CUDA_ARCH_LIST="9.0 8.6 8.0"` (H100/A6000/A100)
— wrong for Turing. **Must override `TORCH_CUDA_ARCH_LIST="7.5"`** before building, or the
CUDA extensions won't contain sm_75 kernels and will fail at runtime on these GPUs.

```bash
export CUDA_HOME=/usr/local/cuda-12.8
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH
export FORCE_CUDA=1
export TORCH_CUDA_ARCH_LIST="7.5"
uv sync
```

### `uv sync` chicken-and-egg build failure

`uv sync` failed twice with `ModuleNotFoundError: No module named 'setuptools'` / `'torch'`
when building the `[tool.uv] no-build-isolation-package` entries (pointops,
torch-fpsample, chamferdist, pytorch3d, csdf). Their `setup.py` imports
setuptools/torch at *metadata-prep* time, before phase-1 of `uv sync` has installed those
into the venv.

**Fix** — pre-install both into `.venv` before running `uv sync`:

```bash
uv pip install setuptools
uv pip install torch==2.8.0   # exact pin matches pyproject.toml's torch==2.8.0
uv sync                       # now completes cleanly, reuses the pinned torch
```

### `csdf` extension breaks after a venv/torch change

`thirdparty/csdf` is editable-installed (`__editable__.csdf-0.0.1.pth` maps `csdf` ->
`thirdparty/csdf/csdf`), and its compiled `_C.so` is tied to the exact torch build/ABI
and Python version used when it was built. Symptom: `ImportError:
.../csdf/_C.so: undefined symbol: _ZN3c106detail23torchInternalAssertFailE...` on
`import dexter.models...` (the chain is `modeling_dexter -> loss ->
utils/shadowhand -> csdf`, so this breaks even plain inference, not just the hand
metrics). Confirmed cause once: the on-disk `_C.so` was a stale build for
`cpython-38` while the active venv is `cpython-3.11` + torch `2.8.0+cu128`. Fix —
rebuild against the *active* venv (plain `pip`/`python -m pip` may not be the venv's
pip; use `uv` explicitly):

```bash
source .venv/bin/activate
uv pip install -e ./thirdparty/csdf --no-build-isolation   # needs nvcc matching torch's CUDA (12.8 here)
python -c "import dexter.utils.shadowhand"                 # sanity check
```

## Runtime gotchas

- **Naive multi-GPU crashes.** Setting `CUDA_VISIBLE_DEVICES=2,3` and running
  `scripts/train.py` directly makes HF `Trainer` wrap the model in plain
  `nn.DataParallel`, which crashes with `RuntimeError: expected scalar type BFloat16 but
  found Float` in `modeling_dexter.py`'s `pc_proj` layernorm. Use single-GPU
  (`CUDA_VISIBLE_DEVICES=2`) for quick checks, or `accelerate launch --num_processes 2
  --mixed_precision bf16 scripts/train.py ...` for real multi-GPU (DDP avoids this).
- **OOM at the default batch size.** `training.batch_size=8` (repo default) and even `4`
  OOM on a 24GB TITAN RTX with the default `dexter` model (Qwen2.5-0.5B + partfield
  encoder, bf16). `batch_size=1` + `training.gradient_checkpointing=true` fits and trains
  successfully. Tune down for real runs; consider grad_accum_steps to compensate.
- **wandb** defaults to `enabled: true` (`configs/config.yaml`). Override with
  `wandb.enabled=false` on the CLI for fast local runs instead of logging in.
- `scripts/test.py` is single-process — it does **not** support multi-GPU distributed
  eval. Splitting `CUDA_VISIBLE_DEVICES` across it triggers the same DataParallel/bf16
  crash as training. To use 2 GPUs for eval, run two independent single-GPU processes
  on two manually-split halves of the test set (see "Splitting a DexGYS split" below),
  then merge results.

## Data

Only **DexGYS** was downloaded (Dexonomy skipped — the full HF repo is ~121GB, DexGYS
alone is ~4.3GB):

```bash
hf download --repo-type dataset EunhaPark/project_dexter --include "dexgys.tar.gz" --local-dir datasets
tar -xzf datasets/dexgys.tar.gz -C /root/data
# -> /root/data/dexgys_final, matches configs/data/dexgys.yaml's default `path:` — no override needed
```

### Splitting a DexGYS split for 2-GPU parallel eval

DexGYS scene lines in `{split}.txt` do **not** carry equal sample weight — a scene with
no explicit `:index` expands to *all* of that scene's `grasps.json` entries, and grasp
counts per scene vary wildly (e.g. test split: 1 to 218 grasps per scene). Splitting
`test.txt` evenly by **line count** gave a 6425/2677 sample imbalance. Balance by actual
sample count instead, with a greedy bin-pack over scenes sorted by grasp count
descending — gives near-exact halves (e.g. 4550/4549 over 9099 samples). Then run two
processes with `--split <half_file_stem>` (no code changes needed, `scripts/test.py`
already exposes `--split`), each pinned to one GPU via `CUDA_VISIBLE_DEVICES`.
