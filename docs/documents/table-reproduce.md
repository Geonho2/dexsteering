# Baseline checkpoint validation (`dexter_repo` / `dexter_repo_fixed`)

Validated a colleague-provided checkpoint against the DexGYS test set to confirm it
trained correctly before building on it (steering experiments, architecture changes).
Done 2026-06-23/24. See [environment-setup.md](environment-setup.md) for the underlying
env.

## Checkpoint location & quirks

```
checkpoints/dexter_repo/config.yaml          # training config (reproducibility)
checkpoints/dexter_repo/final/config.json    # HF model config
checkpoints/dexter_repo/final/model.safetensors  # ~1.2GB, the actual weights
```

`scripts/test.py --checkpoint-dir` should point at the `final/` subdir (where
`model.safetensors` lives); it auto-finds `config.yaml` in the parent dir if not present
in `checkpoint_dir` itself.

**Gotcha:** the checkpoint's embedded `config.yaml` has `data.path: /datasets/dexgys_final`
(the colleague's own Docker mount path) — doesn't exist here. Always override with
`--data-dir /root/data/dexgys_final` when running `scripts/test.py` against this
checkpoint, or it 404s.

## Part A — quality metrics: `scripts/test.py` vs `benchmark/dexgys/chamfer.py`

Running `scripts/test.py --save-pred` and reading its inline `eval_hand_chamfer` /
`eval_cmap` gave numbers **2-3x worse** than the paper. Root cause (confirmed via a
GitHub issue + reproduced here): `scripts/test.py`'s inline eval compares the predicted
grasp against a **single** ground-truth grasp. DexGYS allows multiple valid GT grasps per
(object, language instruction) pair (avg ~33 per group in the test set) — `scripts/test.py`
doesn't search across them. `benchmark/dexgys/chamfer.py` does the correct thing: it
collects *all* valid GT grasps for that (object, instruction) group and does a Hungarian
best-match (`scipy.optimize.linear_sum_assignment`, weighted qpos+translation+rotation
cost) before computing chamfer/cmap against the matched one.

This is confirmed by the metrics that *don't* change: `obj_penetration` and
`self_penetration` only depend on the predicted hand + object/itself, not on which GT is
used for comparison — and indeed they came out nearly identical between the two methods,
while chamfer/cmap (which directly compare pred vs a specific GT) dropped 2-3x. Always use
`benchmark/dexgys/chamfer.py` (Part A in the benchmark README) for numbers that are
comparable to the paper, not `scripts/test.py`'s inline eval.

```bash
python -m benchmark.dexgys.chamfer --pred-path <predictions.json> --data-path /root/data/dexgys_final --use-dashboard false
```

Runtime: ~0.17s/sample + ~11s fixed overhead (single GPU, no VLM generation — much
cheaper than `scripts/test.py`'s autoregressive eval). Full DexGYS test set (9099
samples): ~25 min on 1 GPU.

### Result (full DexGYS test set, 9068/9099 samples — 31 skipped, no unique GT match)

| metric | value |
|---|---|
| hand_chamfer_loss | 1.5642 |
| cmap_loss | 0.0366 |
| obj_penetration_loss | 0.000141 |
| self_penetration_loss | 0.001602 |

## Part B — Isaac Gym success rate

`/workspace/isaacgym` (Preview 4, prebuilt for py3.6/3.7/3.8 — `gym_38.so` present) was
already extracted on this machine from prior (non-dexter) DexGYS work and is directly
reusable. Set up per the [benchmark README](../benchmark/dexgys/README.md) Part B
instructions: separate `.venv-isaacgym` (Python 3.8), `torch==2.4.1+cu121` (latest that
still supports py3.8), then rebuilt `pytorch3d`/`csdf`/`pytorch_kinematics` from source
(CUDA 12.8 nvcc + `TORCH_CUDA_ARCH_LIST=7.5` again, same as the main env).

### Critical bug + fix: GPU PhysX segfaults on this hardware

**GPU PhysX context creation crashes (SIGSEGV) on this machine** — Turing TITAN RTX +
NVIDIA driver 535.288.01 + Isaac Gym Preview 4's bundled CUDA-11 PhysX binaries. Reproduced
with a minimal `gym.create_sim(...)` call, isolated from any of our own code — it's not a
validator.py / pytorch3d / our-stack issue. CPU PhysX works fine. Also: passing a real GPU
index as the **graphics** device still segfaults even with `physx.use_gpu=False` — the
graphics device must be `-1` (no rendering at all) to avoid any CUDA context creation.

This matches the benchmark README's documented fallback ("Hopper/Blackwell not reliably
supported — use Ampere or run physics on CPU"), just triggered by Turing + this driver
combo too, not only the newer architectures it explicitly calls out.

**Patch applied to `benchmark/dexgys/validator.py`** (uncommitted, local to this machine —
revert if moving to an Ampere+ GPU where GPU PhysX works):
- `self.sim_params.physx.use_gpu = True` → `False` (in `__init__`)
- `gym.create_sim(self.gpu, self.gpu, ...)` → `gym.create_sim(self.gpu, -1, ...)`
  (in both `__init__` and `reset_simulator`)

### Performance & result

CPU PhysX is plenty fast here: each worker only used ~1.4 CPU cores on average (measured
via `user+sys` vs wall time), so high `--parallel` is safe on a 96-core box without
contention. Full benchmark (306 objects, 9099 grasps, `--parallel 32`) finished in
**5m26s**, 0 worker failures.

```bash
CUDA_VISIBLE_DEVICES=2 .venv-isaacgym/bin/python benchmark/dexgys/success_rate.py \
  --data-path /root/data/dexgys_final \
  --pred-path <predictions.json> \
  --no_force --gpu 0 --parallel 32
```

**Result: 5882/9099 = 64.6% overall success rate** — paper reports 67%. Close enough to
call the checkpoint correctly trained and the eval pipeline (both Part A and Part B)
correctly wired up.

## Part C — `dexter_repo_fixed` checkpoint comparison (2026-07-07, new server)

A colleague found an issue with the original training run, retrained, and dropped the
new checkpoint at `checkpoints/dexter_repo_fixed/` (no `final/` subdir — `config.yaml`,
`config.json`, `model.safetensors` sit directly in that dir; `scripts/test.py
--checkpoint-dir checkpoints/dexter_repo_fixed` picks up `config.yaml` from the same
dir, no override needed). Done on the [new server](new-server-migration.md) (env had
to be rebuilt there — torch downgraded to 2.6.0+cu118 for a driver-compatibility
reason unrelated to this checkpoint).

**Caveat:** `dexter_repo_fixed`'s embedded `config.yaml` points `data.path` at
`/datasets/dexgys_final_repair` (vs. the original checkpoint's `/datasets/
dexgys_final`) — the "_repair" suffix suggests the retrain may have used a corrected
dataset version we don't have locally. Evaluated against the same `/root/data/
dexgys_final` used for the original checkpoint (overridden via `--data-dir`, same
gotcha as Part A above) since that's what's available on this machine. If the repair
touched GT grasps/annotations rather than just training-side fixes, these numbers may
not be scoring against the exact GT the checkpoint was tuned for — worth confirming
with the colleague.

Same method as Part A: `scripts/test.py --save-pred` (split across 2 GPUs using the
existing `test_half_00`/`test_half_01` files, merged predictions after), then
`benchmark/dexgys/chamfer.py` on the merged 9099-sample predictions.

### Result (full DexGYS test set, 9067/9099 samples matched)

| metric | `dexter_repo` (original) | `dexter_repo_fixed` (new) | Δ |
|---|---|---|---|
| hand_chamfer_loss | 1.5642 | **1.4734** | ↓5.8% (better) |
| cmap_loss | 0.0366 | **0.0360** | ↓1.6% (better) |
| obj_penetration_loss | 0.000141 | 0.000166 | ↑18% (worse, still tiny) |
| self_penetration_loss | 0.001602 | 0.001675 | ↑4.6% (worse, still tiny) |

Grasp quality (chamfer/cmap, the metrics that matter most for comparing against the
paper) improved with the retrain; penetration losses ticked up slightly but stay in
the same tiny-magnitude range as the original — not a regression of concern. Isaac
Gym success rate (Part B) not yet re-run against this checkpoint.
