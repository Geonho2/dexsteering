"""
Track M / Phase 4 (4-1) — Isaac Gym batch evaluation of every stored sample,
using the DexGYS success_rate.py per-grasp building blocks directly (NOT
modifying that file): run_simulation() + compute_penetration_energy(), same
call sequence as its simulate_one(), but returning per-sample arrays instead
of an aggregate, since CSR = SimSuccess AND NOT Violation needs per-sample
SimSuccess. Thresholds/penetration_threshold/hand asset are the exact
success_rate.py defaults (no changes, per the "임계값 변경 금지" instruction).

One Isaac sim create/destroy per (pair, method, seed) batch of <=16 grasps
(matches success_rate.py's "one sim per object" pattern -- here each batch
plays the role of one "object").

GT row: uses the same part1-intent GT subset already used for tau_obj
calibration (scratch/main/phase1_2_gt_sanity.json's gt_idx per pair), not
the full scene grasp set, for consistency with the rest of the main table.

Run in the isaacgym venv (Python 3.8):
  CUDA_VISIBLE_DEVICES=3 .venv-isaacgym/bin/python scratch/main/phase4_isaac_eval.py
"""

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path("/workspace/dexter")
sys.path.insert(0, str(REPO / "benchmark/dexgys"))
sys.path.insert(0, str(REPO / "src"))

# isaacgym MUST be imported before torch (validator.py pulls it in).
from validator import IsaacValidator  # noqa: E402,F401,I001

import success_rate  # noqa: E402

# success_rate.compute_penetration_energy() references its OWN module-level
# `torch`/etc globals, which are only bound by _heavy_import() (normally
# called lazily inside simulate_one/render_one) -- call it once up front so
# those globals (torch, ObjectModel, ShadowHandModel, ...) are populated,
# then pull them into this module's namespace too.
success_rate._heavy_import()
torch = success_rate.torch  # noqa: E402
ObjectModel = success_rate.ObjectModel  # noqa: E402
ShadowHandModel = success_rate.ShadowHandModel  # noqa: E402

DEFAULT_HAND_ASSET_ROOT = success_rate.DEFAULT_HAND_ASSET_ROOT
compute_penetration_energy = success_rate.compute_penetration_energy
run_simulation = success_rate.run_simulation
suppress_low_level_output = success_rate.suppress_low_level_output

DATA_PATH = "/root/data/dexgys_final"
OUT_PATH = REPO / "scratch/main/phase4_isaac_results.json"
GT_SANITY_PATH = REPO / "scratch/main/phase1_2_gt_sanity.json"

GPU = 0  # logical index under CUDA_VISIBLE_DEVICES
SEEDS = [0, 1, 2, 3]
METHODS = ["gen_A", "gen_C", "smc_pred", "smc_oracle"]
CFG = dict(penetration_threshold=0.001, hand_asset_root=DEFAULT_HAND_ASSET_ROOT,
           hand_asset_file="hand/shadow_hand.xml")

PAIR_SCENES = {
    "mug": "S10001", "wineglass": "C14001", "flashlight": "C23001",
    "trigger_sprayer": "s01103", "lotion_pump": "s02101",
}


def eval_batch(object_code, actions_28, device):
    """actions_28: [N, 28] array. Returns dict(simulated, estimated, valid: [N] bool)."""
    data_dict = [{"predictions": a.tolist()} for a in actions_28]

    hand_model = ShadowHandModel(base_dir=str(REPO / "assets/shadowhand"), device=str(device))
    rotations, translations, hand_poses = [], [], []
    import pytorch3d.transforms as p3dt
    for d in data_dict:
        pred = d["predictions"]
        aa = torch.tensor(pred[3:6]).unsqueeze(0)
        quat = p3dt.matrix_to_quaternion(p3dt.axis_angle_to_matrix(aa)).squeeze().numpy().tolist()
        rotations.append(quat)
        translations.append(pred[0:3])
        hand_poses.append(pred[6:])

    obj_urdf_root = f"{DATA_PATH}/data/{object_code}/urdf"

    object_model_pen = ObjectModel(data_root_path=DATA_PATH, num_samples=2000, device=device)
    object_model_pen.batch_size_each = 1
    object_model_pen.initialize([object_code])
    e_pen = compute_penetration_energy(data_dict, hand_model, object_model_pen.surface_points_tensor, device)

    with suppress_low_level_output():
        sim = IsaacValidator(gpu=GPU)
    asset_args = {"root": CFG["hand_asset_root"], "file": CFG["hand_asset_file"]}
    simulated = run_simulation(sim, rotations, translations, hand_poses, asset_args, obj_urdf_root)
    sim.destroy()

    estimated = e_pen < CFG["penetration_threshold"]
    valid = simulated & estimated
    return dict(simulated=simulated.tolist(), estimated=estimated.tolist(), valid=valid.tolist())


def main():
    device = torch.device(f"cuda:{GPU}" if torch.cuda.is_available() else "cpu")
    torch.cuda.set_device(GPU)
    gt_sanity = json.loads(GT_SANITY_PATH.read_text())

    results = {}
    for pair, scene in PAIR_SCENES.items():
        results[pair] = {}
        print(f"\n=== {pair} (scene={scene}) ===", flush=True)

        # GT row: the part1-intent GT subset already used for tau_obj calibration
        gt_idx = [p["gt_idx"] for p in gt_sanity[pair]["per_sample"]]
        grasps = json.loads((Path(DATA_PATH) / "data" / scene / "grasps.json").read_text())
        gt_actions = np.array([grasps[i] for i in gt_idx], dtype=np.float32)[:, :28]
        r = eval_batch(scene, gt_actions, device)
        results[pair]["GT"] = dict(gt_idx=gt_idx, **r)
        print(f"  [GT] n={len(gt_idx)} valid={sum(r['valid'])}/{len(gt_idx)}", flush=True)

        for method in METHODS:
            results[pair][method] = {}
            for seed in SEEDS:
                sp = REPO / "scratch/main" / pair / method / str(seed) / "samples.json"
                if not sp.exists():
                    print(f"  [{method} seed{seed}] MISSING, skip", flush=True)
                    continue
                samples = json.loads(sp.read_text())
                actions = np.array([s["action"] for s in samples], dtype=np.float32)[:, :28]
                r = eval_batch(scene, actions, device)
                results[pair][method][str(seed)] = r
                print(f"  [{method} seed{seed}] n={len(actions)} valid={sum(r['valid'])}/{len(actions)}",
                      flush=True)
                OUT_PATH.write_text(json.dumps(results, indent=2))  # incremental save

    OUT_PATH.write_text(json.dumps(results, indent=2))
    print(f"\nsaved -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
