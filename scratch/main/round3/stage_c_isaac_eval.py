"""Round 3 Stage C -- Isaac Gym batch evaluation of the potential-reparam
pilot cells (stage_c_generate.py output). Reuses benchmark/dexgys/
success_rate.py's run_simulation()/compute_penetration_energy() unchanged --
same judgment/thresholds as round1/round2 (no changes, per the frozen-eval
convention). One-shot batch (not a polling daemon like round2's Isaac
consumer) since Stage C generation runs to completion before this is
launched -- run sequentially, not concurrently, since only GPU 0 is
available this round.

Run in .venv-isaacgym (python 3.8):
  CUDA_VISIBLE_DEVICES=0 .venv-isaacgym/bin/python scratch/main/round3/stage_c_isaac_eval.py
"""

import json
import sys
from pathlib import Path

REPO = Path("/workspace/dexter")
ROUND3 = REPO / "scratch/main/round3"
sys.path.insert(0, str(REPO / "benchmark/dexgys"))
sys.path.insert(0, str(REPO / "src"))

from validator import IsaacValidator  # noqa: E402,F401,I001

import success_rate  # noqa: E402

success_rate._heavy_import()
torch = success_rate.torch
ObjectModel = success_rate.ObjectModel
ShadowHandModel = success_rate.ShadowHandModel
DEFAULT_HAND_ASSET_ROOT = success_rate.DEFAULT_HAND_ASSET_ROOT
compute_penetration_energy = success_rate.compute_penetration_energy
run_simulation = success_rate.run_simulation
suppress_low_level_output = success_rate.suppress_low_level_output

DATA_PATH = "/root/data/dexgys_final"
GPU = 0
OUT_PATH = ROUND3 / "round3_isaac_results.json"
CFG = dict(penetration_threshold=0.001, hand_asset_root=DEFAULT_HAND_ASSET_ROOT,
           hand_asset_file="hand/shadow_hand.xml")

PAIR_SCENES = {
    "mug": "S10001", "wineglass": "C14001", "flashlight": "C23001",
    "trigger_sprayer": "s01103", "lotion_pump": "s02101",
}


def load_results():
    if OUT_PATH.exists():
        return json.loads(OUT_PATH.read_text())
    return {}


def save_results(results):
    OUT_PATH.write_text(json.dumps(results, indent=2))


def eval_batch(object_code, actions_28, device):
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


def find_pending_cells(results):
    for pair in PAIR_SCENES:
        pair_dir = ROUND3 / pair
        if not pair_dir.exists():
            continue
        for method_dir in sorted(pair_dir.iterdir()):
            if not method_dir.is_dir() or not method_dir.name.startswith("smc_pred_P"):
                continue
            method = method_dir.name
            for seed_dir in sorted(method_dir.iterdir(), key=lambda p: int(p.name) if p.name.isdigit() else -1):
                if not seed_dir.is_dir() or not seed_dir.name.isdigit():
                    continue
                seed = seed_dir.name
                marker = seed_dir / "DONE"
                if not marker.exists():
                    continue
                if results.get(pair, {}).get(method, {}).get(seed):
                    continue
                sp = seed_dir / "samples.json"
                if sp.exists():
                    yield pair, method, seed, sp


def main():
    import numpy as np
    device = torch.device(f"cuda:{GPU}" if torch.cuda.is_available() else "cpu")
    torch.cuda.set_device(GPU)
    results = load_results()

    pending = list(find_pending_cells(results))
    print(f"[c_isaac] {len(pending)} pending cells", flush=True)
    for pair, method, seed, sp in pending:
        try:
            samples = json.loads(sp.read_text())
            actions = np.array([s["action"] for s in samples], dtype=np.float32)[:, :28]
            r = eval_batch(PAIR_SCENES[pair], actions, device)
            results.setdefault(pair, {}).setdefault(method, {})[seed] = r
            save_results(results)
            print(f"[c_isaac] {pair}/{method}/{seed} valid={sum(r['valid'])}/{len(actions)}", flush=True)
        except Exception as e:
            print(f"[c_isaac] {pair}/{method}/{seed} FAILED: {e}", flush=True)
            import traceback
            traceback.print_exc()
    print("[c_isaac] all pending cells processed", flush=True)


if __name__ == "__main__":
    main()
