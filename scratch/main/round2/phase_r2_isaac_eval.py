"""
Round 2 Stage 3 — Isaac consumer. Polls scratch/main/round2/{pair}/{method}/
{seed}/DONE markers (written by phase_r2_generate.py), batch-evaluates any
cell not yet in round2_isaac_results.json (same judgment/thresholds as
round1's phase4_isaac_eval.py -- reuses its eval_batch() unchanged), appends
incrementally. Symlinked round1-reused cells (gen_A/gen_C seeds 0-3) are
skipped -- their SimSuccess is already in round1's phase4_isaac_results.json.

Run in the isaacgym venv, separate process from Stage 2 (different GPU):
  CUDA_VISIBLE_DEVICES=1 .venv-isaacgym/bin/python scratch/main/round2/phase_r2_isaac_eval.py
"""

import json
import sys
import time
from pathlib import Path

REPO = Path("/workspace/dexter")
ROUND1 = REPO / "scratch/main"
ROUND2 = REPO / "scratch/main/round2"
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
GPU = 0  # logical index under this process's CUDA_VISIBLE_DEVICES
OUT_PATH = ROUND2 / "round2_isaac_results.json"
CFG = dict(penetration_threshold=0.001, hand_asset_root=DEFAULT_HAND_ASSET_ROOT,
           hand_asset_file="hand/shadow_hand.xml")
POLL_INTERVAL_S = 30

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
    """Yields (pair, method, seed, samples_path) for every DONE cell not yet
    in results and not a round1-reused symlink (marker content != a float
    timestamp string means "reused_round1")."""
    for pair in PAIR_SCENES:
        pair_dir = ROUND2 / pair
        if not pair_dir.exists():
            continue
        for method_dir in sorted(pair_dir.iterdir()):
            if not method_dir.is_dir():
                continue
            method = method_dir.name
            for seed_dir in sorted(method_dir.iterdir(), key=lambda p: int(p.name) if p.name.isdigit() else -1):
                if not seed_dir.is_dir() or not seed_dir.name.isdigit():
                    continue
                seed = seed_dir.name
                marker = seed_dir / "DONE"
                if not marker.exists():
                    continue
                if marker.read_text().strip() == "reused_round1":
                    continue  # already scored in round1's phase4_isaac_results.json
                if results.get(pair, {}).get(method, {}).get(seed):
                    continue  # already evaluated this pass
                sp = seed_dir / "samples.json"
                if sp.exists():
                    yield pair, method, seed, sp


def main():
    import numpy as np
    device = torch.device(f"cuda:{GPU}" if torch.cuda.is_available() else "cpu")
    torch.cuda.set_device(GPU)
    results = load_results()

    print(f"[r2_isaac] polling every {POLL_INTERVAL_S}s ...", flush=True)
    idle_polls = 0
    while True:
        pending = list(find_pending_cells(results))
        if not pending:
            idle_polls += 1
            if idle_polls % 10 == 0:
                print(f"[r2_isaac] {time.strftime('%H:%M:%S')} no new cells, still polling "
                      f"(idle_polls={idle_polls})", flush=True)
            time.sleep(POLL_INTERVAL_S)
            continue
        idle_polls = 0
        for pair, method, seed, sp in pending:
            try:
                samples = json.loads(sp.read_text())
                actions = np.array([s["action"] for s in samples], dtype=np.float32)[:, :28]
                r = eval_batch(PAIR_SCENES[pair], actions, device)
                results.setdefault(pair, {}).setdefault(method, {})[seed] = r
                save_results(results)
                print(f"[r2_isaac] {pair}/{method}/{seed} valid={sum(r['valid'])}/{len(actions)}", flush=True)
            except Exception as e:
                print(f"[r2_isaac] {pair}/{method}/{seed} FAILED: {e}", flush=True)
                import traceback
                traceback.print_exc()


if __name__ == "__main__":
    main()
