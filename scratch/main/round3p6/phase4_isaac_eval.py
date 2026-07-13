"""Round 3.6 Phase 4a -- Isaac eval of hinge_bi cells (round3 pipeline reused,
thresholds frozen). Idempotent. Run in .venv-isaacgym.
  CUDA_VISIBLE_DEVICES=<gpu> .venv-isaacgym/bin/python scratch/main/round3p6/phase4_isaac_eval.py
"""
import json, sys
from pathlib import Path
REPO = Path("/workspace/dexter"); R36 = REPO / "scratch/main/round3p6"
sys.path.insert(0, str(REPO / "benchmark/dexgys")); sys.path.insert(0, str(REPO / "src"))
from validator import IsaacValidator  # noqa: E402,F401,I001
import success_rate  # noqa: E402
success_rate._heavy_import()
torch = success_rate.torch; ObjectModel = success_rate.ObjectModel; ShadowHandModel = success_rate.ShadowHandModel
DEFAULT_HAND_ASSET_ROOT = success_rate.DEFAULT_HAND_ASSET_ROOT
compute_penetration_energy = success_rate.compute_penetration_energy
run_simulation = success_rate.run_simulation; suppress_low_level_output = success_rate.suppress_low_level_output
DATA_PATH = "/root/data/dexgys_final"; GPU = 0; OUT_PATH = R36 / "isaac_results.json"
CFG = dict(penetration_threshold=0.001, hand_asset_root=DEFAULT_HAND_ASSET_ROOT, hand_asset_file="hand/shadow_hand.xml")
PAIR_SCENES = {"mug":"S10001","wineglass":"C14001","flashlight":"C23001","trigger_sprayer":"s01103","lotion_pump":"s02101"}
def eval_batch(object_code, actions_28, device):
    import pytorch3d.transforms as p3dt
    data_dict = [{"predictions": a.tolist()} for a in actions_28]
    hand_model = ShadowHandModel(base_dir=str(REPO/"assets/shadowhand"), device=str(device))
    rotations, translations, hand_poses = [], [], []
    for d in data_dict:
        pred = d["predictions"]; aa = torch.tensor(pred[3:6]).unsqueeze(0)
        rotations.append(p3dt.matrix_to_quaternion(p3dt.axis_angle_to_matrix(aa)).squeeze().numpy().tolist())
        translations.append(pred[0:3]); hand_poses.append(pred[6:])
    obj_urdf_root = f"{DATA_PATH}/data/{object_code}/urdf"
    om = ObjectModel(data_root_path=DATA_PATH, num_samples=2000, device=device); om.batch_size_each=1; om.initialize([object_code])
    e_pen = compute_penetration_energy(data_dict, hand_model, om.surface_points_tensor, device)
    with suppress_low_level_output(): sim = IsaacValidator(gpu=GPU)
    simulated = run_simulation(sim, rotations, translations, hand_poses, {"root":CFG["hand_asset_root"],"file":CFG["hand_asset_file"]}, obj_urdf_root)
    sim.destroy()
    estimated = e_pen < CFG["penetration_threshold"]; valid = simulated & estimated
    return dict(simulated=simulated.tolist(), estimated=estimated.tolist(), valid=valid.tolist())
def main():
    import numpy as np
    device = torch.device(f"cuda:{GPU}" if torch.cuda.is_available() else "cpu"); torch.cuda.set_device(GPU)
    results = json.loads(OUT_PATH.read_text()) if OUT_PATH.exists() else {}
    pending = []
    for pair in PAIR_SCENES:
        pd = R36/pair
        if not pd.exists(): continue
        for md in sorted(pd.iterdir()):
            if not md.is_dir() or not md.name.startswith("smc_pred_hingebi"): continue
            for sd in sorted(md.iterdir(), key=lambda p:int(p.name) if p.name.isdigit() else -1):
                if not sd.is_dir() or not sd.name.isdigit() or not (sd/"DONE").exists(): continue
                if results.get(pair,{}).get(md.name,{}).get(sd.name): continue
                if (sd/"samples.json").exists(): pending.append((pair, md.name, sd.name, sd/"samples.json"))
    print(f"[p6_isaac] {len(pending)} pending", flush=True)
    for pair, method, seed, sp in pending:
        try:
            samples = json.loads(sp.read_text())
            actions = np.array([s["action"] for s in samples], dtype=np.float32)[:,:28]
            r = eval_batch(PAIR_SCENES[pair], actions, device)
            results.setdefault(pair,{}).setdefault(method,{})[seed] = r
            OUT_PATH.write_text(json.dumps(results, indent=2))
            print(f"[p6_isaac] {pair}/{method}/{seed} valid={sum(r['valid'])}/{len(actions)}", flush=True)
        except Exception as e:
            print(f"[p6_isaac] {pair}/{method}/{seed} FAILED: {e}", flush=True); import traceback; traceback.print_exc()
    print("[p6_isaac] done", flush=True)
if __name__ == "__main__": main()
