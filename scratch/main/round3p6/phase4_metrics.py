"""Round 3.6 Phase 4b -- GT metrics (compute_metrics + pred-mask min_dF) for
hinge_bi cells. Mirrors round3 stage_c0. Idempotent. Run in MAIN .venv.
  CUDA_VISIBLE_DEVICES=<gpu> python scratch/main/round3p6/phase4_metrics.py
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
REPO = Path("/workspace/dexter"); ROUND1 = REPO/"scratch/main"; ROUND2 = REPO/"scratch/main/round2"
ROUND3 = REPO/"scratch/main/round3"; R36 = REPO/"scratch/main/round3p6"
sys.path.insert(0, str(ROUND2/"diag")); sys.path.insert(0, str(ROUND2/"lib"))
from metrics_lib import PAIRS, compute_metrics, fk_all, load_pair_geometry, per_link_min  # noqa: E402
GT_SANITY = json.loads((ROUND1/"phase1_2_gt_sanity.json").read_text())
THRESH = json.loads((ROUND3/"pred_masks_and_thresholds.json").read_text())
ISAAC = json.loads((R36/"isaac_results.json").read_text()) if (R36/"isaac_results.json").exists() else {}
OUT = R36/"gt_metrics.json"; DELTA = 0.005
def discover(pair):
    d = R36/pair; out = {}
    if not d.exists(): return out
    for md in sorted(d.iterdir()):
        if not md.is_dir() or not md.name.startswith("smc_pred_hingebi"): continue
        seeds = sorted(int(p.name) for p in md.iterdir() if p.is_dir() and (p/"samples.json").exists() and (p/"DONE").exists())
        if seeds: out[md.name] = seeds
    return out
def main():
    all_out = json.loads(OUT.read_text()) if OUT.exists() else {}
    for pair in PAIRS:
        tau_obj = GT_SANITY[pair]["tau_obj_mm"]/1000.0
        geom = load_pair_geometry(pair)
        P1p = np.asarray(THRESH[pair]["P1_pred_pts"], dtype=np.float64); Fp = np.asarray(THRESH[pair]["F_pred_pts"], dtype=np.float64)
        Fd = Fp[cKDTree(P1p).query(Fp)[0] > DELTA] if len(Fp) and len(P1p) else Fp
        Fd_tree = cKDTree(Fd) if len(Fd) else None
        pair_out = all_out.setdefault(pair, {})
        for method, seeds in discover(pair).items():
            mo = pair_out.setdefault(method, {})
            for seed in seeds:
                if str(seed) in mo: continue
                samples = json.loads((R36/pair/method/str(seed)/"samples.json").read_text())
                actions = np.array([s["action"] for s in samples], dtype=np.float32)[:,:28]
                m = compute_metrics(actions, geom, tau_obj)
                if Fd_tree is None:
                    for mm in m: mm["min_dF_pred"], mm["violation_pred"] = float("inf"), False
                else:
                    fk = fk_all(actions); mdp = np.stack(list(per_link_min(fk, Fd_tree).values())).min(axis=0)
                    for i, mm in enumerate(m):
                        mm["min_dF_pred"]=float(mdp[i]); mm["violation_pred"]=bool(mdp[i]<tau_obj)
                sim = ISAAC.get(pair,{}).get(method,{}).get(str(seed),{}).get("valid")
                for i, mm in enumerate(m):
                    mm["sample_idx"]=i; mm["sim"]=bool(sim[i]) if sim is not None else None
                mo[str(seed)] = m
            print(f"{pair}/{method}: {len(seeds)} seeds", flush=True)
    OUT.write_text(json.dumps(all_out)); print(f"saved -> {OUT}", flush=True)
if __name__ == "__main__": main()
