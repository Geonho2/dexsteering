"""Round 3.6 Phase 4c -- Q1/pen for hinge_bi cells (round3 analytic_scores
machinery). Run in .venv-isaacgym.
  CUDA_VISIBLE_DEVICES=<gpu> .venv-isaacgym/bin/python scratch/main/round3p6/phase4_scores.py
"""
import json, sys, time
from pathlib import Path
import numpy as np
REPO = Path("/workspace/dexter"); R36 = REPO/"scratch/main/round3p6"
sys.path.insert(0, str(REPO/"scratch/main/round3/lib"))
from analytic_scores import OBJECT_CODES, compute_pen_batch, compute_q1_batch  # noqa: E402
OUT = R36/"analytic_scores.json"; DEVICE = "cuda:0"
def main():
    all_out = json.loads(OUT.read_text()) if OUT.exists() else {}
    t0 = time.time()
    for pair in OBJECT_CODES:
        d = R36/pair
        if not d.exists(): continue
        po = all_out.setdefault(pair, {}); n=0
        for md in sorted(d.iterdir()):
            if not md.is_dir() or not md.name.startswith("smc_pred_hingebi"): continue
            mo = po.setdefault(md.name, {})
            for sd in sorted(md.iterdir(), key=lambda p:int(p.name) if p.name.isdigit() else -1):
                if not sd.is_dir() or not sd.name.isdigit() or not (sd/"samples.json").exists(): continue
                if sd.name in mo: continue
                samples = json.loads((sd/"samples.json").read_text())
                actions = np.array([s["action"] for s in samples], dtype=np.float32)[:,:28]
                q1 = compute_q1_batch(actions, pair, device=DEVICE); pen = compute_pen_batch(actions, pair, device=DEVICE)
                mo[sd.name] = [{"sample_idx":i,"Q1":float(q1[i]),"pen":float(pen[i])} for i in range(len(actions))]
                n += len(actions)
        print(f"[{time.time()-t0:6.1f}s] {pair}: {n} samples", flush=True)
    OUT.write_text(json.dumps(all_out)); print(f"saved -> {OUT}", flush=True)
if __name__ == "__main__": main()
