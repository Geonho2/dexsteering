"""Round 4 Phase 4 A -- contact-action inconsistency (new post-hoc metric).

Per particle: consistency = max_i d(p_i, FK_{l_i}) -- the largest gap between a
DECLARED contact position p_i (from the ECoT contact_reasoning) and the actual
final-FK point set of its own link l_i. Large gap = the model "said" it would
contact somewhere its hand does not actually reach -> direct evidence that the
contact tuples are a (soft) REASONING trace, not a hard constraint on the
28-DoF action (DextER architecture limitation).

Computes the distribution over the gen_A pool (5 pairs x seeds 0-15) + the
correlation between per-particle consistency and final GT violation.

Run in main .venv (FK on cuda:0).
  CUDA_VISIBLE_DEVICES=<gpu> python scratch/main/round4/phase4_consistency.py
"""
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path("/workspace/dexter")
ROUND2 = REPO / "scratch/main/round2"
ROUND3 = REPO / "scratch/main/round3"
R4 = REPO / "scratch/main/round4"
sys.path.insert(0, str(REPO / "scratch/feasibility"))
sys.path.insert(0, str(REPO / "scratch/main/lib"))
sys.path.insert(0, str(REPO / "src"))

from compute_metrics import CONTACT2FRAME, build_link_local_points, fk_link_points  # noqa: E402

from dexter.utils.shadowhand import ShadowHandModel  # noqa: E402

GT_R3 = json.loads((ROUND3 / "gt_metrics.json").read_text())
PAIRS = ["mug", "wineglass", "flashlight", "trigger_sprayer", "lotion_pump"]
DEVICE = "cuda:0"


def main():
    hand = ShadowHandModel(base_dir=str(REPO / "assets/shadowhand"), device=DEVICE)
    link_local = build_link_local_points(hand)

    all_cons, all_viol = [], []
    per_pair = {}
    for pair in PAIRS:
        cons_p, viol_p = [], []
        for seed in range(16):
            sp = ROUND2 / pair / "gen_A" / str(seed) / "samples.json"
            gl = GT_R3.get(pair, {}).get("gen_A", {}).get(str(seed))
            if not sp.exists() or gl is None:
                continue
            samples = json.loads(sp.read_text())
            actions = np.array([s["action"] for s in samples], dtype=np.float32)[:, :28]
            fk = fk_link_points(hand, actions, link_local)  # {frame: [B, P, 3]}
            gtmap = {g["sample_idx"]: g for g in gl}
            for i, s in enumerate(samples):
                g = gtmap.get(i)
                if g is None:
                    continue
                cons = 0.0
                for link, pts in s["contacts"].items():
                    frame = CONTACT2FRAME.get(link)
                    if frame is None or frame not in fk:
                        continue
                    fkpts = fk[frame][i]  # [P,3]
                    for p in pts:
                        d = np.linalg.norm(fkpts - np.asarray(p)[None, :], axis=1).min()
                        cons = max(cons, float(d))
                cons_p.append(cons); viol_p.append(int(bool(g["violation"])))
        per_pair[pair] = dict(
            consistency_mean=float(np.mean(cons_p)) if cons_p else float("nan"),
            consistency_median=float(np.median(cons_p)) if cons_p else float("nan"),
            frac_gt_1cm=float(np.mean(np.array(cons_p) > 0.01)) if cons_p else float("nan"),
            n=len(cons_p),
        )
        all_cons += cons_p; all_viol += viol_p

    all_cons = np.array(all_cons); all_viol = np.array(all_viol)
    # correlation consistency vs final violation
    corr = float(np.corrcoef(all_cons, all_viol)[0, 1]) if len(all_cons) > 1 else float("nan")
    # mean consistency split by violation
    cons_viol = float(all_cons[all_viol == 1].mean()) if (all_viol == 1).any() else float("nan")
    cons_clean = float(all_cons[all_viol == 0].mean()) if (all_viol == 0).any() else float("nan")
    hist, edges = np.histogram(all_cons, bins=np.linspace(0, max(0.06, all_cons.max()), 25))

    out = dict(
        per_pair=per_pair,
        overall=dict(
            n=int(len(all_cons)), consistency_mean=float(all_cons.mean()),
            consistency_median=float(np.median(all_cons)),
            frac_gt_1cm=float((all_cons > 0.01).mean()),
            frac_gt_2cm=float((all_cons > 0.02).mean()),
            corr_consistency_violation=corr,
            mean_consistency_violated=cons_viol, mean_consistency_clean=cons_clean,
        ),
        histogram=dict(counts=hist.tolist(), edges=edges.tolist()),
    )
    (R4 / "analysis_consistency.json").write_text(json.dumps(out, indent=2))
    o = out["overall"]
    print(f"consistency over gen_A pool (n={o['n']}):")
    print(f"  mean={o['consistency_mean']*1000:.2f}mm median={o['consistency_median']*1000:.2f}mm "
          f"frac>1cm={o['frac_gt_1cm']:.2f} frac>2cm={o['frac_gt_2cm']:.2f}")
    print(f"  corr(consistency, violation)={o['corr_consistency_violation']:.3f}")
    print(f"  mean consistency: violated={o['mean_consistency_violated']*1000:.2f}mm "
          f"clean={o['mean_consistency_clean']*1000:.2f}mm")
    print(f"saved -> {R4/'analysis_consistency.json'}")


if __name__ == "__main__":
    main()
