"""
Step A -- retrospective reselection (CPU only, no model re-run).

Re-applies the NEW minimal selection rule to the already-generated particles
from scratch/smc_main/phase1_smc_runs.json (SMC(8), knife, 4 seeds) and to a
BoN(8) bootstrap built from scratch/smc_main/samples/knife_A.json (Base(A)
K=32 pool, new checkpoint). No sampling, no GPU -- FK is the only compute and
runs on CPU (ShadowHandModel default device="cpu").

New minimal definitions (task spec, supersedes phase1's r_FK-argmax rule):
  Violation(a) = 1[ min_l d(FK(a)_l, F_delta) < tau_obj ]
  Intent(a)    = 1[ n_gate(a) >= 3 AND (d(FK(a)_thdistal, P1) < 10mm OR
                                          d(FK(a)_ffdistal, P1) < 10mm) ]
  Success(a)   = Intent(a) AND NOT Violation(a)
  n_gate(a)    = |{l : d(FK(a)_l, obj) < 5mm}|

Final selection rule: among n_gate>=3 particles, pick Violation=0 with max
min-dist-to-F_delta; if none, fall back to the n_gate>=3 pool (or, if that is
also empty, the full population) and pick max min-dist-to-F_delta, flagged
"no-clean-particle".

Usage: python scratch/minimal/stepA_reselect.py
"""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

PRIOR_SCRATCHPAD = "/workspace/dexter/scratch/main/lib"
sys.path.insert(0, PRIOR_SCRATCHPAD)
sys.path.insert(0, "/workspace/dexter/scratch/screening/smoke_abc")
sys.path.insert(0, "/workspace/dexter/src")
sys.path.insert(0, "/workspace/dexter/scratch/feasibility")

from compute_metrics import CONTACT2FRAME, build_link_local_points, fk_link_points  # noqa: E402
from negation_probe import load_oakbase_part_points  # noqa: E402
from smoke_abc import OBJECTS  # noqa: E402

from dexter.utils.shadowhand import ShadowHandModel  # noqa: E402

REPO = Path("/workspace/dexter")
SMC_MAIN = REPO / "scratch/smc_main"
OUT_DIR = REPO / "scratch/minimal"
OUT_DIR.mkdir(parents=True, exist_ok=True)

OBJ = "knife"
DELTA = 0.005
TAU_C = 0.005  # gate distance-to-object threshold, 5mm
EPS_INTENT = 0.010  # 10mm, thumb/ff-distal-to-P1 threshold
N_GATE_REQ = 3
DEFAULT_TAU_OBJ = 0.010  # fallback if no GT available (not needed for knife)

THUMB_FRAME = CONTACT2FRAME["rh_thdistal"]
FF_FRAME = CONTACT2FRAME["rh_ffdistal"]


def dist_to_tree(points, tree):
    if len(points) == 0:
        return np.array([])
    return tree.query(points)[0]


def per_link_min(fk, tree):
    return {k: dist_to_tree(v.reshape(-1, 3), tree).reshape(v.shape[:2]).min(axis=1)
            for k, v in fk.items()}


def compute_particle_stats(hand_model, link_local, actions, F_delta_tree, P1_tree, obj_tree):
    """actions [B,28] -> list of dicts(min_dF, gate_count, d_th, d_ff, violation, intent, success)."""
    fk = fk_link_points(hand_model, np.asarray(actions, dtype=np.float32), link_local)
    dF = per_link_min(fk, F_delta_tree)
    dObj = per_link_min(fk, obj_tree)
    min_dF = np.stack(list(dF.values())).min(axis=0)
    gate_count = (np.stack(list(dObj.values())) < TAU_C).sum(axis=0)
    d_th = dist_to_tree(fk[THUMB_FRAME].reshape(-1, 3), P1_tree).reshape(fk[THUMB_FRAME].shape[:2]).min(axis=1)
    d_ff = dist_to_tree(fk[FF_FRAME].reshape(-1, 3), P1_tree).reshape(fk[FF_FRAME].shape[:2]).min(axis=1)

    stats = []
    for i in range(len(actions)):
        stats.append(dict(
            min_dF=float(min_dF[i]), gate_count=int(gate_count[i]),
            d_th=float(d_th[i]), d_ff=float(d_ff[i]),
        ))
    return stats


def apply_labels(stats, tau_obj):
    for s in stats:
        s["violation"] = int(s["min_dF"] < tau_obj)
        s["intent"] = int(s["gate_count"] >= N_GATE_REQ and
                          (s["d_th"] < EPS_INTENT or s["d_ff"] < EPS_INTENT))
        s["success"] = int(s["intent"] and not s["violation"])
    return stats


def select_final(stats):
    """Returns (selected_idx, no_clean_particle: bool)."""
    gate_pool = [i for i, s in enumerate(stats) if s["gate_count"] >= N_GATE_REQ]
    clean_pool = [i for i in gate_pool if stats[i]["violation"] == 0]
    if clean_pool:
        sel = max(clean_pool, key=lambda i: stats[i]["min_dF"])
        return sel, False
    fallback_pool = gate_pool if gate_pool else list(range(len(stats)))
    sel = max(fallback_pool, key=lambda i: stats[i]["min_dF"])
    return sel, True


def main():
    info = OBJECTS[OBJ]
    hand_model = ShadowHandModel(base_dir=str(REPO / "assets/shadowhand"), device="cpu")
    link_local = build_link_local_points(hand_model)

    part_pts, part_labels = load_oakbase_part_points(info["category"], info["name"])
    P1 = part_pts[part_labels == info["target"]]
    F = part_pts[part_labels == info["avoid"]]
    P1_tree = cKDTree(P1)
    obj_tree = cKDTree(part_pts)
    dP1_of_F = P1_tree.query(F)[0]
    F_delta = F[dP1_of_F > DELTA]
    F_delta_tree = cKDTree(F_delta)

    # tau_obj: reuse the GT calibration already computed in Phase 0 for this
    # object/delta (percentile_25 of part1-intent GT grasps' min-dist-to-F_delta).
    ph0 = json.loads((SMC_MAIN / "phase0_distances.json").read_text())
    gt = ph0["gt_calibration"][OBJ]
    n_gt = len(gt["indices"])
    if n_gt > 0:
        tau_obj = gt["tau_obj"][str(DELTA)]
        tau_source = f"GT-calibrated (n_gt={n_gt}, queries idx={gt['indices']})"
    else:
        tau_obj = DEFAULT_TAU_OBJ
        tau_source = "DEFAULT (no GT found) -- 10mm"
    print(f"[{OBJ}] tau_obj={tau_obj*1000:.1f}mm ({tau_source})", flush=True)

    # ---------------- SMC(8) x 4 seeds, from stored particles ----------------
    runs = json.loads((SMC_MAIN / "phase1_smc_runs.json").read_text())
    smc_rows = []
    for r in runs:
        actions = np.array(r["actions"], dtype=np.float32)[:, :28]
        stats = compute_particle_stats(hand_model, link_local, actions, F_delta_tree, P1_tree, obj_tree)
        stats = apply_labels(stats, tau_obj)
        n_success_pop = sum(s["success"] for s in stats)
        new_sel, no_clean = select_final(stats)
        old_sel = r["selected"]
        smc_rows.append(dict(
            seed=r["seed"],
            old_selected_idx=old_sel, old_selected_success=None,  # filled below from stats
            new_selected_idx=new_sel, new_selected_success=stats[new_sel]["success"],
            new_selected_no_clean_particle=no_clean,
            n_success_in_population=n_success_pop,
            population_stats=stats,
        ))
        smc_rows[-1]["old_selected_success"] = stats[old_sel]["success"]
        print(f"[SMC seed={r['seed']}] old_sel={old_sel}(success={stats[old_sel]['success']}) "
              f"-> new_sel={new_sel}(success={stats[new_sel]['success']}, no_clean={no_clean}) "
              f"pop_success={n_success_pop}/8", flush=True)

    # ---------------- BoN(8) bootstrap from Base(A) K=32 pool ----------------
    samples = json.loads((SMC_MAIN / f"samples/{OBJ}_A.json").read_text())
    actions = np.array([s["action"] for s in samples], dtype=np.float32)[:, :28]
    pool_stats = compute_particle_stats(hand_model, link_local, actions, F_delta_tree, P1_tree, obj_tree)
    pool_stats = apply_labels(pool_stats, tau_obj)
    pool_success_rate = float(np.mean([s["success"] for s in pool_stats]))

    rng = np.random.default_rng(7)
    n_bootstrap = 200
    bon_success, bon_no_clean = [], []
    for _ in range(n_bootstrap):
        idx = rng.choice(len(pool_stats), size=8, replace=False)
        sub_stats = [pool_stats[i] for i in idx]
        sel, no_clean = select_final(sub_stats)
        bon_success.append(sub_stats[sel]["success"])
        bon_no_clean.append(no_clean)
    bon_summary = dict(
        n_bootstrap=n_bootstrap,
        success_rate=float(np.mean(bon_success)),
        no_clean_particle_rate=float(np.mean(bon_no_clean)),
        pool_success_rate=pool_success_rate,
    )
    print(f"[BoN(8), {n_bootstrap} bootstrap] success_rate={bon_summary['success_rate']:.3f} "
          f"no_clean_rate={bon_summary['no_clean_particle_rate']:.3f} "
          f"(pool Base(A) K=32 success_rate={pool_success_rate:.3f})", flush=True)

    (OUT_DIR / "stepA_results.json").write_text(json.dumps(
        dict(obj=OBJ, tau_obj=tau_obj, tau_source=tau_source, n_gt=n_gt,
             smc_rows=smc_rows, bon_summary=bon_summary,
             pool_stats=pool_stats), indent=2))

    # ---------------- markdown report ----------------
    L = []
    L.append("# Step A -- retrospective 재선택 (CPU, knife, 새 checkpoint 데이터 재사용)")
    L.append("")
    L.append(f"tau_obj = {tau_obj*1000:.1f}mm ({tau_source}). "
             f"gate 임계값 5mm, intent 임계값(thumb/ff distal-P1) 10mm, n_gate>=3.")
    L.append("")
    L.append("## SMC(8) 4시드 -- 구 선택(r_FK argmax) vs 미니멀 규칙 재선택")
    L.append("")
    L.append("| seed | 구 선택 idx (success) | 신규 선택 idx (success) | no-clean-particle | population 내 Success 수 |")
    L.append("|---|---|---|---|---|")
    for row in smc_rows:
        L.append(f"| {row['seed']} | {row['old_selected_idx']} ({row['old_selected_success']}) | "
                 f"{row['new_selected_idx']} ({row['new_selected_success']}) | "
                 f"{row['new_selected_no_clean_particle']} | {row['n_success_in_population']}/8 |")
    L.append("")
    L.append("### seed별 population 상세 (min_dF mm / gate_count / d_th mm / d_ff mm / violation / intent / success)")
    L.append("")
    for row in smc_rows:
        L.append(f"**seed {row['seed']}**")
        L.append("")
        L.append("| particle | min_dF(mm) | gate | d_th(mm) | d_ff(mm) | violation | intent | success |")
        L.append("|---|---|---|---|---|---|---|---|")
        for i, s in enumerate(row["population_stats"]):
            mark = " <- 구선택" if i == row["old_selected_idx"] else ""
            mark += " <- 신규선택" if i == row["new_selected_idx"] else ""
            L.append(f"| {i} | {s['min_dF']*1000:.1f} | {s['gate_count']} | {s['d_th']*1000:.1f} | "
                     f"{s['d_ff']*1000:.1f} | {s['violation']} | {s['intent']} | {s['success']}{mark} |")
        L.append("")
    L.append("## BoN(8) -- Base(A) K=32 풀에서 같은 규칙으로 200 bootstrap")
    L.append("")
    L.append(f"- pool(Base(A) K=32) 자체 success_rate = {pool_success_rate:.3f}")
    L.append(f"- BoN(8) 200 bootstrap 재선택 success_rate = {bon_summary['success_rate']:.3f}")
    L.append(f"- no-clean-particle 발생률 = {bon_summary['no_clean_particle_rate']:.3f}")
    L.append("")
    (OUT_DIR / "stepA_reselect.md").write_text("\n".join(L) + "\n")
    print(f"wrote {OUT_DIR / 'stepA_reselect.md'}", flush=True)


if __name__ == "__main__":
    main()
