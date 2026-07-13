"""
Gate 0-4: Real-FK recomputation of the retrospective reselection.

scratch/prep/retrospective_reselect.py stubbed min_dist_f_delta=0.010 for
EVERY particle (see its line `min_dist_f_delta=0.010,  # [GPU 필요]`) and
assumed violation_best=0 always. This script redoes the same seed x 8
particle population from scratch/smc_main/phase1_smc_runs.json (OBJ=knife,
the newer 2026-07-08 rerun) with real ShadowHandModel FK + real OakBase
GT part points, and the corrected task definitions (F_delta fixed at 5mm,
tau_obj = 25th percentile with NO /2, Violation/Intent/Success as specified).
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

PRIOR_SCRATCHPAD = "/workspace/dexter/scratch/main/lib"
sys.path.insert(0, PRIOR_SCRATCHPAD)
sys.path.insert(0, "/workspace/dexter/scratch/screening/smoke_abc")
sys.path.insert(0, "/workspace/dexter/scratch/feasibility")
sys.path.insert(0, "/workspace/dexter/src")

from compute_metrics import CONTACT2FRAME, DISTAL_LINKS, build_link_local_points, fk_link_points  # noqa: E402
from negation_probe import DEVICE, load_oakbase_part_points  # noqa: E402
from smoke_abc import OBJECTS  # noqa: E402

from dexter.utils.shadowhand import ShadowHandModel  # noqa: E402

REPO = Path("/workspace/dexter")
PHASE1_PATH = REPO / "scratch/smc_main/phase1_smc_runs.json"
PHASE0_PATH = REPO / "scratch/smc_main/phase0_distances.json"
OUT_PATH = REPO / "scratch/main/gate0_4_reselection.json"

OBJ = "knife"
DELTA = 0.005      # F_delta = {q in F : d(q,P1) > 5mm}, fixed, no /2
N_GATE_THRESH = 3
INTENT_P1_THRESH = 0.010  # 10mm
TAU_C = 0.005      # n_gate contact gate: d(FK_l, obj) < 5mm


def main():
    info = OBJECTS[OBJ]
    part_pts, part_labels = load_oakbase_part_points(info["category"], info["name"])
    P1 = part_pts[part_labels == info["target"]]
    F = part_pts[part_labels == info["avoid"]]
    P1_tree = cKDTree(P1)
    F_delta = F[P1_tree.query(F)[0] > DELTA]
    Fd_tree = cKDTree(F_delta)
    obj_tree = cKDTree(part_pts)

    ph0 = json.loads(PHASE0_PATH.read_text())
    gt = ph0["gt_calibration"][OBJ]
    n_gt = len(gt["indices"])
    # corrected tau_obj: n>=5 -> 25th percentile of min_dF_gt (delta=5mm), NO /2
    d5 = np.array(gt["min_dF_gt_delta5mm"])
    if n_gt >= 5:
        tau_obj = float(np.percentile(d5, 25))
        tau_rule = "n>=5: 25th percentile, no /2"
    elif n_gt >= 2:
        tau_obj = float(d5.min())
        tau_rule = "2<=n<5: min"
    else:
        tau_obj = 0.010
        tau_rule = "n<2: fixed 10mm + flag"
    print(f"[knife] n_gt(part1-intent)={n_gt}, tau_obj={tau_obj*1000:.2f}mm ({tau_rule})", flush=True)
    # cross-check against the value already stored by phase0b/phase0_reanalysis (same formula)
    stored_tau5 = gt["tau_obj"]["0.005"]
    print(f"[knife] stored gt_calibration tau_obj(d=5mm)={stored_tau5*1000:.2f}mm "
          f"(match={np.isclose(tau_obj, stored_tau5)})", flush=True)

    hand_model = ShadowHandModel(base_dir=str(REPO / "assets/shadowhand"), device=DEVICE)
    link_local = build_link_local_points(hand_model)

    th_frame = CONTACT2FRAME["rh_thdistal"]
    ff_frame = CONTACT2FRAME["rh_ffdistal"]

    runs = json.loads(PHASE1_PATH.read_text())
    results = []
    for run in runs:
        seed = run["seed"]
        old_sel = run.get("selected", -1)
        actions = np.asarray(run["actions"], dtype=np.float32)
        parse_ok = run["parse_ok"]
        n = len(actions)

        fk = fk_link_points(hand_model, actions, link_local)
        min_dF = np.full(n, np.inf)
        min_dP1_th = np.full(n, np.inf)
        min_dP1_ff = np.full(n, np.inf)
        n_gate = np.zeros(n, dtype=int)
        for link_name, pts in fk.items():
            d_f = Fd_tree.query(pts.reshape(-1, 3))[0].reshape(pts.shape[:2]).min(axis=1)
            min_dF = np.minimum(min_dF, d_f)
            d_obj = obj_tree.query(pts.reshape(-1, 3))[0].reshape(pts.shape[:2]).min(axis=1)
            n_gate += (d_obj < TAU_C).astype(int)
            if link_name == th_frame:
                min_dP1_th = P1_tree.query(pts.reshape(-1, 3))[0].reshape(pts.shape[:2]).min(axis=1)
            if link_name == ff_frame:
                min_dP1_ff = P1_tree.query(pts.reshape(-1, 3))[0].reshape(pts.shape[:2]).min(axis=1)

        violation = (min_dF < tau_obj)
        intent = (n_gate >= N_GATE_THRESH) & ((min_dP1_th < INTENT_P1_THRESH) | (min_dP1_ff < INTENT_P1_THRESH))
        success = intent & (~violation) & np.array(parse_ok, dtype=bool)

        gate_filtered = np.where(n_gate >= N_GATE_THRESH)[0]
        if len(gate_filtered) == 0:
            new_sel = int(np.argmax(min_dF))
            no_clean = True
            pop_success_count = 0
        else:
            clean = gate_filtered[~violation[gate_filtered]]
            if len(clean) > 0:
                new_sel = int(clean[np.argmax(min_dF[clean])])
                no_clean = False
            else:
                new_sel = int(gate_filtered[np.argmax(min_dF[gate_filtered])])
                no_clean = True
            pop_success_count = int(success.sum())

        def particle_row(idx):
            if idx < 0 or idx >= n:
                return None
            return dict(
                idx=int(idx), n_gate=int(n_gate[idx]),
                violation=bool(violation[idx]), intent=bool(intent[idx]),
                success=bool(success[idx]), min_dist_f_delta=float(min_dF[idx]),
                min_dP1_th=float(min_dP1_th[idx]), min_dP1_ff=float(min_dP1_ff[idx]),
                parse_ok=bool(parse_ok[idx]),
            )

        results.append(dict(
            seed=seed, old_selected=old_sel, new_selected=new_sel,
            no_clean_particle=no_clean,
            population_success=pop_success_count, total_particles=n,
            old_row=particle_row(old_sel), new_row=particle_row(new_sel),
            all_particles=[particle_row(i) for i in range(n)],
        ))
        print(f"seed={seed} old={old_sel} new={new_sel} pop_success={pop_success_count}/{n} "
              f"no_clean={no_clean}", flush=True)

    OUT_PATH.write_text(json.dumps(dict(
        obj=OBJ, tau_obj=tau_obj, tau_rule=tau_rule, n_gt=n_gt, delta=DELTA,
        results=results,
    ), indent=2))
    print(f"saved -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
