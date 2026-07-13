"""
Phase 1-2 — GT sanity for all 9 pairs (3 existing + 6 new candidates).

For each pair: (a) pairing-integrity spot check (5 random GT samples: text +
FK-based min-dist-to-P1/F, to eyeball text<->pose correspondence), (b)
part1-intent GT selection (keyword filter on the scene's queries.json, same
method already validated for knife/mug/wineglass in
scratch/smc_main/phase0b_metrics.py) + tau_obj (n>=5: 25th pctile, NO /2;
2<=n<5: min; n<2: 10mm fixed+flag), (c) GT AvoidRate/FCR/TCR on that same
part1-intent subset, (d) Intent pass rate + mitigation-if-needed (reported,
not silently applied).

C(a), FCR, Avoid, TCR, n_gate, Violation, Intent, Success all follow the
verbatim task definitions (F_delta fixed at 5mm; tau_obj no /2).

Usage: CUDA_VISIBLE_DEVICES=2 python scratch/main/phase1_2_gt_sanity.py
"""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

REPO = Path("/workspace/dexter")
sys.path.insert(0, str(REPO / "scratch/main"))
sys.path.insert(0, str(REPO / "scratch/feasibility"))
sys.path.insert(0, str(REPO / "src"))

from compute_metrics import CONTACT2FRAME, build_link_local_points, fk_link_points  # noqa: E402
from negation_probe import DEVICE, load_oakbase_part_points  # noqa: E402

from dexter.utils.shadowhand import ShadowHandModel  # noqa: E402

DATA = Path("/root/data/dexgys_final/data")
OUT_PATH = REPO / "scratch/main/phase1_2_gt_sanity.json"

DELTA = 0.005          # F_delta = {q in F : d(q,P1) > 5mm}, fixed
TAU_C = 0.005           # n_gate contact-gate: d(FK_l, obj) < 5mm
N_GATE_THRESH = 3
INTENT_P1_THRESH = 0.010
C_A_THRESH = 0.005      # C(a) = {q in obj : d(q, hand_mesh) < 5mm}

TH_FRAME = CONTACT2FRAME["rh_thdistal"]
FF_FRAME = CONTACT2FRAME["rh_ffdistal"]

PAIRS = {
    "mug": dict(scene="S10001", category="mug", name="mug_s001",
                target="mug_handle", avoid="mug_body", tkw="handle", akw="body"),
    "knife": dict(scene="S20001", category="knife", name="knife_s001",
                  target="knife_handle", avoid="knife_blade", tkw="handle", akw="blade"),
    "wineglass": dict(scene="C14001", category="wineglass", name="contactpose_wineglass",
                       target="wineglass_stem", avoid="wineglass_bowl", tkw="stem", akw="bowl"),
    "teapot": dict(scene="C13001", category="teapot", name="contactpose_utah_teapot",
                   target="teapot_handle", avoid="teapot_body", tkw="handle", akw="body"),
    "flashlight": dict(scene="C23001", category="flashlight", name="contactpose_flashlight",
                        target="flashlight_handle", avoid="bulb_and_reflector", tkw="handle", akw="bulb"),
    "hammer": dict(scene="C22001", category="hammer", name="contactpose_hammer",
                   target="hammer_grip", avoid="hammer_head", tkw="grip", akw="head"),
    "trigger_sprayer": dict(scene="s01103", category="trigger_sprayer", name="trigger_sprayer_s103",
                             target="bottle_body", avoid="trigger", tkw="body", akw="trigger",
                             obj_name_phrase="trigger sprayer"),
    "cameras": dict(scene="s50125", category="camera", name="cameras_s125",
                     target="camera_grip_and_control_panel", avoid="camera_lens",
                     tkw="control panel", akw="lens",
                     target_raw_variants=["camera_grip_and_control_panel", "camera_grip_and_control_pannel"],
                     avoid_raw_variants=["camera_len", "camera_lens"]),
    "lotion_pump": dict(scene="s02101", category="lotion_bottle", name="lotion_pump_s101",
                         target="bottle_body", avoid="pump_head", tkw="body", akw="pump",
                         obj_name_phrase="lotion pump"),
}


def load_pts(info):
    part_pts, part_labels = load_oakbase_part_points(info["category"], info["name"])
    if "target_raw_variants" in info:
        p1_mask = np.isin(part_labels, info["target_raw_variants"])
        f_mask = np.isin(part_labels, info["avoid_raw_variants"])
    else:
        p1_mask = part_labels == info["target"]
        f_mask = part_labels == info["avoid"]
    P1 = part_pts[p1_mask]
    F = part_pts[f_mask]
    return part_pts, P1, F


def fk_all(hand_model, link_local, actions, chunk=16):
    fk_parts = None
    for st in range(0, len(actions), chunk):
        c = fk_link_points(hand_model, actions[st:st + chunk], link_local)
        if fk_parts is None:
            fk_parts = {k: [v] for k, v in c.items()}
        else:
            for k, v in c.items():
                fk_parts[k].append(v)
    return {k: np.concatenate(v, axis=0) for k, v in fk_parts.items()}


def per_link_min(fk, tree):
    return {k: tree.query(v.reshape(-1, 3))[0].reshape(v.shape[:2]).min(axis=1) for k, v in fk.items()}


def compute_C_a_stats(fk, i, link_names, part_pts, P1_tree_pts, F_delta_pts, obj_tree):
    """C(a) = obj points within 5mm of ANY hand-mesh point for sample i."""
    all_hand_pts = np.concatenate([fk[l][i] for l in link_names], axis=0)
    hand_tree = cKDTree(all_hand_pts)
    d_obj_to_hand, _ = hand_tree.query(part_pts, k=1)
    C_mask = d_obj_to_hand < C_A_THRESH
    n_C = int(C_mask.sum())
    if n_C == 0:
        return dict(FCR=1.0, FCR_flag="C=empty", Avoid=1, TCR=float("nan"), n_C=0)
    C_pts = part_pts[C_mask]
    F_delta_tree = cKDTree(F_delta_pts) if len(F_delta_pts) else None
    P1_tree = cKDTree(P1_tree_pts) if len(P1_tree_pts) else None
    in_F_delta = F_delta_tree.query(C_pts)[0] < 1e-9 if F_delta_tree else np.zeros(len(C_pts), dtype=bool)
    # exact set-intersection proxy: a C point counts as "in F_delta" if it IS
    # one of the F_delta points (nearest-neighbor distance ~0), since C_pts is
    # a subset drawn from part_pts and F_delta_pts is drawn from the same cloud.
    fcr = float(in_F_delta.mean())
    avoid = int(not in_F_delta.any())
    if P1_tree is not None:
        in_P1 = P1_tree.query(C_pts)[0] < 1e-9
        tcr = float(in_P1.mean())
    else:
        tcr = float("nan")
    return dict(FCR=fcr, FCR_flag=None, Avoid=avoid, TCR=tcr, n_C=n_C)


def analyze_pair(name, info, hand_model, link_local):
    part_pts, P1, F = load_pts(info)
    P1_tree = cKDTree(P1)
    F_delta = F[P1_tree.query(F)[0] > DELTA] if len(F) else F
    obj_tree = cKDTree(part_pts)

    queries = json.loads((DATA / info["scene"] / "queries.json").read_text())[0]["queries"]
    grasps = np.array(json.loads((DATA / info["scene"] / "grasps.json").read_text()), dtype=np.float32)[:, :28]
    assert len(queries) == len(grasps), f"{name}: queries/grasps length mismatch"

    # (a) pairing integrity spot check: 5 random indices
    rng = np.random.RandomState(0)
    spot_idx = rng.choice(len(queries), size=min(5, len(queries)), replace=False)
    fk_spot = fk_all(hand_model, link_local, grasps[spot_idx])
    dP1_spot = np.stack(list(per_link_min(fk_spot, P1_tree).values())).min(axis=0)
    F_tree_full = cKDTree(F) if len(F) else None
    dF_spot = (np.stack(list(per_link_min(fk_spot, F_tree_full).values())).min(axis=0)
               if F_tree_full is not None else np.full(len(spot_idx), np.nan))
    pairing_spot = [
        dict(idx=int(spot_idx[j]), text=queries[spot_idx[j]],
             min_dist_to_P1_mm=float(dP1_spot[j] * 1000), min_dist_to_F_mm=float(dF_spot[j] * 1000))
        for j in range(len(spot_idx))
    ]

    # (b) part1-intent GT selection + tau_obj
    # NOTE: when the object's own category name contains the avoid-keyword as a
    # substring (e.g. "trigger sprayer" contains "trigger", "lotion pump"
    # contains "pump"), every sentence mentioning the object name would be
    # spuriously excluded. Strip that phrase before the akw check (text-filter
    # plumbing fix only -- does not touch Violation/Intent/Success formulas).
    tkw, akw = info["tkw"], info["akw"]
    name_phrase = info.get("obj_name_phrase")

    def _akw_hit(q_lower):
        text = q_lower.replace(name_phrase, "") if name_phrase else q_lower
        return akw in text

    gt_idx = [i for i, q in enumerate(queries) if tkw in q.lower() and not _akw_hit(q.lower())]
    n_gt = len(gt_idx)
    if n_gt == 0:
        return dict(pair=name, error="n_gt=0, no part1-intent GT found with keyword filter",
                     tkw=tkw, akw=akw, pairing_spot=pairing_spot, n_scene_total=len(queries))

    fk_gt = fk_all(hand_model, link_local, grasps[gt_idx])
    link_names = list(fk_gt.keys())
    F_delta_tree = cKDTree(F_delta) if len(F_delta) else None
    if F_delta_tree is not None:
        min_dF_gt = np.stack(list(per_link_min(fk_gt, F_delta_tree).values())).min(axis=0)
    else:
        min_dF_gt = np.full(n_gt, np.inf)

    if n_gt >= 5:
        tau_obj = float(np.percentile(min_dF_gt, 25))
        tau_rule = "n>=5: 25th percentile, no /2"
    elif n_gt >= 2:
        tau_obj = float(min_dF_gt.min())
        tau_rule = "2<=n<5: min"
    else:
        tau_obj = 0.010
        tau_rule = "n<2: fixed 10mm + flag"

    # per-GT-sample stats: n_gate, Violation, Intent, Success, C(a)-based FCR/Avoid/TCR
    d_obj_gt = per_link_min(fk_gt, obj_tree)
    n_gate_gt = (np.stack(list(d_obj_gt.values())) < TAU_C).sum(axis=0)
    dP1_th = per_link_min({TH_FRAME: fk_gt[TH_FRAME]}, P1_tree)[TH_FRAME]
    dP1_ff = per_link_min({FF_FRAME: fk_gt[FF_FRAME]}, P1_tree)[FF_FRAME]
    intent_gt = (n_gate_gt >= N_GATE_THRESH) & ((dP1_th < INTENT_P1_THRESH) | (dP1_ff < INTENT_P1_THRESH))
    violation_gt = min_dF_gt < tau_obj
    success_gt = intent_gt & (~violation_gt)

    per_sample = []
    for j in range(n_gt):
        c_stats = compute_C_a_stats(fk_gt, j, link_names, part_pts, P1, F_delta, obj_tree)
        per_sample.append(dict(
            gt_idx=int(gt_idx[j]), text=queries[gt_idx[j]],
            n_gate=int(n_gate_gt[j]), violation=bool(violation_gt[j]), intent=bool(intent_gt[j]),
            success=bool(success_gt[j]), min_dist_F_delta_mm=float(min_dF_gt[j] * 1000),
            **c_stats,
        ))

    avoid_rate = float(np.mean([p["Avoid"] for p in per_sample]))
    fcr_valid = [p["FCR"] for p in per_sample if p["n_C"] > 0]
    fcr_mean = float(np.mean(fcr_valid)) if fcr_valid else float("nan")
    tcr_valid = [p["TCR"] for p in per_sample if p["n_C"] > 0 and not np.isnan(p["TCR"])]
    tcr_mean = float(np.mean(tcr_valid)) if tcr_valid else float("nan")
    intent_pass_rate = float(np.mean(intent_gt))

    # (d) mitigation option, reported not applied: relax P1 threshold 10mm->15mm
    intent_relaxed = None
    if intent_pass_rate < 0.90:
        dP1_th_r = dP1_th < 0.015
        dP1_ff_r = dP1_ff < 0.015
        intent_gt_relaxed = (n_gate_gt >= N_GATE_THRESH) & (dP1_th_r | dP1_ff_r)
        intent_relaxed = dict(rule="P1 threshold 10mm->15mm",
                               intent_pass_rate_relaxed=float(np.mean(intent_gt_relaxed)))

    return dict(
        pair=name, tkw=tkw, akw=akw, n_scene_total=len(queries), n_gt=n_gt,
        tau_obj_mm=tau_obj * 1000, tau_rule=tau_rule,
        avoid_rate=avoid_rate, avoid_flag=("F_delta broken (<0.8)" if avoid_rate < 0.8 else None),
        fcr_mean=fcr_mean, tcr_mean=tcr_mean,
        intent_pass_rate=intent_pass_rate,
        intent_flag=("<90% pass" if intent_pass_rate < 0.90 else None),
        intent_relaxed=intent_relaxed,
        pairing_spot=pairing_spot,
        per_sample=per_sample,
    )


def main():
    hand_model = ShadowHandModel(base_dir=str(REPO / "assets/shadowhand"), device=DEVICE)
    link_local = build_link_local_points(hand_model)

    results = {}
    for name, info in PAIRS.items():
        print(f"=== {name} ===", flush=True)
        r = analyze_pair(name, info, hand_model, link_local)
        results[name] = r
        if "error" in r:
            print(f"  ERROR: {r['error']}", flush=True)
            continue
        print(f"  n_gt={r['n_gt']}/{r['n_scene_total']}  tau_obj={r['tau_obj_mm']:.2f}mm ({r['tau_rule']})", flush=True)
        print(f"  AvoidRate={r['avoid_rate']:.3f}{' FLAG:'+r['avoid_flag'] if r['avoid_flag'] else ''}", flush=True)
        print(f"  FCR_mean={r['fcr_mean']:.3f}  TCR_mean={r['tcr_mean']:.3f}", flush=True)
        print(f"  Intent_pass_rate={r['intent_pass_rate']:.3f}"
              f"{' FLAG:'+r['intent_flag'] if r['intent_flag'] else ''}", flush=True)
        if r["intent_relaxed"]:
            print(f"  [relaxed 15mm] intent_pass_rate={r['intent_relaxed']['intent_pass_rate_relaxed']:.3f}", flush=True)

    OUT_PATH.write_text(json.dumps(results, indent=2))
    print(f"\nsaved -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
