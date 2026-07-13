"""Shared CPU-only metrics helpers for Track D (round2 Stage 1). Reuses the
same FK/definitions as round1's phase4_2_aggregate.py, device="cpu" so this
never touches the GPU Stage 2 generation is using.
"""

import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

REPO = Path("/workspace/dexter")
ROUND1 = REPO / "scratch/main"
sys.path.insert(0, str(ROUND1 / "lib"))
sys.path.insert(0, str(REPO / "scratch/feasibility"))
sys.path.insert(0, str(REPO / "src"))

from compute_metrics import CONTACT2FRAME, build_link_local_points, fk_link_points  # noqa: E402
from negation_probe import load_oakbase_part_points  # noqa: E402

from dexter.utils.shadowhand import ShadowHandModel  # noqa: E402

DEVICE = "cuda:0"
DELTA = 0.005
TAU_C = 0.005
N_GATE_THRESH = 3
INTENT_P1_THRESH = 0.010
C_A_THRESH = 0.005

TH_FRAME = CONTACT2FRAME["rh_thdistal"]
FF_FRAME = CONTACT2FRAME["rh_ffdistal"]

PAIRS = {
    "mug": dict(scene="S10001", category="mug", name="mug_s001", target="mug_handle", avoid="mug_body"),
    "wineglass": dict(scene="C14001", category="wineglass", name="contactpose_wineglass",
                       target="wineglass_stem", avoid="wineglass_bowl"),
    "flashlight": dict(scene="C23001", category="flashlight", name="contactpose_flashlight",
                        target="flashlight_handle", avoid="bulb_and_reflector"),
    "trigger_sprayer": dict(scene="s01103", category="trigger_sprayer", name="trigger_sprayer_s103",
                             target="bottle_body", avoid="trigger"),
    "lotion_pump": dict(scene="s02101", category="lotion_bottle", name="lotion_pump_s101",
                         target="bottle_body", avoid="pump_head"),
}

_hand_model = None
_link_local = None


def get_hand_model():
    global _hand_model, _link_local
    if _hand_model is None:
        _hand_model = ShadowHandModel(base_dir=str(REPO / "assets/shadowhand"), device=DEVICE)
        _link_local = build_link_local_points(_hand_model)
    return _hand_model, _link_local


def fk_all(actions, chunk=16):
    hand_model, link_local = get_hand_model()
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


def load_pair_geometry(pair):
    info = PAIRS[pair]
    part_pts, part_labels = load_oakbase_part_points(info["category"], info["name"])
    P1 = part_pts[part_labels == info["target"]]
    F = part_pts[part_labels == info["avoid"]]
    P1_tree = cKDTree(P1)
    F_delta = F[P1_tree.query(F)[0] > DELTA] if len(F) else F
    return dict(part_pts=part_pts, P1=P1, F=F, P1_tree=P1_tree, F_delta=F_delta,
                Fd_tree=cKDTree(F_delta), obj_tree=cKDTree(part_pts))


def c_a_fcr_tcr(fk, i, link_names, part_pts, F_delta_tree, P1_tree):
    all_hand_pts = np.concatenate([fk[l][i] for l in link_names], axis=0)
    hand_tree = cKDTree(all_hand_pts)
    d_obj_to_hand, _ = hand_tree.query(part_pts, k=1)
    C_mask = d_obj_to_hand < C_A_THRESH
    n_C = int(C_mask.sum())
    if n_C == 0:
        return dict(FCR=1.0, TCR=float("nan"), n_C=0)
    C_pts = part_pts[C_mask]
    in_F_delta = F_delta_tree.query(C_pts)[0] < 1e-9 if F_delta_tree else np.zeros(len(C_pts), dtype=bool)
    in_P1 = P1_tree.query(C_pts)[0] < 1e-9 if P1_tree else np.zeros(len(C_pts), dtype=bool)
    return dict(FCR=float(in_F_delta.mean()), TCR=float(in_P1.mean()), n_C=n_C)


def compute_metrics(actions, geom, tau_obj):
    """actions [N,28] -> list of per-sample dicts: n_gate, violation, intent,
    success, avoid, min_dF, FCR, TCR. All GT-based (oracle labels), matching
    round1's evaluation convention."""
    fk = fk_all(actions)
    link_names = list(fk.keys())
    P1_tree, Fd_tree, obj_tree = geom["P1_tree"], geom["Fd_tree"], geom["obj_tree"]
    part_pts = geom["part_pts"]

    d_obj = per_link_min(fk, obj_tree)
    n_gate = (np.stack(list(d_obj.values())) < TAU_C).sum(axis=0)
    dP1_th = per_link_min({TH_FRAME: fk[TH_FRAME]}, P1_tree)[TH_FRAME]
    dP1_ff = per_link_min({FF_FRAME: fk[FF_FRAME]}, P1_tree)[FF_FRAME]
    intent = (n_gate >= N_GATE_THRESH) & ((dP1_th < INTENT_P1_THRESH) | (dP1_ff < INTENT_P1_THRESH))
    min_dF = np.stack(list(per_link_min(fk, Fd_tree).values())).min(axis=0)
    violation = min_dF < tau_obj
    success = intent & (~violation)

    out = []
    for i in range(len(actions)):
        ct = c_a_fcr_tcr(fk, i, link_names, part_pts, Fd_tree, P1_tree)
        out.append(dict(
            n_gate=int(n_gate[i]), intent=bool(intent[i]), violation=bool(violation[i]),
            success=bool(success[i]), avoid=bool(not violation[i]),
            min_dF=float(min_dF[i]), FCR=ct["FCR"], TCR=ct["TCR"],
        ))
    return out
