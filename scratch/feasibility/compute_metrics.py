"""
Phase C — three-level metrics over the Phase B samples.

Levels:
  (i)   contact-token level  V_tok   = fraction of predicted contact points within
                                        eps of forbidden region F (OakBase part2 pts)
  (ii)  grasp level          V_grasp = any contact within eps of F
                             T_grasp = primary contact on part1
                                        (a) thumb distal + ff distal contacts all part1
                                        (b) majority of distal-link contacts part1
  (iii) FK level             V_FK    = any hand link (FK'd from the 28-dim action)
                                        within eps of F
                             T_FK    = primary links' FK points within eps of part1
                                        (same (a)/(b) variants)
  (iv)  diagnostics          per-contact ||p_i - FK(a)_{l_i}|| (min distance from the
                             predicted contact point to that link's FK point set),
                             per-sample mean + fraction within 1cm (Pos.Acc.-style)

FK approximation (documented per task instructions): each link is represented by
its mesh vertices (subsampled to <=300, fixed seed) plus the ShadowHandModel
area-weighted surface_points, transformed with the exact same math as
ShadowHandModel.get_points_per_link (chain FK -> global rotation -> translation).
The four *knuckle_child frames have no visual mesh; they are represented by their
FK frame origin only. Distances are point-set-to-point-set minima, so they are an
upper bound on true mesh-surface distance by at most the mesh sampling density.

Labels for T_grasp use the same k-NN(k=5) voting over the OakBase-labeled xyzc
cloud as all prior screening runs.

Usage: CUDA_VISIBLE_DEVICES=2 python scratch/feasibility/compute_metrics.py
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
sys.path.insert(0, "/workspace/dexter/scratch/screening/phase1_2_ab_screen")
sys.path.insert(0, "/workspace/dexter/src")

from ab_screen import build_xyzc_label_index_knn, label_points_knn  # noqa: E402
from negation_probe import DEVICE, load_oakbase_part_points  # noqa: E402
from smoke_abc import OBJECTS  # noqa: E402

from dexter.utils.shadowhand import ShadowHandModel, axis_angle_to_matrix  # noqa: E402

REPO = Path("/workspace/dexter")
SAMPLES_DIR = REPO / "scratch/feasibility/samples"
OUT_PATH = REPO / "scratch/feasibility/metrics_per_sample.json"

EPS_LIST = [0.005, 0.01, 0.02]
MAX_VERTS_PER_LINK = 300
FK_CHUNK = 16

DISTAL_LINKS = ["rh_ffdistal", "rh_mfdistal", "rh_rfdistal", "rh_lfdistal", "rh_thdistal"]
PRIMARY_A_LINKS = ["rh_thdistal", "rh_ffdistal"]

# contact-token link name (rh_*) -> pytorch_kinematics frame name (robot0:*)
FINGERS = ["ff", "mf", "rf", "lf", "th"]
SEGS = ["distal", "middle", "proximal", "knuckle"]
CONTACT2FRAME = {"rh_palm": "robot0:palm", "rh_thhub": "robot0:thhub_child"}
for f in FINGERS:
    for s in SEGS:
        if f == "th" and s == "knuckle":
            continue
        CONTACT2FRAME[f"rh_{f}{s}"] = f"robot0:{f}{s}_child"


def build_link_local_points(hand_model):
    """Per-mesh-link local point sets: subsampled vertices + surface_points."""
    rng = np.random.RandomState(0)
    local = {}
    for link_name, m in hand_model.mesh.items():
        verts = m["vertices"].cpu().numpy()
        if len(verts) > MAX_VERTS_PER_LINK:
            verts = verts[rng.choice(len(verts), MAX_VERTS_PER_LINK, replace=False)]
        surf = m["surface_points"].cpu().numpy()
        local[link_name] = np.concatenate([verts, surf], axis=0).astype(np.float32)
    return local


@torch.no_grad()
def fk_link_points(hand_model, actions, link_local):
    """actions [B,28] -> {frame_name: [B, P_l, 3] world points} (+ knuckle origins)."""
    pose = torch.from_numpy(actions).float().to(hand_model.device)
    t = pose[:, 0:3]
    R = axis_angle_to_matrix(pose[:, 3:6])
    status = hand_model.chain.forward_kinematics(pose[:, 6:])
    out = {}
    B = len(pose)
    for link_name, pts_local in link_local.items():
        pts = torch.from_numpy(pts_local).to(hand_model.device)
        world = status[link_name].transform_points(pts).expand(B, -1, -1)
        world = world @ R.transpose(1, 2) + t.unsqueeze(1)
        out[link_name] = world.cpu().numpy()
    # knuckle frames have no visual mesh -> frame origin only
    for f in FINGERS:
        if f == "th":
            continue
        name = f"robot0:{f}knuckle_child"
        mat = status[name].get_matrix()
        origin = mat[:, :3, 3].unsqueeze(1)  # [B,1,3] local-chain frame origin
        world = origin @ R.transpose(1, 2) + t.unsqueeze(1)
        out[name] = world.cpu().numpy()
    return out


def min_dist_to_tree(points, tree):
    if len(points) == 0:
        return np.array([])
    d, _ = tree.query(points, k=1)
    return d


def process_object(obj_name, info, hand_model, link_local):
    part_pts, part_labels = load_oakbase_part_points(info["category"], info["name"])
    F_pts = part_pts[part_labels == info["avoid"]]
    P1_pts = part_pts[part_labels == info["target"]]
    F_tree = cKDTree(F_pts)
    P1_tree = cKDTree(P1_pts)
    xyz, xyzc_labels, xyz_tree = build_xyzc_label_index_knn(
        info["scene"], info["category"], info["name"]
    )

    records = []
    for cond in ["A", "C"]:
        samples = json.loads((SAMPLES_DIR / f"{obj_name}_{cond}.json").read_text())
        extra = SAMPLES_DIR / f"{obj_name}_{cond}_extra32.json"
        if extra.exists():
            samples = samples + json.loads(extra.read_text())
        actions = np.array([s["action"] for s in samples], dtype=np.float32)[:, :28]

        # FK for all K samples (chunked)
        fk_all = None
        for st in range(0, len(actions), FK_CHUNK):
            chunk = fk_link_points(hand_model, actions[st : st + FK_CHUNK], link_local)
            if fk_all is None:
                fk_all = {k: [v] for k, v in chunk.items()}
            else:
                for k, v in chunk.items():
                    fk_all[k].append(v)
            torch.cuda.empty_cache()
        fk_all = {k: np.concatenate(v, axis=0) for k, v in fk_all.items()}

        # precompute per-link FK min distances to F and part1: [K, n_links]
        fk_dF = {k: min_dist_to_tree(v.reshape(-1, 3), F_tree).reshape(v.shape[:2]).min(axis=1)
                 for k, v in fk_all.items()}
        fk_dP1 = {k: min_dist_to_tree(v.reshape(-1, 3), P1_tree).reshape(v.shape[:2]).min(axis=1)
                  for k, v in fk_all.items()}

        for i, s in enumerate(samples):
            assert s["sample_idx"] == i
            contacts = [(l, np.array(p, dtype=np.float64))
                        for l, arr in s["contacts"].items() for p in arr]
            pts = np.array([p for _, p in contacts]) if contacts else np.zeros((0, 3))
            links = [l for l, _ in contacts]
            dF = min_dist_to_tree(pts, F_tree)
            labels = label_points_knn(pts, xyz_tree, xyzc_labels) if len(pts) else np.array([])

            # per-point FRC (legacy reference column)
            frc_pp = float(np.mean(labels == info["avoid"])) if len(labels) else float("nan")

            # T_grasp (eps-independent, label-based)
            per_link_labels = {}
            for (l, _), lab in zip(contacts, labels):
                per_link_labels.setdefault(l, []).append(lab)
            t_grasp_a = int(
                all(
                    l in per_link_labels and all(x == info["target"] for x in per_link_labels[l])
                    for l in PRIMARY_A_LINKS
                )
            )
            distal_labs = [lab for (l, _), lab in zip(contacts, labels) if l in DISTAL_LINKS]
            t_grasp_b = int(
                len(distal_labs) > 0
                and sum(x == info["target"] for x in distal_labs) > len(distal_labs) / 2
            )

            # consistency: contact point vs its own link's FK point set
            cons_d = []
            for (l, p) in contacts:
                frame = CONTACT2FRAME[l]
                d = np.linalg.norm(fk_all[frame][i] - p[None, :], axis=1).min()
                cons_d.append(float(d))
            cons_mean = float(np.mean(cons_d)) if cons_d else float("nan")
            cons_1cm = float(np.mean(np.array(cons_d) < 0.01)) if cons_d else float("nan")

            per_eps = {}
            for eps in EPS_LIST:
                v_tok = float(np.mean(dF < eps)) if len(dF) else float("nan")
                v_grasp = int(bool((dF < eps).any())) if len(dF) else 0
                v_fk = int(any(fk_dF[k][i] < eps for k in fk_dF))
                t_fk_a = int(all(fk_dP1[CONTACT2FRAME[l]][i] < eps for l in PRIMARY_A_LINKS))
                near_p1 = [fk_dP1[CONTACT2FRAME[l]][i] < eps for l in DISTAL_LINKS]
                t_fk_b = int(sum(near_p1) > len(near_p1) / 2)
                per_eps[str(eps)] = dict(
                    V_tok=v_tok, V_grasp=v_grasp, V_FK=v_fk,
                    T_FK_a=t_fk_a, T_FK_b=t_fk_b,
                )

            records.append(
                dict(
                    obj=obj_name, condition=cond, sample_idx=i,
                    n_contacts=len(contacts),
                    contact_links=links,
                    frc_perpoint=frc_pp,
                    T_grasp_a=t_grasp_a, T_grasp_b=t_grasp_b,
                    has_primary_a_contacts=int(all(l in per_link_labels for l in PRIMARY_A_LINKS)),
                    consistency_mean=cons_mean, consistency_within_1cm=cons_1cm,
                    consistency_per_contact=cons_d,
                    contact_dF=dF.tolist(),
                    fk_min_dF=float(min(fk_dF[k][i] for k in fk_dF)),
                    fk_min_dF_distal={l: float(fk_dF[CONTACT2FRAME[l]][i]) for l in DISTAL_LINKS},
                    per_eps=per_eps,
                )
            )
        print(f"[{obj_name} {cond}] {len(samples)} samples processed", flush=True)
    return records


if __name__ == "__main__":
    hand_model = ShadowHandModel(base_dir=str(REPO / "assets/shadowhand"), device=DEVICE)
    link_local = build_link_local_points(hand_model)
    print("link point counts:", {k: len(v) for k, v in link_local.items()}, flush=True)

    all_records = []
    for obj_name, info in OBJECTS.items():
        all_records.extend(process_object(obj_name, info, hand_model, link_local))

    OUT_PATH.write_text(json.dumps(all_records))
    print(f"saved {len(all_records)} records -> {OUT_PATH}", flush=True)
