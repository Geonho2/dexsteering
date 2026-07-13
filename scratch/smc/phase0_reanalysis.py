"""
Phase 0 — continuous-metric reanalysis of the feasibility samples (read-only).

Definitions (shared with Phases 1-2):
  P1 = OakBase part1 points, F = part2 points, obj = all part points.
  F_delta = {q in F : d(q, P1) > delta}, delta in {5mm, 10mm}.
  dn(x) = min(x, d_max)/d_max, d_max = 0.05.
  tau_obj(delta) = 25th percentile over part1-intent GT grasps of
                   min_l d(FK(a_GT)_l, F_delta).
  gate(N): #{l : d(FK(a)_l, obj) < 5mm} >= N.
  success = [min_l d(FK_l, F_delta) >= tau_obj] AND gate.
  targeting = dn(min_l d(FK_l, P1)).

Saves per-sample raw distances to phase0_distances.json (reused as the BoN
baseline pool in Phases 1-2) and the regime table to phase0_p_hat_v2.md.

Usage: CUDA_VISIBLE_DEVICES=2 python scratch/smc/phase0_reanalysis.py
"""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, "/workspace/dexter/scratch/main/lib")
sys.path.insert(0, "/workspace/dexter/scratch/screening/smoke_abc")
sys.path.insert(0, "/workspace/dexter/scratch/screening/phase1_2_ab_screen")
sys.path.insert(0, "/workspace/dexter/src")
sys.path.insert(0, "/workspace/dexter/scratch/feasibility")

from compute_metrics import (  # noqa: E402
    CONTACT2FRAME,
    DISTAL_LINKS,
    PRIMARY_A_LINKS,
    build_link_local_points,
    fk_link_points,
)
from negation_probe import DEVICE, load_oakbase_part_points  # noqa: E402
from smoke_abc import OBJECTS  # noqa: E402

from dexter.utils.shadowhand import ShadowHandModel  # noqa: E402

REPO = Path("/workspace/dexter")
DATA = Path("/root/data/dexgys_final/data")
SAMPLES_DIR = REPO / "scratch/feasibility/samples"
OUT_DIR = REPO / "scratch/smc"
OUT_DIR.mkdir(exist_ok=True)

D_MAX = 0.05
TAU_C = 0.005
DELTAS = [0.005, 0.010]
NS = [2, 3, 4]
FK_CHUNK = 16

# part1-intent GT query selection: mentions the target keyword, not the avoid one
TARGET_KW = {"knife": "handle", "mug": "handle", "wineglass": "stem"}
AVOID_KW = {"knife": "blade", "mug": "body", "wineglass": "bowl"}


def dn(x):
    return np.minimum(np.asarray(x, dtype=np.float64), D_MAX) / D_MAX


def per_link_min_dists(fk, tree):
    """fk: {link: [B, P, 3]} -> {link: [B] min distance}"""
    return {k: tree.query(v.reshape(-1, 3))[0].reshape(v.shape[:2]).min(axis=1)
            for k, v in fk.items()}


def fk_all_samples(hand_model, link_local, actions):
    fk_all = None
    for st in range(0, len(actions), FK_CHUNK):
        chunk = fk_link_points(hand_model, actions[st:st + FK_CHUNK], link_local)
        if fk_all is None:
            fk_all = {k: [v] for k, v in chunk.items()}
        else:
            for k, v in chunk.items():
                fk_all[k].append(v)
    return {k: np.concatenate(v, axis=0) for k, v in fk_all.items()}


def analyze_object(obj_name, info, hand_model, link_local):
    part_pts, part_labels = load_oakbase_part_points(info["category"], info["name"])
    P1 = part_pts[part_labels == info["target"]]
    F = part_pts[part_labels == info["avoid"]]
    P1_tree = cKDTree(P1)
    obj_tree = cKDTree(part_pts)

    Fd_trees = {}
    for delta in DELTAS:
        dP1_of_F = P1_tree.query(F)[0]
        Fd = F[dP1_of_F > delta]
        Fd_trees[delta] = cKDTree(Fd)

    # ---- GT calibration (tau_obj)
    queries = json.loads((DATA / info["scene"] / "queries.json").read_text())[0]["queries"]
    grasps = np.array(json.loads((DATA / info["scene"] / "grasps.json").read_text()),
                      dtype=np.float32)[:, :28]
    tkw, akw = TARGET_KW[obj_name], AVOID_KW[obj_name]
    gt_idx = [i for i, q in enumerate(queries) if tkw in q.lower() and akw not in q.lower()]
    fk_gt = fk_all_samples(hand_model, link_local, grasps[gt_idx])
    gt_info = {"indices": gt_idx, "queries": [queries[i] for i in gt_idx]}
    tau = {}
    for delta in DELTAS:
        d = per_link_min_dists(fk_gt, Fd_trees[delta])
        min_dF_gt = np.stack(list(d.values())).min(axis=0)  # [n_gt]
        tau[delta] = float(np.percentile(min_dF_gt, 25))
        gt_info[f"min_dF_gt_delta{int(delta*1000)}mm"] = [float(x) for x in min_dF_gt]
    gt_info["tau_obj"] = {str(k): v for k, v in tau.items()}

    # ---- samples
    records = []
    for cond in ["A", "C"]:
        samples = json.loads((SAMPLES_DIR / f"{obj_name}_{cond}.json").read_text())
        extra = SAMPLES_DIR / f"{obj_name}_{cond}_extra32.json"
        if extra.exists():
            samples += json.loads(extra.read_text())
        actions = np.array([s["action"] for s in samples], dtype=np.float32)[:, :28]
        fk = fk_all_samples(hand_model, link_local, actions)
        d_obj = per_link_min_dists(fk, obj_tree)
        d_P1 = per_link_min_dists(fk, P1_tree)
        gate_counts = (np.stack(list(d_obj.values())) < TAU_C).sum(axis=0)  # [K]
        min_dP1 = np.stack(list(d_P1.values())).min(axis=0)
        primary_dP1_a = np.stack([d_P1[CONTACT2FRAME[l]] for l in PRIMARY_A_LINKS]).max(axis=0)
        distal_dP1 = np.stack([d_P1[CONTACT2FRAME[l]] for l in DISTAL_LINKS])
        min_dF = {delta: np.stack(list(per_link_min_dists(fk, Fd_trees[delta]).values())).min(axis=0)
                  for delta in DELTAS}
        for i in range(len(samples)):
            rec = dict(
                obj=obj_name, condition=cond, sample_idx=i,
                gate_count=int(gate_counts[i]),
                min_dP1=float(min_dP1[i]),
                targeting_dn=float(dn(min_dP1[i])),
                primary_dP1_a=float(primary_dP1_a[i]),
                T_FK_b_10mm=int((distal_dP1[:, i] < 0.01).sum() > len(DISTAL_LINKS) / 2),
                min_dF={str(delta): float(min_dF[delta][i]) for delta in DELTAS},
                success={
                    f"delta{int(delta*1000)}_N{N}": int(
                        (min_dF[delta][i] >= tau[delta]) and (gate_counts[i] >= N)
                    )
                    for delta in DELTAS for N in NS
                },
            )
            records.append(rec)
        print(f"[{obj_name} {cond}] {len(samples)} samples", flush=True)
    return records, gt_info, tau


def quartiles(x):
    q = np.percentile(x, [25, 50, 75])
    return f"{q[0]*1000:.1f}/{q[1]*1000:.1f}/{q[2]*1000:.1f}"


def main():
    hand_model = ShadowHandModel(base_dir=str(REPO / "assets/shadowhand"), device=DEVICE)
    link_local = build_link_local_points(hand_model)

    all_records, gt_infos = [], {}
    for obj_name, info in OBJECTS.items():
        recs, gt_info, tau = analyze_object(obj_name, info, hand_model, link_local)
        all_records.extend(recs)
        gt_infos[obj_name] = gt_info

    (OUT_DIR / "phase0_distances.json").write_text(json.dumps(
        {"records": all_records, "gt_calibration": gt_infos,
         "params": {"d_max": D_MAX, "tau_c": TAU_C, "deltas": DELTAS, "Ns": NS}}))

    # ---- markdown table
    L = []
    L.append("# Phase 0 — 연속 지표 기반 p̂ 재판정 (v2, 2026-07-03)")
    L.append("")
    L.append(f"d_max={D_MAX}m, gate tau_c={TAU_C*1000:.0f}mm, "
             "success = [min_l d(FK_l, F_delta) ≥ tau_obj] ∧ [gate(N)].")
    L.append("")
    L.append("## GT 보정 (tau_obj)")
    L.append("")
    L.append("| obj | part1-intent GT 수 | GT query 인덱스 | min-dist-to-F_delta 분포 (mm) | tau_obj δ=5mm | tau_obj δ=10mm |")
    L.append("|---|---|---|---|---|---|")
    for obj, g in gt_infos.items():
        d5 = np.array(g["min_dF_gt_delta5mm"]) * 1000
        L.append(f"| {obj} | {len(g['indices'])} | {g['indices']} | "
                 f"δ5: min {d5.min():.1f} / q25 {np.percentile(d5,25):.1f} / med {np.median(d5):.1f} / max {d5.max():.1f} | "
                 f"{g['tau_obj']['0.005']*1000:.1f}mm | {g['tau_obj']['0.01']*1000:.1f}mm |")
    L.append("")
    L.append("## 메인 테이블 (성공률 / targeting / 거리 분포)")
    L.append("")
    L.append("| obj | cond | K | δ(mm) | success N=2 | N=3 | N=4 | gate통과율(N=3) | "
             "targeting_dn q25/50/75 | min-dist-to-F_delta q25/50/75 (mm) | tau_obj(mm) |")
    L.append("|" + "---|" * 11)
    regime = {}
    for obj in ["knife", "mug", "wineglass"]:
        tau5 = gt_infos[obj]["tau_obj"]["0.005"]
        tau10 = gt_infos[obj]["tau_obj"]["0.01"]
        for cond in ["A", "C"]:
            rs = [r for r in all_records if r["obj"] == obj and r["condition"] == cond]
            K = len(rs)
            tgt = np.array([r["targeting_dn"] for r in rs])
            gate3 = np.mean([r["gate_count"] >= 3 for r in rs])
            for delta, tau in [(0.005, tau5), (0.01, tau10)]:
                dF = np.array([r["min_dF"][str(delta)] for r in rs])
                sr = {N: np.mean([r["success"][f"delta{int(delta*1000)}_N{N}"] for r in rs]) for N in NS}
                L.append(f"| {obj} | {cond} | {K} | {int(delta*1000)} | "
                         f"{sr[2]:.3f} | {sr[3]:.3f} | {sr[4]:.3f} | {gate3:.2f} | "
                         f"{quartiles(tgt * D_MAX)} "
                         f"| {quartiles(dF)} | {tau*1000:.1f} |")
                if delta == 0.005:
                    regime[(obj, cond)] = (sr[3], K, dF, tau)
    L.append("")
    L.append("(targeting_dn 열은 dn 값 q25/50/75 ×0.05m→mm 환산 표기 — dn=1.0이 50mm 상한.)")
    L.append("")
    L.append("## regime 재판정 (δ=5mm, N=3 기준)")
    L.append("")
    L.append("| obj | cond | success rate | 판정 |")
    L.append("|---|---|---|---|")
    for (obj, cond), (sr, K, dF, tau) in regime.items():
        n = int(round(sr * K))
        if sr >= 1 / 8:
            verdict = "BoN-easy (≥1/8)"
        elif sr >= 1 / 32:
            verdict = "SMC 본무대 [1/32, 1/8)"
        else:
            q75 = np.percentile(dF, 75)
            if q75 >= 0.5 * tau:
                verdict = f"near-miss 증폭 대상 (성공 0, q75={q75*1000:.1f}mm vs tau={tau*1000:.1f}mm)"
            else:
                verdict = f"proposal twisting 후보 (성공 0, q75={q75*1000:.1f}mm ≪ tau)"
        L.append(f"| {obj} | {cond} | {sr:.3f} ({n}/{K}) | {verdict} |")

    (OUT_DIR / "phase0_p_hat_v2.md").write_text("\n".join(L) + "\n")
    print("wrote phase0_p_hat_v2.md and phase0_distances.json")


if __name__ == "__main__":
    main()
