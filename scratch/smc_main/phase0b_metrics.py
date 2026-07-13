"""
Phase 0-b — continuous-metric reanalysis of the new-checkpoint (dexter_repo_fixed)
rebaseline samples (scratch/smc_main/samples/*.json), adapted from
scratch/smc/phase0_reanalysis.py (old-checkpoint version) with the same
definitions, plus per-sample consistency (contact-token <-> FK mean distance
and %-within-1cm) ported from scratch/feasibility/compute_metrics.py -- this is
the explicit old-vs-new checkpoint comparison point called for by the task.

Usage: CUDA_VISIBLE_DEVICES=0 python scratch/smc_main/phase0b_metrics.py
"""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

PRIOR_SCRATCHPAD = "/workspace/dexter/scratch/main/lib"
sys.path.insert(0, PRIOR_SCRATCHPAD)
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
SAMPLES_DIR = REPO / "scratch/smc_main/samples"
OUT_DIR = REPO / "scratch/smc_main"

D_MAX = 0.05
TAU_C = 0.005
DELTAS = [0.005, 0.010]
NS = [2, 3, 4]
FK_CHUNK = 16

TARGET_KW = {"knife": "handle", "mug": "handle", "wineglass": "stem"}
AVOID_KW = {"knife": "blade", "mug": "body", "wineglass": "bowl"}

# old-checkpoint (dexter_repo/final) consistency baseline, cm, for the report
# table -- from scratch/feasibility/metrics_per_sample.json (K=32, same T/top_k)
OLD_CONSISTENCY_CM = {
    ("knife", "A"): 6.33, ("knife", "C"): 6.08,
    ("mug", "A"): 11.14, ("mug", "C"): 9.73,
    ("wineglass", "A"): 3.02, ("wineglass", "C"): 7.31,
}


def dn(x):
    return np.minimum(np.asarray(x, dtype=np.float64), D_MAX) / D_MAX


def per_link_min_dists(fk, tree):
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


def consistency_per_sample(contacts, fk_all, i):
    ds = []
    for l, arr in contacts.items():
        if l not in CONTACT2FRAME:
            continue
        frame = CONTACT2FRAME[l]
        for p in np.asarray(arr).reshape(-1, 3):
            ds.append(float(np.linalg.norm(fk_all[frame][i] - p[None, :], axis=1).min()))
    if not ds:
        return float("nan"), float("nan")
    return float(np.mean(ds)), float(np.mean(np.array(ds) < 0.01))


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
        min_dF_gt = np.stack(list(d.values())).min(axis=0)
        tau[delta] = float(np.percentile(min_dF_gt, 25))
        gt_info[f"min_dF_gt_delta{int(delta*1000)}mm"] = [float(x) for x in min_dF_gt]
    gt_info["tau_obj"] = {str(k): v for k, v in tau.items()}

    records = []
    for cond in ["A", "C"]:
        samples = json.loads((SAMPLES_DIR / f"{obj_name}_{cond}.json").read_text())
        actions = np.array([s["action"] for s in samples], dtype=np.float32)[:, :28]
        fk = fk_all_samples(hand_model, link_local, actions)
        d_obj = per_link_min_dists(fk, obj_tree)
        d_P1 = per_link_min_dists(fk, P1_tree)
        gate_counts = (np.stack(list(d_obj.values())) < TAU_C).sum(axis=0)
        min_dP1 = np.stack(list(d_P1.values())).min(axis=0)
        min_dF = {delta: np.stack(list(per_link_min_dists(fk, Fd_trees[delta]).values())).min(axis=0)
                  for delta in DELTAS}
        for i, s in enumerate(samples):
            cons_mean, cons_1cm = consistency_per_sample(s["contacts"], fk, i)
            rec = dict(
                obj=obj_name, condition=cond, sample_idx=i, seed_chunk=s["seed_chunk"],
                gate_count=int(gate_counts[i]),
                min_dP1=float(min_dP1[i]),
                targeting_dn=float(dn(min_dP1[i])),
                consistency_mean=cons_mean, consistency_within_1cm=cons_1cm,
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

    L = []
    L.append("# Phase 0-b — 새 checkpoint(dexter_repo_fixed) 재베이스라인 (2026-07-08)")
    L.append("")
    L.append(f"d_max={D_MAX}m, gate tau_c={TAU_C*1000:.0f}mm, K=32, T=4.0, top_k=50, "
             "success = [min_l d(FK_l, F_delta) >= tau_obj] AND [gate(N)].")
    L.append("")
    L.append("## GT 보정 (tau_obj)")
    L.append("")
    L.append("| obj | part1-intent GT 수 | GT query 인덱스 | min-dist-to-F_delta 분포 (mm) | tau_obj d=5mm | tau_obj d=10mm |")
    L.append("|---|---|---|---|---|---|")
    for obj, g in gt_infos.items():
        d5 = np.array(g["min_dF_gt_delta5mm"]) * 1000
        L.append(f"| {obj} | {len(g['indices'])} | {g['indices']} | "
                 f"d5: min {d5.min():.1f} / q25 {np.percentile(d5,25):.1f} / med {np.median(d5):.1f} / max {d5.max():.1f} | "
                 f"{g['tau_obj']['0.005']*1000:.1f}mm | {g['tau_obj']['0.01']*1000:.1f}mm |")
    L.append("")
    L.append("## 메인 테이블 (성공률 / targeting / 거리 분포 / consistency)")
    L.append("")
    L.append("| obj | cond | K | success(d5,N3) | gate통과율(N3) | targeting_dn q25/50/75 | "
             "min-dist-to-F_delta q25/50/75 (mm) | tau_obj(mm) | consistency mean(cm) NEW | consistency mean(cm) OLD(dexter_repo) |")
    L.append("|" + "---|" * 10)
    regime = {}
    for obj in ["knife", "mug", "wineglass"]:
        tau5 = gt_infos[obj]["tau_obj"]["0.005"]
        for cond in ["A", "C"]:
            rs = [r for r in all_records if r["obj"] == obj and r["condition"] == cond]
            K = len(rs)
            tgt = np.array([r["targeting_dn"] for r in rs])
            gate3 = np.mean([r["gate_count"] >= 3 for r in rs])
            dF = np.array([r["min_dF"]["0.005"] for r in rs])
            sr3 = np.mean([r["success"]["delta5_N3"] for r in rs])
            cons = np.array([r["consistency_mean"] for r in rs])
            cons = cons[~np.isnan(cons)]
            cons_cm_new = float(np.mean(cons) * 100) if len(cons) else float("nan")
            cons_cm_old = OLD_CONSISTENCY_CM.get((obj, cond), float("nan"))
            L.append(f"| {obj} | {cond} | {K} | {sr3:.3f} | {gate3:.2f} | "
                     f"{quartiles(tgt * D_MAX)} | {quartiles(dF)} | {tau5*1000:.1f} | "
                     f"{cons_cm_new:.2f} | {cons_cm_old:.2f} |")
            regime[(obj, cond)] = (sr3, K, dF, tau5)
    L.append("")
    L.append("(targeting_dn: dn q25/50/75, x0.05m -> mm 환산 표기. consistency = 예측 contact와 "
             "자기 link FK 표면점 평균거리 -- 낮을수록 contact-action이 잘 align된 것. "
             "OLD 값은 scratch/feasibility/metrics_per_sample.json(K=32, 동일 T/top_k, checkpoints/dexter_repo/final) 재사용.)")
    L.append("")
    L.append("## regime 판정 (d=5mm, N=3 기준)")
    L.append("")
    L.append("| obj | cond | success rate | 판정 |")
    L.append("|---|---|---|---|")
    for (obj, cond), (sr, K, dF, tau) in regime.items():
        n = int(round(sr * K))
        if sr >= 1 / 8:
            verdict = "BoN-easy (>=1/8)"
        elif sr >= 1 / 32:
            verdict = "SMC 본무대 [1/32, 1/8)"
        else:
            q75 = np.percentile(dF, 75)
            if q75 >= 0.5 * tau:
                verdict = f"near-miss 증폭 대상 (성공 0, q75={q75*1000:.1f}mm vs tau={tau*1000:.1f}mm)"
            else:
                verdict = f"proposal twisting 후보 (성공 0, q75={q75*1000:.1f}mm << tau)"
        L.append(f"| {obj} | {cond} | {sr:.3f} ({n}/{K}) | {verdict} |")

    (OUT_DIR / "phase0b_metrics.md").write_text("\n".join(L) + "\n")
    print("wrote phase0b_metrics.md and phase0_distances.json")


if __name__ == "__main__":
    main()
