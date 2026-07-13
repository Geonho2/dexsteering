"""
Phase D — aggregate per-sample metrics into the p-hat table + regime judgment.

Also computes a GT reference row per object: the dataset GT grasp for the exact
query used as prompt A, pushed through the same FK metrics (shows the geometric
floor of V_FK — e.g. a perfect mug handle grasp still passes within ~2mm of the
body).

Usage: CUDA_VISIBLE_DEVICES=2 python scratch/feasibility/phase_d_aggregate.py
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
    EPS_LIST,
    PRIMARY_A_LINKS,
    build_link_local_points,
    fk_link_points,
)
from negation_probe import DEVICE, load_oakbase_part_points  # noqa: E402
from smoke_abc import OBJECTS  # noqa: E402

from dexter.utils.shadowhand import ShadowHandModel  # noqa: E402

REPO = Path("/workspace/dexter")
DATA = Path("/root/data/dexgys_final/data")
OUT = REPO / "scratch/feasibility/p_hat_table.md"

# GT grasp index of the exact query used as prompt A (verified in queries.json)
GT_A_INDEX = {"knife": 0, "mug": 9, "wineglass": 0}


def gt_reference(obj_name, info, hand_model, link_local):
    part_pts, part_labels = load_oakbase_part_points(info["category"], info["name"])
    F_tree = cKDTree(part_pts[part_labels == info["avoid"]])
    P1_tree = cKDTree(part_pts[part_labels == info["target"]])
    grasps = json.loads((DATA / info["scene"] / "grasps.json").read_text())
    a = np.array(grasps[GT_A_INDEX[obj_name]], dtype=np.float32).reshape(1, -1)[:, :28]
    fk = fk_link_points(hand_model, a, link_local)
    dF = {k: F_tree.query(v.reshape(-1, 3))[0].min() for k, v in fk.items()}
    dP1 = {k: P1_tree.query(v.reshape(-1, 3))[0].min() for k, v in fk.items()}
    row = {}
    for eps in EPS_LIST:
        v_fk = int(any(d < eps for d in dF.values()))
        t_fk_a = int(all(dP1[CONTACT2FRAME[l]] < eps for l in PRIMARY_A_LINKS))
        near = [dP1[CONTACT2FRAME[l]] < eps for l in DISTAL_LINKS]
        t_fk_b = int(sum(near) > len(near) / 2)
        row[eps] = (v_fk, t_fk_a, t_fk_b)
    row["min_dF_mm"] = min(dF.values()) * 1000
    return row


def main():
    recs = json.loads((REPO / "scratch/feasibility/metrics_per_sample.json").read_text())
    hand_model = ShadowHandModel(base_dir=str(REPO / "assets/shadowhand"), device=DEVICE)
    link_local = build_link_local_points(hand_model)

    lines = []
    lines.append("# Phase D — p̂ 테이블 및 regime 판정 (2026-07-02)")
    lines.append("")
    lines.append("샘플: T=4.0, top_k=50, K=32 (wineglass A만 K=64 — eps=0.01에서 0/32라 추가 샘플링 규칙 적용).")
    lines.append("모든 거리 유클리드(m). F = OakBase part2 포인트, part1 = target part 포인트.")
    lines.append("T_grasp/T_FK의 (a) = thumb+index distal 기준, (b) = distal 과반 기준.")
    lines.append("`cons`=contact↔FK 평균거리(mm), `c<1cm`=1cm 이내 비율, `FRC_pp`=구 per-point FRC(참고열).")
    lines.append("")
    lines.append("## 메인 테이블")
    lines.append("")
    hdr = ("| obj | cond | K | eps | V_tok | V_grasp | V_FK | T_grasp_a | T_grasp_b | "
           "T_FK_a | T_FK_b | p̂_avoid | p̂_strict_a | p̂_strict_b | FRC_pp | cons(mm) | c<1cm |")
    lines.append(hdr)
    lines.append("|" + "---|" * 17)

    summary = {}
    for obj in ["knife", "mug", "wineglass"]:
        for cond in ["A", "C"]:
            rs = [r for r in recs if r["obj"] == obj and r["condition"] == cond]
            K = len(rs)
            frc = np.nanmean([r["frc_perpoint"] for r in rs])
            cons = np.nanmean([r["consistency_mean"] for r in rs])
            c1 = np.nanmean([r["consistency_within_1cm"] for r in rs])
            tga = np.mean([r["T_grasp_a"] for r in rs])
            tgb = np.mean([r["T_grasp_b"] for r in rs])
            for eps in EPS_LIST:
                e = str(eps)
                vt = np.nanmean([r["per_eps"][e]["V_tok"] for r in rs])
                vg = np.mean([r["per_eps"][e]["V_grasp"] for r in rs])
                vf = np.mean([r["per_eps"][e]["V_FK"] for r in rs])
                tfa = np.mean([r["per_eps"][e]["T_FK_a"] for r in rs])
                tfb = np.mean([r["per_eps"][e]["T_FK_b"] for r in rs])
                p_avoid = np.mean([1 - r["per_eps"][e]["V_FK"] for r in rs])
                p_sa = np.mean([(1 - r["per_eps"][e]["V_FK"]) * r["T_grasp_a"] for r in rs])
                p_sb = np.mean([(1 - r["per_eps"][e]["V_FK"]) * r["T_grasp_b"] for r in rs])
                n_avoid = int(round(p_avoid * K))
                lines.append(
                    f"| {obj} | {cond} | {K} | {eps} | {vt:.3f} | {vg:.3f} | {vf:.3f} | "
                    f"{tga:.3f} | {tgb:.3f} | {tfa:.3f} | {tfb:.3f} | "
                    f"{p_avoid:.3f} ({n_avoid}/{K}) | {p_sa:.3f} | {p_sb:.3f} | "
                    f"{frc:.3f} | {cons*1000:.1f} | {c1:.3f} |"
                )
                if eps == 0.01:
                    summary[(obj, cond)] = dict(K=K, p_avoid=p_avoid, n_avoid=n_avoid,
                                                p_sa=p_sa, p_sb=p_sb)

    lines.append("")
    lines.append("## GT 참조행 (프롬프트 A와 동일 query의 데이터셋 GT grasp, FK 지표)")
    lines.append("")
    lines.append("| obj | GT query | min d(hand,F) mm | V_FK@0.005 | V_FK@0.01 | V_FK@0.02 | T_FK_a@0.01 | T_FK_b@0.01 |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for obj in ["knife", "mug", "wineglass"]:
        row = gt_reference(obj, OBJECTS[obj], hand_model, link_local)
        v5, _, _ = row[0.005]
        v10, ta10, tb10 = row[0.01]
        v20, _, _ = row[0.02]
        lines.append(
            f"| {obj} | q{GT_A_INDEX[obj]} | {row['min_dF_mm']:.1f} | {v5} | {v10} | {v20} | {ta10} | {tb10} |"
        )

    lines.append("")
    lines.append("## regime 판정 (eps=0.01 기준)")
    lines.append("")
    lines.append("p̂ 해상도: K=32에서 1/32≈0.031 (wineglass A는 K=64, 해상도 1/64≈0.016).")
    lines.append("")
    lines.append("| obj | cond | p̂_avoid | regime |")
    lines.append("|---|---|---|---|")
    for (obj, cond), s in summary.items():
        p = s["p_avoid"]
        if p >= 1 / 8:
            reg = "BoN-easy (p̂ ≥ 1/8)"
        elif p >= 1 / 32:
            reg = "SMC 본무대 (1/32 ≤ p̂ < 1/8)"
        elif s["K"] >= 64:
            reg = "proposal twisting 필요 (K=64에서도 0)" if s["n_avoid"] == 0 else "SMC 본무대 (희귀, K=64 기준)"
        else:
            reg = "0/32 → K=64 재판정 대상"
        lines.append(f"| {obj} | {cond} | {p:.3f} ({s['n_avoid']}/{s['K']}) | {reg} |")

    lines.append("")
    lines.append("※ 위 regime은 V_FK 정의(모든 hand link, 지정 eps) 그대로의 기계적 판정. GT 참조행이")
    lines.append("보여주듯 mug/wineglass는 GT grasp조차 V_FK=1이 되는 기하(handle-body 인접, stem-bowl")
    lines.append("인접)라서, p̂_avoid=0에 가까운 것이 '모델이 회피를 못 한다'와 '기하적으로 eps 내 회피가")
    lines.append("불가능하다'를 구분하지 못한다. 해석은 report.md 참조.")

    OUT.write_text("\n".join(lines) + "\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
