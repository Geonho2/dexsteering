"""Round 4 Phase 2 -- setting freeze. Emits frozen_settings.json + FROZEN.md.
Includes an automatic 'object-specific constant = 0' check (no staged object
name appears as a key in any constant).

Usage: python scratch/main/round4/phase2_freeze.py
"""
import json
from pathlib import Path

R4 = Path("/workspace/dexter/scratch/main/round4")
OBJ_NAMES = ["mug", "wineglass", "flashlight", "trigger_sprayer", "lotion_pump",
             "bottle", "pump", "sprayer", "handle", "stem", "bowl", "trigger", "bulb"]

FROZEN = {
    "pipeline": [
        "LLM decompose (cache-first decomposer.py; rule-based -> hard fallback)",
        "proposal p_theta(.|A): grip_prompt as prompt, k=16, T=4.0, top_k=50",
        "R3a selection: gate(n_gate>=3) -> clean(min_dF_pred >= T1) -> argmax Q1",
        "scoring: GT + tau_obj (frozen); CSR|SimSuccess|AvoidRate|FCR; GT row; mug hard-case separate",
    ],
    "constants": {
        # name: [value, source_round, gt_free]
        "K_particles": [16, "round1", True],
        "temperature": [4.0, "round1", True],
        "top_k": [50, "round1", True],
        "eps_tok_mm": [10.0, "round2", True],
        "T1_threshold_mm": [10.0, "round3.5", True],
        "N_gate_thresh": [3, "round1", True],
        "intent_P1_thresh_mm": [10.0, "round1", False],
        "C_A_contact_mm": [5.0, "round1", False],
        "F_delta_delta_mm": [5.0, "round1", False],
        "tau_obj_rule": ["n>=5:25th pct; 2<=n<5:min; n<2:10mm", "round1", False],
        "avoid_def": ["NOT Violation (tau_obj continuous)", "round1", False],
        "selection_rule": ["R3a: gate->clean(T1)->max Q1", "round3", True],
        "selection_threshold": ["T1 fixed 10mm (GT-free, pred F_delta)", "round3.5", True],
        "Q1_cfg": ["DEFAULT_Q1_CFG lambda_torque=10,m=8,mu=1,thres_contact=10mm,thres_pen=5mm", "round3", True],
        "pen_thresh_isaac": [0.001, "round1", False],
        "ESS_resample_thresh": ["k/2", "round1", True],
        "s_phi_pred_thresh": [0.5, "round1", True],
        "decomposer_model_target": ["claude-opus-4-8, temperature=0", "round4", True],
    },
    "oracle_variant": "selection uses GT avoid mask instead of s_phi pred (upper bound, starred); main table = pred",
    "eval_rows": ["GT", "Base(A)", "Base(C)", "BoN-C(R3a+T1)", "BoN-A(R3a+T1) [ours]",
                  "BoN-A(oracle mask) [*]", "oracle-selection upper [headroom]"],
    "object_specific_constants": 0,
}


def main():
    # object-specific-constant check: no staged object name is a key in constants
    offenders = [k for k in FROZEN["constants"] if any(o in k.lower() for o in ["mug", "wineglass", "flashlight", "trigger_sprayer", "lotion_pump"])]
    FROZEN["object_specific_constant_check"] = dict(offenders=offenders, passed=(len(offenders) == 0))

    (R4 / "frozen_settings.json").write_text(json.dumps(FROZEN, indent=2))

    L = ["# FROZEN — Round 4 세팅 동결 선언\n",
         "> R5 이후 무인 실행과 교수 컨펌의 기준. 아래 파이프라인/상수는 **변경 금지**. "
         "물체별 상수 0개(물체 적응은 s_phi 기하의 고정 함수로만).\n",
         "## 파이프라인 (headline)\n"]
    for i, s in enumerate(FROZEN["pipeline"], 1):
        L.append(f"{i}. {s}")
    L.append("\n## 동결 상수 전수\n")
    L.append("| 상수 | 값 | 출처 라운드 | GT-free |")
    L.append("|---|---|---|---|")
    for k, (v, src, gf) in FROZEN["constants"].items():
        L.append(f"| `{k}` | {v} | {src} | {'✓' if gf else '✗ (채점용 GT, leak 아님)'} |")
    L.append(f"\n## 물체별 상수 0개 자동 검사\n")
    L.append(f"- 상수 키에 무대 물체명이 등장하는지 검사 → offenders={FROZEN['object_specific_constant_check']['offenders']} "
             f"→ **{'PASS' if FROZEN['object_specific_constant_check']['passed'] else 'FAIL'}**.")
    L.append(f"- GT-free 아님으로 표시된 상수는 전부 **채점(평가) 전용**이며 inference 선택 단계엔 개입하지 않음"
             f"(선택은 T1=10mm + s_phi pred, GT-free).\n")
    L.append("## oracle 변형\n")
    L.append(f"- {FROZEN['oracle_variant']}\n")
    L.append("## main table 행\n")
    for r in FROZEN["eval_rows"]:
        L.append(f"- {r}")
    (R4 / "FROZEN.md").write_text("\n".join(L) + "\n")
    print(f"object-specific-constant check: {'PASS' if FROZEN['object_specific_constant_check']['passed'] else 'FAIL'}")
    print(f"saved -> frozen_settings.json, FROZEN.md")


if __name__ == "__main__":
    main()
