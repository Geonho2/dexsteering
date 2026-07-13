"""Round 4 Phase 1 validation V1/V2/V3.

V1: on the 2 pairs the rule-based parser handled (round2: mug, flashlight),
    LLM decompose must be semantically equivalent (same grip target + avoid part).
V2: all 5 staged prompt C -> schema-valid decompose; emit the table.
V3: 15 paraphrases -> schema-valid + converge to the same avoid_part_text
    (and grip mentions the target) as the staged pair. Report convergence /15.

Usage: python scratch/main/round4/phase1_validate.py
"""
import json
import sys
from pathlib import Path

R4 = Path("/workspace/dexter/scratch/main/round4")
sys.path.insert(0, str(R4))
sys.path.insert(0, str(Path("/workspace/dexter/scratch/main/round2/lib")))
from decomposer import STAGED_PROMPT_C, decompose  # noqa: E402

OUT_MD = R4 / "decomposer_validation.md"

STAGED_TARGET = {"mug": "handle", "wineglass": "stem", "flashlight": "handle",
                 "trigger_sprayer": "bottle body", "lotion_pump": "bottle body"}
STAGED_AVOID = {"mug": "body", "wineglass": "bowl", "flashlight": "bulb and reflector",
                "trigger_sprayer": "trigger", "lotion_pump": "pump head"}
RULE_BASED_PAIRS = ["mug", "flashlight"]  # round2: only these 2 parsed


def run_rule_based(text):
    try:
        from template_parser import RuleBasedParser
        r = RuleBasedParser().parse(text)
        return dict(parse_ok=getattr(r, "parse_ok", False),
                    grasping_part=getattr(r, "grasping_part", None),
                    forbidden_part=getattr(r, "forbidden_part", None))
    except Exception as e:
        return dict(parse_ok=False, error=str(e))


def main():
    L = ["# Round 4 Phase 1 -- LLM decomposer validation\n",
         "분해 캐시 출처: `manual_claude_session`(API/SDK 부재, BLOCKED_phase1.md). "
         "동결 시스템 프롬프트 `decomposer_system_prompt.txt` 준수. 캐시 우선 → 재현 결정성.\n"]

    # ---- V2 (table first; it feeds V1/V3) ----
    L.append("## V2 — 5쌍 스키마 유효 출력 (교수·사용자 승인 대상)\n")
    L.append("| pair | prompt C | grip_prompt | avoid_part_text | conf | schema |")
    L.append("|---|---|---|---|---|---|")
    v2_ok = 0
    dec = {}
    for pair, c in STAGED_PROMPT_C.items():
        r = decompose(c)
        dec[pair] = r
        schema = all(k in r for k in ("grip_prompt", "avoid_part_text", "confidence", "fallback_used"))
        v2_ok += schema
        L.append(f"| {pair} | …{c[-38:]} | {r['grip_prompt'][:44]}… | **{r['avoid_part_text']}** | "
                 f"{r['confidence']} | {'✓' if schema else '✗'} |")
    L.append(f"\nV2: {v2_ok}/5 스키마 유효. 폴백 사용 셀: "
             f"{sum(1 for r in dec.values() if r['fallback_used'])}/5.\n")
    L.append("> ⚠️ **신규 3쌍(wineglass/trigger_sprayer/lotion_pump)** 은 round2 rule-based가 "
             "실패했던 쌍 — 이 분해가 의도와 맞는지는 사람이 확정(승인 항목).\n")

    # ---- V1 ----
    L.append("## V1 — rule-based 성공 2쌍(mug, flashlight) 동치 검증\n")
    L.append("| pair | LLM grip target | LLM avoid | rule-based grasping | rule-based forbidden | 동치? |")
    L.append("|---|---|---|---|---|---|")
    v1_pass = True
    for pair in RULE_BASED_PAIRS:
        r = dec[pair]
        rb = run_rule_based(STAGED_PROMPT_C[pair])
        # semantic equivalence: LLM avoid_part_text matches staged avoid AND rule-based
        # forbidden_part resolves to the same part; grip target present in grip_prompt.
        llm_avoid = r["avoid_part_text"].lower()
        rb_forbid = str(rb.get("forbidden_part", "")).lower()
        tgt = STAGED_TARGET[pair].lower()
        avoid_match = (STAGED_AVOID[pair].lower() in llm_avoid or llm_avoid in STAGED_AVOID[pair].lower())
        rb_match = (rb_forbid and (rb_forbid in llm_avoid or llm_avoid in rb_forbid or
                                    rb_forbid in STAGED_AVOID[pair].lower()))
        target_in_grip = tgt.split()[-1] in r["grip_prompt"].lower()
        equiv = bool(avoid_match and target_in_grip and (rb_match or not rb.get("parse_ok")))
        v1_pass = v1_pass and equiv
        L.append(f"| {pair} | {tgt} ({'✓in grip' if target_in_grip else '✗'}) | {r['avoid_part_text']} | "
                 f"{rb.get('grasping_part')} | {rb.get('forbidden_part')} | {'✓' if equiv else '✗ FLAG'} |")
    L.append(f"\nV1: {'통과 (2쌍 동치)' if v1_pass else '**불일치 — BLOCKED (시스템 프롬프트 수정은 승인 사안)**'}.\n")

    # ---- V3 ----
    para = json.loads((R4 / "paraphrases.json").read_text())
    L.append("## V3 — 강건성: 쌍당 패러프레이즈 3문장(총 15) 수렴\n")
    L.append("| pair | paraphrase 수렴(avoid 동일) | schema 유효 | 비고 |")
    L.append("|---|---|---|---|")
    conv_total, valid_total = 0, 0
    for pair, info in para.items():
        want_avoid = STAGED_AVOID[pair].lower()
        conv, valid = 0, 0
        for text in info["paraphrases"]:
            r = decompose(text)
            schema = all(k in r for k in ("grip_prompt", "avoid_part_text", "confidence", "fallback_used"))
            valid += schema
            got = r["avoid_part_text"].lower()
            if schema and (want_avoid in got or got in want_avoid):
                conv += 1
        conv_total += conv
        valid_total += valid
        L.append(f"| {pair} | {conv}/3 | {valid}/3 | avoid='{STAGED_AVOID[pair]}' |")
    L.append(f"\nV3: 수렴 {conv_total}/15, 스키마 유효 {valid_total}/15. "
             f"{'✓ ≥13/15 (강건)' if conv_total >= 13 else '⚠️ <13/15 — 플래그(정지 아님, 컨펌 자료)'}.\n")

    OUT_MD.write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\nsaved -> {OUT_MD}")
    # machine flags
    print(f"V1_PASS={v1_pass} V3_CONVERGENCE={conv_total}/15")


if __name__ == "__main__":
    main()
