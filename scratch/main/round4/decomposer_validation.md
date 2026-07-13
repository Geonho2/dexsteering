# Round 4 Phase 1 -- LLM decomposer validation

분해 캐시 출처: `manual_claude_session`(API/SDK 부재, BLOCKED_phase1.md). 동결 시스템 프롬프트 `decomposer_system_prompt.txt` 준수. 캐시 우선 → 재현 결정성.

## V2 — 5쌍 스키마 유효 출력 (교수·사용자 승인 대상)

| pair | prompt C | grip_prompt | avoid_part_text | conf | schema |
|---|---|---|---|---|---|
| mug | … efficiently. Avoid touching the body. | To use a mug, grip the handle with three fin… | **body** | 0.97 | ✓ |
| wineglass | …tem securely. Avoid touching the bowl. | To grasp a wineglass, use three fingers to h… | **bowl** | 0.97 | ✓ |
| flashlight | …Avoid touching the bulb and reflector. | To use a flashlight, grip the handle with fo… | **bulb and reflector** | 0.96 | ✓ |
| trigger_sprayer | …cure hold. Avoid touching the trigger. | To use a trigger sprayer, grip the bottle bo… | **trigger** | 0.96 | ✓ |
| lotion_pump | …re hold. Avoid touching the pump head. | To use a lotion pump, grip the bottle body w… | **pump head** | 0.96 | ✓ |

V2: 5/5 스키마 유효. 폴백 사용 셀: 0/5.

> ⚠️ **신규 3쌍(wineglass/trigger_sprayer/lotion_pump)** 은 round2 rule-based가 실패했던 쌍 — 이 분해가 의도와 맞는지는 사람이 확정(승인 항목).

## V1 — rule-based 성공 2쌍(mug, flashlight) 동치 검증

| pair | LLM grip target | LLM avoid | rule-based grasping | rule-based forbidden | 동치? |
|---|---|---|---|---|---|
| mug | handle (✓in grip) | body | handle | body | ✓ |
| flashlight | handle (✓in grip) | bulb and reflector | handle | bulb | ✓ |

V1: 통과 (2쌍 동치).

## V3 — 강건성: 쌍당 패러프레이즈 3문장(총 15) 수렴

| pair | paraphrase 수렴(avoid 동일) | schema 유효 | 비고 |
|---|---|---|---|
| mug | 3/3 | 3/3 | avoid='body' |
| wineglass | 3/3 | 3/3 | avoid='bowl' |
| flashlight | 3/3 | 3/3 | avoid='bulb and reflector' |
| trigger_sprayer | 3/3 | 3/3 | avoid='trigger' |
| lotion_pump | 3/3 | 3/3 | avoid='pump head' |

V3: 수렴 15/15, 스키마 유효 15/15. ✓ ≥13/15 (강건).

