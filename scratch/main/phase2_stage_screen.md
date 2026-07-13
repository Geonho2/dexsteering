# Phase 2 (M-2/M-3) — 신규 쌍 스크리닝 결과

Avoid = NOT Violation(승인된 재정의). tau_obj<2mm는 hard-case로 무대 판정과 무관하게 부적격.

| pair | tau_obj(mm) | hard_case | Success_A(/16) | Success_C_rate | AvoidRate_A | AvoidRate_C | 무대 판정 |
|---|---|---|---|---|---|---|---|
| teapot | 3.46 | False | 0/16 | 0.000 | 0.188 | 0.125 | FAIL |
| flashlight | 8.36 | False | 8/16 | 0.188 | 0.875 | 0.375 | PASS |
| hammer | 56.36 | False | 11/16 | 0.562 | 0.812 | 0.812 | FAIL |
| trigger_sprayer | 19.08 | False | 6/16 | 0.062 | 0.438 | 0.188 | PASS |
| cameras | 4.28 | False | 5/16 | 0.625 | 0.562 | 0.750 | FAIL |
| lotion_pump | 12.40 | False | 2/16 | 0.000 | 0.250 | 0.125 | PASS |

**무대 통과 신규 쌍 수: 3/6**

## M-3 무대 집계 (기존 wineglass 포함)

| pair | 출처 | tau_obj(mm) | Success_A | Success_C | 무대 판정 |
|---|---|---|---|---|---|
| wineglass | Phase 1-3 (32샘플 기존자산) | 2.51 | 4/32 (0.125) | 4/32 (0.125) | **PASS** |
| flashlight | Phase 2 (신규 K=16) | 8.36 | 8/16 (0.500) | 0.188 | **PASS** |
| trigger_sprayer | Phase 2 (신규 K=16) | 19.08 | 6/16 (0.375) | 0.062 | **PASS** |
| lotion_pump | Phase 2 (신규 K=16) | 12.40 | 2/16 (0.125) | 0.000 | **PASS** |
| teapot | Phase 2 | 3.46 | 0/16 | 0.000 | FAIL |
| hammer | Phase 2 | 56.36 | 11/16 | 0.562 | FAIL |
| cameras | Phase 2 | 4.28 | 5/16 | 0.625 | FAIL |
| mug | Phase 1-3 | 0.72 | 3/32 (0.094) | 0.000 | **hard-case (main table 부적격, 별도 표)** |

**무대 >= 3 (실제 4개: wineglass, flashlight, trigger_sprayer, lotion_pump) → 상위 4쌍으로 본 그리드 확정.** 카테고리 다양성: 유리잔(wineglass) / 손전등(flashlight, 도구) / 트리거 스프레이(trigger_sprayer, 메커니즘) / 로션펌프(lotion_pump, 메커니즘). teapot/hammer/cameras는 이번 라운드 본 그리드에서 제외(FAIL, 재검토 후보로 남김 — 영구 배제 아님). mug는 승인된 hard-case 트랙으로 별도 진행.

**Phase 3 최종 대상: {wineglass, flashlight, trigger_sprayer, lotion_pump} (main table) + {mug} (hard-case 표)**

## M-4 s_phi 마스크 IoU (요약, 상세는 `phase2_sphi_iou.md`)

| pair | P1 IoU | F IoU |
|---|---|---|
| mug | 0.900 | 0.986 |
| wineglass | 0.940 | 0.998 |
| flashlight | 0.991 | 0.994 |
| trigger_sprayer | 0.990 | 0.625 |
| lotion_pump | 0.990 | 0.968 |

전 쌍 IoU>=0.5 (플래그 없음) — s_phi grounding이 5쌍 모두에서 GT와 잘 정렬됨. oracle vs pred 마스크 격차가 main table 해석에 크게 영향 주지 않을 것으로 예상(재확인용, 결론은 Phase 4에서).
