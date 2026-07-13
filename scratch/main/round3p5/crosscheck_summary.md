# Round 3.5 Phase 1 -- rule x threshold cross grid

_generated 2026-07-12 03:21:04_

Selection: pred-mask distance + column threshold. Evaluation: GT + tau_obj (frozen).
Data: round2 pools (5 pairs x 5 pools x 16 seeds), post-hoc only.

| threshold | rule | avg CSR (25 cells) | avg gap-recovery vs R0 |
|---|---|---|---|
| tau_obj | R0 | 0.282 | 0.000 |
| tau_obj | R3a | 0.352 | 0.148 |
| tau_obj | R3b | 0.352 | 0.148 |
| tau_obj | R3c | 0.350 | 0.138 |
| T1 | R0 | 0.282 | 0.000 |
| T1 | R3a | 0.290 | -0.012 |
| T1 | R3b | 0.290 | -0.012 |
| T1 | R3c | 0.290 | -0.012 |
| T2 | R0 | 0.282 | 0.000 |
| T2 | R3a | 0.275 | -0.052 |
| T2 | R3b | 0.275 | -0.052 |
| T2 | R3c | 0.275 | -0.052 |

**결론: 순서 의존성 없음.** T1 열에서도 R3a가 평균 CSR 최고(0.290, 동률 규칙: ['R3a', 'R3b', 'R3c']). round3의 [R3a 채택 -> T1 채택] 순서가 결론을 왜곡하지 않았다.
