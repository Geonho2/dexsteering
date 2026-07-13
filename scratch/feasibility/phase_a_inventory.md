# Phase A — 기존 자산 인벤토리 (2026-07-02)

대상: (knife S20001, mug S10001, wineglass C14001) × (프롬프트 A/C)의 기존
stochastic 샘플 산출물에서 아래 3종의 샘플 단위 데이터가 저장돼 있는지 점검.

| 산출물 | 조합 커버 | (1) 디코딩된 contact (link+xyz) | (2) action 벡터 | (3) seed / raw token | 비고 |
|---|---|---|---|---|---|
| `scratch/screening/smoke_abc/smoke_abc_results.json` | 3객체 × A/B/C, K=16, T=4.0/top_k=50 | ✗ (per-point 라벨 후 집계값만: FRC/leak/target rate) | ✗ | ✗ | 스모크 A/C 수치의 출처. 샘플 단위 데이터 미저장 |
| 이전 세션 scratchpad `results.json` (negation_probe, K=32) | knife/bottle/dispenser/sprayer × A/B/C — **mug/wineglass 없음** | ✗ (집계만) | ✗ | ✗ | CD/Con 포함 집계만. 대상 객체 3종과 불일치 (knife만 겹침) |
| `scratch/screening/phase1_2_ab_screen/phase1_ab_results.json` | 후보 4종 × A/B (C 없음) | ✗ (집계만) | ✗ | ✗ | 스크리닝용 |
| `scratch/screening/quant_negation_greedy/quant_negation_greedy.json` | mug/knife 전체 query × A/B/C, **greedy(T=0)** | ✗ (query별 FRC_token/FRC_grasp 지표만) | ✗ | ✗ | stochastic 샘플 아님 → BoN/SMC baseline으로 부적합 |
| `scratch/screening/viz/*.png`, viz HTML 로그 | 시각화 부산물 | ✗ | ✗ | ✗ | K_VIZ=8 시각화용, 데이터 미저장 |

## 판정

**세 항목 모두 저장된 산출물이 없음 → Phase B(재샘플링) 필요.**

- 기존 스크립트들은 `sample_actions(..., return_cot=True)`의 반환값
  (`actions`, `contacts`)을 지표 계산에 소비한 뒤 집계값만 JSON으로 저장했다.
- raw token sequence는 `sample_actions`가 아예 반환하지 않음
  (`_parse_generated`가 내부에서 소비). Phase B에서는
  `model._prefill` → `model._generate_tokens` → `model._parse_generated`를
  직접 호출해 `generated_ids`를 함께 저장한다.
- seed는 어떤 산출물에도 기록돼 있지 않음.

## 재사용 확정 코드 경로

| 기능 | 위치 |
|---|---|
| 모델 로드 (`load_model`), ECoT dummy contact, `build_batch`, `generate_chunked` | 이전 scratchpad `negation_probe.py` (`/tmp/claude-0/-workspace-dexter/e5903bef-.../scratchpad/`) — 살아있음 확인 |
| k-NN(k=5) part 라벨링 (`build_xyzc_label_index_knn`, `label_points_knn`), `contacts_to_points` | `scratch/screening/phase1_2_ab_screen/ab_screen.py` |
| 객체/프롬프트 정의 (A/C 원문) | `scratch/screening/smoke_abc/smoke_abc.py` `OBJECTS` |
| FK: `ShadowHandModel.__call__(hand_pose[B,28], ..., with_surface_points=True)` → `surface_points_per_link` (link별 world-frame 표면점) | `src/dexter/utils/shadowhand.py:188` |
| contact link 이름 (`rh_palm`, `rh_ffdistal`, … 21종) | `src/dexter/models/action_tokenizer.py:21` `CONTACT_JOINT_NAMES` |
| plotly HTML 시각화 골격 | `scratch/screening/viz/viz_html.py` |

action 벡터 = 28차원 (wrist translation 3 + axis-angle 3 + joint 22),
`ShadowHandModel`이 그대로 입력으로 받음 (이전 CD/Con 계산 경로에서 검증됨).
contact link 이름(`rh_*`) ↔ ShadowHand link 이름(`robot0:*_child` 등) 매핑은
Phase C에서 프로그램적으로 구성하고 문서화한다.
