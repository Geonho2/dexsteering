# Phase 0 — 3번째 negation 테스트 객체 후보 shortlist

방법: dexgys train/test에서 OakBase join 가능한 scene을 카테고리별로 모으고,
카테고리당 plausible (target/avoid) part name pair를 정해 모든 join-verified
인스턴스에 대해 기하 지표를 계산.

- `centroid_to_avoid` = target part 정점 centroid → avoid part 표면 최근접점 거리
  (object 전체 bbox diagonal로 정규화). 작을수록 "target 중심을 잡으면 자연히
  avoid에 가깝다" = 충돌 가능성 높음.
- `min_gap` = target/avoid part 표면 최소 점간 거리(정규화). ~0이면 두 part가
  실제로 이어진 한 표면(seam)이고, 크면 기계적으로 분리된 부품.

## 보정(calibration) — 1차 실험에서 실제 GPU로 확인된 4개 객체

| 객체 | centroid_to_avoid | min_gap | 실측 결과(1차 probe) |
|---|---|---|---|
| knife handle/blade | 0.269 | 0.0010 | anti-correlate, violation 21.9% (positive) |
| cylinder_bottle body/cap | 0.471 | 0.0005 | ignore, violation 0% |
| trigger_sprayer trigger/nozzle (A01001) | 0.287 | **0.0072** | ignore, violation 0~3% |
| trigger_sprayer trigger/nozzle (O01000) | 0.274 | **0.0084** | ignore, violation 0% |

knife만 `min_gap`이 진짜 0에 가깝다(연속된 한 표면) — trigger/nozzle은 `min_gap`이
한 자릿수 위 높다(기계적으로 분리된 부품이라 실제 거리가 있음). 즉 **min_gap≈0(연속
표면) + centroid_to_avoid가 knife 이하**인 조합이 "충돌 가능성 있는" 신호로 보임.

## 신규 후보 (mug는 이미 거의 확정이라 제외, 참고용으로만 계산)

| 순위 | 카테고리 | target/avoid | n | centroid_to_avoid | min_gap | A/B 문장 데이터 상태 | 비고 |
|---|---|---|---|---|---|---|---|
| (ref) | mug | mug_handle / mug_body | 165 | 0.106 | 0.0004 | 둘 다 풍부 | 이미 거의 확정 |
| 1 | **wineglass** | wineglass_stem / wineglass_bowl | 22 | 0.185 | 0.0009 | **A,B 둘 다 실제 문장 존재** (24개 query 중 stem-only 다수, bowl-only 다수) | 위생/파손 회피 시나리오, 최우선 추천 |
| 2 | **mouse** | mouse_body / mouse_control_buttons | 5 | 0.254 | 0.0008 | **A,B 둘 다 실제 문장 존재** | 클릭 회피 시나리오 매우 자연스러움. n=5로 작음 |
| 3 | teapot | teapot_handle / teapot_lid | 22 | 0.258 | 0.0599 | A(handle-only)는 깨끗, B(lid-only)는 없음(body와 항상 같이 등장) | min_gap이 다른 후보보다 큼(0.06, knife의 60배) — lid가 손잡이와 실제로는 좀 떨어진 연속면일 가능성 |
| 4 | power_drill | drill_grip / drill_trigger | 8 | 0.207 | 0.0016 | A(grip-only) 깨끗, B는 없음(substitution 필요) | "전동공구 트리거 회피"는 의미상 가장 강력(안전), n=8로 작음 |
| 5 | camera | camera_grip_and_control_panel / camera_len | 21 | 0.270 | 0.1306 | 둘 다 항상 혼합 문장, 순수 문장 없음 | min_gap도 큼(렌즈가 그립과 실제로 떨어져 있음) — 후순위 |
| 6 | game_controller | controller_handles / controller_pannel | 14 | 0.054 | 0.0007 | 데이터상 반대(panel이 주 grip, handle이 보조) + "handle 피하기"는 현실적 의미 약함 | 기하 신호는 최고지만 **semantic 구조가 안 맞아 제외** |

**Phase 1 GPU 스크리닝 대상**: wineglass, mouse, teapot, power_drill (4개).
camera/game_controller는 위 이유로 1차 GPU 스크리닝에서 제외(기하/의미 약함).
