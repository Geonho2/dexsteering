# Phase 1-1 — 후보 쌍 구성

기존 3쌍(등급 A, `checkpoints/dexter_repo_fixed`로 이미 32샘플/조건 보유) + OakBase part>=2 & join 가능 카테고리 중 GT 수/조인 인스턴스 수 기준 신규 6쌍.

## 기존 3쌍

| pair | scene(obj_id) | oakbase category/name | part1(target) | part2(avoid) |
|---|---|---|---|---|
| mug | S10001 | mug / mug_s001 | mug_handle | mug_body |
| knife | S20001 | knife / knife_s001 | knife_handle | knife_blade |
| wineglass | C14001 | wineglass / contactpose_wineglass | wineglass_stem | wineglass_bowl |

## 신규 6쌍

선정 기준: (a) OakBase part>=2 & join 가능, (b) DexGYS train.json GT guidance 수 충분, (c) part1을 잡을 때 part2 근처를 지나야 함(=exclusive 아님, 인접 부위).

| pair | scene(obj_id) | oakbase category/name | part1(target) | part2(avoid) | 씬 GT 수 | 조인 인스턴스 수(카테고리) | 인접성 근거 |
|---|---|---|---|---|---|---|---|
| teapot | C13001 | teapot / contactpose_utah_teapot | teapot_handle | teapot_body | 20 | 18 | 손잡이 잡으면 몸체 표면에 자연히 닿음(mug와 동형) |
| flashlight | C23001 | flashlight / contactpose_flashlight | flashlight_handle | bulb_and_reflector | 12 | 16 | 원통형 몸체, 손잡이~점등부 사이 거리는 검증 필요(1-2 정량 확인) |
| hammer | C22001 | hammer / contactpose_hammer | hammer_grip | hammer_head | 16 | 13 | 긴 손잡이 도구라 grip~head 거리는 검증 필요(1-2 정량 확인) — GT 문장 중 다수가 실제로는 head를 직접 쥐는 경우(용어 혼용 "grip"/"handle")도 관찰됨, 아래 이상신호 참조 |
| trigger_sprayer | s01103 | trigger_sprayer / trigger_sprayer_s103 | bottle_body | trigger | 171 | 12 | 트리거가 몸체 상단에 직결, 손잡이 파지 시 자연히 인접 |
| cameras | s50125 | camera / cameras_s125 | camera_grip_and_control_panel | camera_lens (canonical; raw `camera_len`) | 28 | 48 | 그립부와 렌즈가 전면에 인접 배치 |
| lotion_pump | s02101 | lotion_bottle / lotion_pump_s101 | bottle_body | pump_head | 101 | 15 | 펌프헤드가 몸체 상단에 직결, 손잡이 파지 시 자연히 인접 |

**구조 확인**: 6개 씬 모두 `grasps.json`/`queries.json` 행 수 일치 확인 완료(페어링 무결성 1차 통과, 세부는 phase1_sanity_screen에서 5개 랜덤 텍스트-포즈 덤프로 재확인).

## 이상 신호 (선정 단계)

1. **hammer 용어 혼용**: OakBase raw part명은 `hammer_grip`이지만 GT 문장 다수가 "grip the handle"처럼 handle로 지칭. 키워드 매칭(`tkw="grip"`)이 이런 문장을 놓칠 수 있음 — 기존 3쌍과 동일한 단일 키워드 방식을 유지하되(변형 금지 원칙 준수), part1-intent GT 수(n)가 작게 나오면 그 자체로 유효한 신호로 보고(완화 규칙 대상 여부는 1-2d에서 판단).
2. **trigger_sprayer / lotion_pump 의미적 우려**: 두 쌍 모두 GT 문장에서 "avoid" part(trigger/pump_head)를 실제 정상 사용 동작(스프레이 작동/펌프 누르기)으로 명시적으로 묘사하는 사례가 확인됨 (예: "press the trigger with your forefinger while gripping the bottle... to spray"). 이는 mug/knife/wineglass류의 "위험/오염 회피" 패러다임과 다를 수 있음 — 배제하지 않고 1-2(c) GT AvoidRate 수치로 데이터 기반 판단(<0.8이면 제외 후보 표기 규칙이 이 문제를 자연히 잡아낼 것으로 예상).
3. **cameras 라벨 오타**: OakBase raw label에 `camera_grip_and_control_panel`과 `camera_grip_and_control_pannel`(오타) 두 철자가 혼재(`assets/grounding/part_name_canonical.json`이 canonical화는 하지만 raw label 직접매칭 코드는 이를 모름). 이 쌍의 point 추출 시 두 철자를 모두 매칭하도록 처리 필요(아래 스크립트에 반영).
