# DexGYSNet 전체 부정 표현(negation) census & 데이터셋 카테고리 정리 (2026-06-26)

> 선행 문서: [oakbase-negation-steering.md](oakbase-negation-steering.md),
> [base-negation-probe.md](base-negation-probe.md) (4개 객체 샘플 probe). 이 문서는 그
> motivation을 **샘플이 아니라 DexGYSNet 전체(49,433개 guidance 전부)**로 검증한 결과다.
> read-only 데이터 분석, 모델 inference 없음.

## 0. 코퍼스 정의 — `train.json`+`test.json` = 전체 텍스트 corpus임을 먼저 확인

`/root/data/dexgys_final/data/{scene}/queries.json`이 scene별 원본 guidance 후보
리스트이고, `train.json`/`test.json`의 `guidance` 필드는 그 중 하나가 선택된 결과로
보였다. 전체를 다 봐야 하므로 둘이 정확히 같은 집합인지 먼저 확인:

- 전체 scene 수: 1649 (전부 `queries.json` 보유, 누락 0)
- `sum(len(q['queries']) for q in queries.json, 모든 scene)` = **49,433**
- `len(train.json) + len(test.json)` = 39,462 + 9,971 = **49,433** (정확히 일치)
- A01001 sanity check: `queries.json`의 22개 문장이 train+test 합쳐 22개 항목과
  **텍스트 그대로 1:1 대응**(순서도 보존, action_id로 그룹화됨만 다름).

→ **`train.json`+`test.json`의 `guidance` 필드 49,433개가 DexGYSNet의 자연어 텍스트
전체**다. scene 트리 안에는 텍스트를 담은 파일이 `queries.json` 외에 없음
(`grasps.json`=숫자, `xyzc.npy`=포인트클라우드, `contact_points_info.json`=contact
좌표, `urdf`=핸드 모델). 즉 아래 census는 표본이 아니라 **데이터셋 전체에 대한
exhaustive 결과**다.

## 1. 부정 표현(negation) census — 결과

### 1.1 광범위 스윕 (avoid/without/never/not/n't/cannot/... 전부)

정규식: `avoid|without|never|don't|do not|doesn't|does not|didn't|cannot|can't|
won't|wouldn't|shouldn't|should not|must not|mustn't|refrain|prevent|no(t)?|n't`
(단어 경계 기준, 대소문자 무시) — 49,433개 guidance 전부에 적용.

| | 개수 | 비율 |
|---|---|---|
| **매칭된 occurrence** | **26** / 49,433 | **0.053%** |
| 매칭된 unique 문장 | 26 / 26,138 unique | 0.099% |

추가로 다음 패턴도 0건 확인(완전히 부재): `except`, `excluding`, `instead of`,
`rather than`, `leave ... alone`, `keep ... clear`, `steer clear`, `untouched`,
`hands off`, `skip`, `ignore`, `bypass`, `exclude`, `omit`, `out of contact`,
`stay clear`, 그리고 모든 `n't` 축약형(don't/doesn't/can't/won't/shouldn't 등) —
**단 한 번도 등장하지 않는다.** 26건 전부 `avoid`/`without`/`not`/`prevent` 네 단어
중 하나로만 구성됨.

### 1.2 26건 전체 — outcome-avoidance vs part-avoidance 수동 분류

26건을 전부 읽고 분류했다(기계적 패턴 매칭이 아니라 의미 확인):

| obj_id (category) | 문장 | 분류 |
|---|---|---|
| C90001 (apple) | "...grip it securely and **avoid dropping** it." | outcome (낙하) |
| a40131 (eyeglasses) | "...firm grip to **prevent dropping**." | outcome (낙하) |
| a40151 (eyeglasses) | "...to **avoid damage**." | outcome (손상, part 미지정) |
| s10134 (mug) | "...to **avoid spilling** its contents." | outcome (흘림) |
| s10161 (mug) | "...to **avoid spills** or dropping." | outcome (흘림/낙하) |
| s10153 (mug) | "...lift it **without squeezing too hard**." | outcome (과도한 힘) |
| s10176 (mug) | "...to **prevent spills**." | outcome (흘림) |
| s10244 (mug) | "...to lift it up **without dropping** it." | outcome (낙하) |
| s10123 (mug) | "...**without applying excessive force**." | outcome (과도한 힘) |
| s10219 (mug) | "...securely to **avoid spills**." | outcome (흘림) |
| a29246 (pen) | "...securely and **avoid dropping** it." | outcome (낙하) |
| a29218 (pen) | "...securely and **prevent dropping**." | outcome (낙하) |
| C28001 (lightbulb) | "...to **avoid damage**." | outcome (손상, part 미지정) |
| o28107 (lightbulb) | "...securely and **avoid dropping** it." | outcome (낙하) |
| s10221 (mug) | "...securely **without dropping**." | outcome (낙하) |
| s10166 (mug) | "...securely grasping the handle **without spilling**." | outcome (흘림) |
| o13115 (teapot) | "...securely to **avoid spills**." | outcome (흘림) |
| a40111 (eyeglasses) | "...grasp the frames...to **avoid smudging the lenses**." | outcome+part 언급 (lenses) |
| a40142 (eyeglasses) | "...**avoid putting pressure on the lenses**." | outcome+part 언급 (lenses) |
| S20001 (knife) | "...ensure the blade **is not pointed** towards the recipient." | 방향/orientation 제약 (contact 아님) |
| s20176 (knife) | "...grasping it with 3 fingers **on the blade** to **avoid injury**." | **역설적**: blade를 실제로 잡으라는 지시 + outcome 핑계 |
| **o42117 (binoculars)** | "...**avoid touching the objective lens**." | **part-avoidance (깨끗한 사례)** |
| **s12184 (bowl)** | "...grip the sides firmly **without touching the contents**." | **part-avoidance (깨끗한 사례)** |
| **o23101 (flashlight)** | "...grasp the handle...and **avoid touching the bulb and reflector**." | **part-avoidance (깨끗한 사례)** |
| **s20231 (knife)** | "...gripping its handle with 5 fingers **to avoid the blade**." | **part-avoidance (깨끗한 사례)** |
| **s10169 (mug)** | "...grasp the body **without the handle**." | **part-avoidance (깨끗한 사례, "X without Y" 정형 패턴)** |

### 1.3 핵심 수치 — "X는 잡되 Y는 잡지 마라" 패턴

| 범주 | 개수 / 49,433 | 비율 |
|---|---|---|
| 전체 negation 키워드 occurrence | 26 | 0.053% |
| 그 중 outcome-avoidance(낙하/흘림/손상/과도한 힘, part 비지정) | 19 | 0.038% |
| 그 중 part 언급은 있으나 outcome 프레이밍(lenses) | 2 | 0.004% |
| 방향/orientation 제약(blade 방향) | 1 | 0.002% |
| **역설적 사례**(피하라면서 실제로는 해당 part를 잡으라고 지시) | 1 | 0.002% |
| **진짜 part-avoidance("grasp X, avoid/without touching Y")** | **5** | **0.010%** |

→ **49,433개 guidance 중 진짜로 "어떤 part는 잡되, 다른 part는 피하라"는 compositional
negative 지시는 단 5건(0.01%), 5개 카테고리(binoculars, bowl, flashlight, knife,
mug)에 1건씩만 존재**한다. 정형화된 부정 표현("do not touch", "never touch", "must
not", 모든 `n't` 축약형, "except", "instead of")은 데이터셋 전체에 **단 한 번도**
등장하지 않는다. 나머지 negation 키워드 21건은 거의 전부 "안전하게 옮겨라/흘리지
마라/힘주지 마라" 같은 **결과(outcome) 회피**이고, part 식별/회피와는 무관하다.

**부가 발견**: s20176(knife)은 negation 키워드(avoid)가 있음에도 의미상 정반대다 —
"blade를 3손가락으로 잡아서 injury를 피하라"는, 오히려 **forbidden part를 직접
접촉하라는 positive 지시**다. 단순 키워드 카운트로 "negation 데이터가 있다"고 주장하면
이런 거짓양성을 포함하게 된다는 뜻이고, 수동 검증 없이는 5건이 아니라 26건으로
과대평가될 위험이 있다.

이 결과는 [base-negation-probe.md](base-negation-probe.md)에서 발견한 "knife
handle/blade negation에 모델이 anti-correlate로 반응한다"는 failure mode의 데이터적
근거를 정량적으로 뒷받침한다: 학습 데이터에 part-avoidance 패턴이 거의 없으므로(knife
카테고리 287개 scene 중 이런 문장은 1개뿐), 모델이 이를 일반화할 신호 자체가 거의
없다.

## 2. DexGYSNet 카테고리 전체 (cate_id 기준, train+test 전체)

전체 33개 카테고리, 1649개 scene(=object instance), 49,433개 guidance(=grasp) entry.

| category (cate_id) | scenes | train | test | total | %total |
|---|---|---|---|---|---|
| mug | 167 | 22,094 | 5,762 | **27,856** | **56.36%** |
| cylinder_bottle | 524 | 6,269 | 1,634 | 7,903 | 15.99% |
| knife | 287 | 3,219 | 778 | 3,997 | 8.09% |
| bottle | 52 | 2,038 | 434 | 2,472 | 5.00% |
| cameras | 59 | 1,209 | 290 | 1,499 | 3.03% |
| lotion_pump | 20 | 645 | 202 | 847 | 1.71% |
| trigger_sprayer | 14 | 639 | 37 | 676 | 1.37% |
| eyeglasses | 105 | 539 | 148 | 687 | 1.39% |
| pen | 66 | 512 | 137 | 649 | 1.31% |
| bowl | 95 | 790 | 187 | 977 | 1.98% |
| headphones | 47 | 399 | 86 | 485 | 0.98% |
| binoculars | 33 | 199 | 52 | 251 | 0.51% |
| wineglass | 22 | 149 | 34 | 183 | 0.37% |
| teapot | 22 | 124 | 23 | 147 | 0.30% |
| gamecontroller | 14 | 84 | 22 | 106 | 0.21% |
| cup | 18 | 83 | 17 | 100 | 0.20% |
| hammer | 16 | 67 | 18 | 85 | 0.17% |
| flashlight | 19 | 74 | 6 | 80 | 0.16% |
| phone | 10 | 57 | 20 | 77 | 0.16% |
| screwdriver | 8 | 42 | 4 | 46 | 0.09% |
| squeezable | 6 | 43 | 10 | 53 | 0.11% |
| lightbulb | 10 | 43 | 18 | 61 | 0.12% |
| fryingpan | 7 | 38 | 5 | 43 | 0.09% |
| power_drill | 8 | 16 | 19 | 35 | 0.07% |
| toothbrush | 6 | 30 | 4 | 34 | 0.07% |
| mouse | 5 | 19 | 1 | 20 | 0.04% |
| pincer | 2 | 8 | 10 | 18 | 0.04% |
| scissors | 2 | 8 | 8 | 16 | 0.03% |
| stapler | 1 | 7 | 1 | 8 | 0.02% |
| apple | 1 | 6 | 1 | 7 | 0.01% |
| banana | 1 | 6 | 1 | 7 | 0.01% |
| donut | 1 | 6 | 1 | 7 | 0.01% |
| wrench | 1 | 0 | 1 | 1 | 0.00% |
| **TOTAL** | **1649** | **39,462** | **9,971** | **49,433** | 100% |

**분포가 극단적으로 long-tail이다**: mug+cylinder_bottle+knife 단 3개 카테고리가
guidance entry의 **80.4%**(39,756/49,433)를 차지한다. 반대로 apple/banana/donut/
stapler/wrench는 각 1개 scene, 7~8개 entry뿐이다. negation census(섹션 1)의 5개
clean part-avoidance 사례가 하필 binoculars/bowl/flashlight/knife/mug인 것도 이
long-tail과 무관하지 않다 — knife(287 scene)·mug(167 scene)처럼 절대 모수가 큰
카테고리에서조차 negation 사례가 각 1건뿐이라는 게 핵심.

## 3. OakBase 카테고리 전체 (`/root/data/OakInk/OakBase/`)

29개 카테고리, 총 1,784개 object instance(하위 폴더 수 기준).

| category | instances | category | instances |
|---|---|---|---|
| cylinder_bottle | 551 | game_controller | 16 |
| knife | 287 | hammer | 16 |
| mug | 168 | trigger_sprayer | 14 |
| eyeglasses | 105 | lightbulb | 10 |
| can | 102 | mouse | 9 |
| bowl | 101 | power_drill | 9 |
| marker | 66 | screwdriver | 8 |
| camera | 59 | frying_pan | 7 |
| bottle | 57 | toothbrush | 6 |
| headphones | 49 | squeeze_tube | 4 |
| binoculars | 33 | pincer | 2 |
| teapot | 22 | scissor | 2 |
| wineglass | 22 | wrench | 1 |
| cup | 20 | | |
| flashlight | 19 | | |
| lotion_bottle | 19 | **TOTAL** | **1,784** |

표기 차이 매핑(DexGYSNet `cate_id` → OakBase 카테고리명): `cameras→camera`,
`fryingpan→frying_pan`, `gamecontroller→game_controller`, `lotion_pump→lotion_bottle`,
`squeezable→squeeze_tube`, `scissors→scissor`, **`pen→marker`**(신규 확인 — 개수가
정확히 66=66으로 일치해 확정). 나머지는 동일 표기.

이 매핑을 적용하면 OakBase per-category 개수가 DexGYSNet scene 수와 거의 1:1로
대응한다(예: knife 287=287, eyeglasses 105=105, binoculars 33=33, teapot/wineglass
22=22 등 정확히 일치) — **OakBase가 DexGYSNet object asset의 원천 라이브러리임을
강하게 시사**한다. `can`(102)·`marker`의 일부(마커류 중 pen 매핑분 제외 나머지는
없음, 66개 전부 pen에 대응)는 OakBase에는 있지만 DexGYSNet에서 전혀 쓰이지 않는
카테고리다.

## 4. OakBase ↔ DexGYSNet join coverage — 재측정 (이전 추정치 교정)

> [oakbase-negation-steering.md](oakbase-negation-steering.md) §"Next Steps"의
> "1. 커버리지 측정: 아직 안 함" 항목을 해결. 같은 문서의 [base-negation-probe.md](base-negation-probe.md)
> 에 적힌 잠정치(train 92.9%, test 92.0%)는 **표기 차이 매핑(camera/fryingpan/
> gamecontroller/lotion_pump/squeezable/scissors/pen) 없이 cate_id를 그대로
> 비교한 과소측정이었다.** 매핑을 적용해 재측정한 정확한 결과:

| split | scenes | join 성공 | 비율 |
|---|---|---|---|
| train | 1327 | 1305 | **98.3%** |
| test | 326 | 319 | **97.9%** |
| 합계 | 1653* | 1624 | **98.2%** |

(*scene 수가 1.1절의 unique 1649와 다른 건 동일 obj_id가 train/test 양쪽에 split되어
나뉜 경우가 있어서 — `obj_id` 자체는 1649개 unique지만 train-only/test-only 집합
크기 합은 1653.)

실패 원인 분해:
- **카테고리가 OakBase 29개에 없음** (`apple`(2), `banana`(2), `donut`(2),
  `phone`(10), `stapler`(2) = 18 scene, 전체의 1.1%): 구조적으로 불가능, 매핑으로
  해결 안 됨.
- **카테고리는 매칭되지만 인스턴스 폴더가 없음** (11 scene): `cylinder_bottle`
  5건(`s15520/15503/15637/15547/15634`), `knife` 2건(`s20265/20298`), `squeezable`
  2건(`021_bleach_cleanser`, `mewon_shampoo` — OakBase 쪽 `squeeze_tube`가 4개뿐인데
  DexGYSNet `squeezable`은 6개라 애초에 수가 안 맞음), `lotion_pump` 1건
  (`dispenser18`), `cylinder_bottle` virtual 1건(`contactpose_waterbottle`, 이름이
  ContactPose 데이터셋 파생으로 보임 — OakInk 명명 규칙과 다름).
- `object_id.json`/`virtual_object_id.json`에 이름 자체가 없는 경우: **0건** (모든
  obj_id가 둘 중 하나에 존재).

결론: forbidden-region steering(SMC)이 적용 가능한 scene은 카테고리 커버리지
기준으로 **~98%**(이전 추정 92%보다 더 좋음) — `apple`/`banana`/`donut`/`phone`/
`stapler`(전체의 1.1%, 18 scene)와 폴더 누락 11건만 제외하면 거의 전체 데이터셋에
적용 가능하다.

## 5. 결론 — 논문 motivation에 쓸 수 있는 정확한 문장들

1. DexGYSNet 전체 49,433개 guidance 중 **part-level negative compositional
   지시("grasp X, avoid/without touching Y")는 5건(0.010%)뿐**이며, 5개 카테고리에
   1건씩만 분산돼 있다.
2. 정형화된 부정 표현(do not / never / must not / 모든 `n't` 축약 / except /
   instead of)은 **데이터셋 전체에서 단 한 번도 등장하지 않는다.**
3. negation 키워드(avoid/without/not/prevent) 26건 중 대다수(19건, 73%)는 part
   회피가 아니라 **outcome 회피**(떨어뜨리지 마라/흘리지 마라/과도한 힘을 주지
   마라)이며, 이는 모델이 학습 중 만나는 "negation"의 실제 의미가 본 연구가 다루는
   "특정 part를 피하라"와 거의 무관함을 보여준다.
4. 분포가 mug/cylinder_bottle/knife 3개 카테고리에 80.4% 집중된 long-tail이라,
   절대 모수가 큰 카테고리에서도 part-avoidance 사례가 1건뿐이라는 점이 더 두드러진다
   (knife 287 scene·3997 entry 중 negation part-avoidance 1건).

## 재현 스크립트

`/tmp/.../scratchpad/negation_census.py` (census), 카테고리/coverage 집계는 같은
세션의 인라인 스크립트 — 이전 세션 관례대로 이 repo에는 커밋 안 함. 핵심 로직:
`train.json`+`test.json`을 합쳐 `guidance`/`cate_id`/`obj_id` 추출 → 정규식 두 단계
(broad/narrow) 매칭 → 26건 전부 수동 의미 분류 → `object_id.json`/
`virtual_object_id.json`으로 `obj_id→name` 조회 → cate_id 표기차이 매핑 적용 →
`OakBase/{category}/{name}/` 폴더 존재 여부로 join 성공 판정.
