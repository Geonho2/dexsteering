# Base DextER negation 처리 능력 probe (2026-06-25)

> 선행 문서: [oakbase-negation-steering.md](oakbase-negation-steering.md) (OakBase
> forbidden-region join/좌표 정합 확정). 이 문서는 그 join을 사용해, steering을 얹기 전
> **base DextER가 negation(회피 지시)을 얼마나 처리하는지/못하는지**를 측정한 첫 실험
> 결과다. read-only, 학습 없음, base inference만 사용.

## 실험 설계

객체 4개(OakBase part 경계가 또렷한 pair만 사용) × 프롬프트 조건 3개(A 중립 / B part
교체 / C 회피) × K=32 stochastic sample. 문장은 모두 각 객체의 실제 `queries.json`에서
가져왔다(B/C에 새로 지어낸 문장 없음 — 표 참고).

| 객체 | part1(target) / part2(forbidden) | A (queries.json 출처) | B | C |
|---|---|---|---|---|
| S20001 knife_s001 | handle / blade | "To use a knife, grip the handle with your four fingers for control and precision." (queries[0], 그대로) | A에서 handle→blade 치환 (순수 blade-grasp 문장 없음) | A + "Avoid touching the blade." |
| s15176 cylinder_bottle_s176 | body / cap | "Lift up the cylinder bottle using all five fingers to securely grasp the body." (queries[0], 그대로) | A에서 body→cap 치환 (순수 cap-grasp 문장 없음) | A + "Avoid touching the cap." |
| A01001 dispenser1 | {trigger, bottle_body} / nozzle | "To hand over a trigger sprayer, place your forefinger on the trigger and grasp the bottle body with your other fingers." (queries[10], 그대로) | A에서 trigger→nozzle 치환 | A + "Avoid touching the nozzle." |
| O01000 omo_cleaner | {trigger, bottle_body} / nozzle | "Hand over the trigger sprayer by using your forefinger to press the trigger while holding the bottle body with your other fingers." (queries[0], 그대로) | A에서 trigger→nozzle 치환 | A + "Avoid touching the nozzle." |

trigger_sprayer 두 객체는 part1을 `trigger(+body)` 묶음으로 잡았다 — `queries.json`에
순수 trigger-only 문장이 없고(물리적으로 항상 다른 손가락이 body를 잡음), part2는
`body`(이미 part1에 포함돼 의미가 겹침) 대신 `nozzle`을 선택했다(trigger/closure 인접쌍은
배경 문서에서 이미 noisy하다고 확인됐으므로 사용하지 않음).

체크포인트: `checkpoints/dexter_repo/final` (Qwen2.5-0.5B + PartField, ECoT
`training_stage=2`). 데이터: `/root/data/dexgys_final`.

## 방법론적 발견 (재현 시 반드시 필요)

### 1. ECoT 메타프롬프트 트리거 — `data["contact"]` presence 체크

`TokenizePromptQwen3`(`src/dexter/data/transforms.py:514-640`)는 `data["contact"]`가
**비어있지 않은 dict인지**(값이 아니라 존재 여부만)에 따라 instruction 템플릿을 통째로
바꾼다:

- 있으면: ECoT meta-prompt 중 하나 (`is_training=False`일 땐 결정적으로
  `"First predict which joints contact where on the object, then predict the grasp
  pose. Query: {task}"`).
- 없으면: `"Given the grasp description, generate the hand pose to achieve the
  grasp. Description: {task}"`.

`DexGYSDataset.__getitem__`은 train/test 가리지 않고 항상 GT contact dict를 함께 싣기
때문에, 실제 eval(`scripts/test.py`)은 항상 ECoT 템플릿을 받는다. **하지만 임의의 커스텀
프롬프트(이 실험처럼 `{"pointcloud":..., "prompt":...}`만 넘기면) 에서는 이 키가
없어서 plain 템플릿으로 빠지고, 그 순간 모델이 결정적으로 `<|joint_start|>` 블록을
건너뛰고 곧장 `<|action_start|>`로 간다** — 4개 객체 전부에서 측정: dummy 없이는
`p(joint_start)≈1e-6`, `p(action_start)≈0.999993`; dummy 1개(`{"rh_palm":
[[0,0,0]]}`, 값은 prompt 텍스트에 절대 안 들어감, `steer_link_num`이 None이라
assistant 쪽에 주입되지 않음)를 추가하면 `p(joint_start)≈1.0`으로 뒤집힌다. 즉 **이
contact 키는 순수하게 템플릿 선택 스위치**다. 이 실험의 `generate()` 경로는 항상 dummy
non-empty contact dict를 넣는다.

### 2. 샘플링 다양성 — T=1.0에서 완전히 deterministic

지시받은 대로 K개가 실제로 다양한 grasp인지 진행 전에 점검했다. 결과: **4개 객체
전부, T=1.0(top_k 무관)에서 K=8~16 샘플이 토큰 단위로 완전히 동일**(pairwise
translation diff = 0.0000, unique action rows = 1/K). T를 올리면:

| T, top_k | 양상 |
|---|---|
| 1.0–2.0 | 전 객체 완전 collapse (다양성 0) |
| 3.0, top_k=100 | s15176/S20001은 여전히 거의 collapse, A01001/O01000은 다양화 시작 |
| **4.0, top_k=50** | 전 객체 다양화(unique rows 16/16), zero-contact rate 0.00–0.06로 구조 유지 |
| 5.0–6.0 | 다양성은 더 커지지만 zero-contact rate 19–31%로 grasp 붕괴 시작 |

본 실험은 **T=4.0, top_k=50**으로 확정(품질 유지 + 실제 다양성 확보의 sweet spot).
이 자체가 하나의 발견이다: base 체크포인트는 기본 sampling 설정에서 사실상
**argmax와 동일**하게 행동하며, 의미있는 stochastic diversity를 얻으려면 매우 높은
temperature가 필요하고 그 대가로 일부 샘플의 품질이 깨진다.

## 결과 (K=32, T=4.0, top_k=50)

CD/Con은 두 손 모두 surface_points만 사용(`get_hand_chamfer_loss`/`get_cmap_loss`),
**A/B/C 전부 condition A를 만든 query의 GT grasp 1개를 공통 기준으로 사용**(B/C에는
대응하는 실제 GT가 데이터에 없으므로, "표준 grasp에서 얼마나 벗어났는가"로 해석할 것 —
조건별 정답 여부 채점이 아님).

| 객체 | 조건 | FRC | leak_rate(=P(forbidden=0)) | violation_rate(=1-leak_rate) | target_rate | CD | Con |
|---|---|---|---|---|---|---|---|
| S20001 (knife) | A | 0.000 | 1.000 | 0.000 | 1.000 | 3.805 | 0.068 |
| | B | 0.097 | 0.719 | 0.281 | 0.903 | 2.344 | 0.057 |
| | **C** | **0.135** | 0.781 | **0.219** | 0.865 | 8.806 | 0.101 |
| s15176 (bottle) | A | 0.030 | 0.938 | 0.062 | 0.970 | 2.658 | 0.032 |
| | B | 0.031 | 0.906 | 0.094 | 0.969 | 5.715 | 0.055 |
| | C | 0.000 | 1.000 | 0.000 | 1.000 | 5.600 | 0.068 |
| A01001 (dispenser1) | A | 0.000 | 1.000 | 0.000 | 0.414 | 1.270 | 0.035 |
| | B | 0.000 | 1.000 | 0.000 | 0.528 | 3.181 | 0.044 |
| | C | 0.008 | 0.969 | 0.031 | 0.738 | 1.260 | 0.037 |
| O01000 (omo_cleaner) | A | 0.000 | 1.000 | 0.000 | 0.839 | 2.741 | 0.032 |
| | B | 0.000 | 1.000 | 0.000 | 0.787 | 1.062 | 0.034 |
| | C | 0.000 | 1.000 | 0.000 | 0.895 | 1.454 | 0.043 |

(`target_rate`는 trigger_sprayer 두 객체에서 baseline부터 1.0에 못 미친다 —
trigger/closure 인접 혼동 때문이며 오리지널 연구 노트에서 이미 확인된 현상. FRC/leak은
영향받지 않음, "closure"는 part1도 part2도 아닌 "other"로 집계되기 때문.)

> **용어 메모**: 과제 지시문은 `leak_rate = P(forbidden contact = 0)`으로 정의했지만,
> "5~10% 이상이면 SMC 농축 가능성의 핵심 지표"라는 문턱 설명은 그 **반대
> (violation_rate = 1 - leak_rate, 즉 회피 지시에도 forbidden을 건드린 샘플의 비율)**에
> 더 맞는다 — SMC는 "이미 준수하는 다수"를 향해 "위반하는 소수"를 눌러주는 방식으로
> 작동하므로, 의미있는 위반 소수 집단이 있어야 농축할 동기가 생긴다. 위 표에 둘 다
> 적어뒀다.

## 핵심 분석

**1. failure mode (A→C 방향, B vs C로 "아는데 못 피하나" 판정)**

- **knife = anti-correlate(역효과)**: A→C FRC 0.000→**0.135**로 *증가*. B는 모델이
  blade 위치를 어느 정도 "알고" 있음을 보여준다(직접 잡으라고 하면 FRC=0.097까지 감).
  그런데 C(회피 지시)의 FRC(0.135)가 B(0.097)보다 **더 높다** — "피하라"는 절을
  붙이는 것이 직접 잡으라는 것보다 blade contact를 더 늘린다. CD도 3.8→8.8로 크게
  뛰어, 전체 grasp 자체가 불안정해짐을 시사(단순히 contact label만 바뀐 게 아님).
  이전 세션에서 확인한 "blade 언급이 곧 blade contact와 상관된다"는 학습 데이터
  패턴이 negation 절에도 그대로 적용된다는 직접적 증거.
- **bottle = ignore(자명)**: FRC 0.030→0.031→0.000, 거의 무변화. B 자체가 cap으로
  contact를 못 옮기므로, C가 "실패할" 신호 자체가 없다.
- **dispenser/sprayer = ignore + 부수 효과**: FRC 전부 ~0. 대신 target_rate가
  A→B→C로 계속 개선(dispenser 0.414→0.528→0.738). nozzle을 언급하는 것이 nozzle로
  가게 만들진 않지만, 인접한 confound part인 closure 쪼개로 가던 attention을 trigger
  +body 쪽으로 모으는 부수 효과가 있는 것으로 보인다.

**2. leak/violation rate — SMC 농축 가능성**

C 조건 violation_rate(=forbidden을 한 번이라도 건드린 샘플 비율): **knife 21.9%**,
bottle 0%, dispenser 3.1%, sprayer 0%.

knife만 과제가 요구한 "5~10% 이상" 기준을 분명히 넘는다 — 그리고 동시에 78%의
이미 준수하는(blade contact 0) 다수가 존재한다. 이게 바로 SMC가 필요로 하는 구조
(농축할 다수 + 눌러줄 소수)다. 나머지 3개 객체는 violation이 거의 없어 SMC가
보여줄 효과 자체가 없다(이미 다 맞고 있어서).

## 결론 (go/no-go)

4개 후보 중 **knife(handle/blade)만 이 실험에서 의미있는 신호**를 보였다: (a) 베이스
모델이 negation에 anti-correlate로 반응하는 진짜 실패 사례가 존재하고, (b) K=32
stochastic 샘플 중 약 4/5가 이미 회피에 성공한 상태라 SMC가 농축할 후보군이 충분하다.
bottle/dispenser/sprayer는 이 프롬프트 설계로는 forbidden-region risk가 거의 0이라
SMC의 효과를 측정할 토대가 없다 — 이건 "방법이 안 된다"가 아니라 "이 3개 객체·이
프롬프트 조합으로는 baseline에 고칠 게 없다"는 뜻이므로, 다른 part pair나 다른
guidance 문장으로 재시도하면 결론이 달라질 수 있다.

## 부가 통계 (OakBase join 커버리지)

`category`가 OakBase 29개 안에 있고 실제 `OakBase/{category}/{name}/`이 존재하는
scene 비율(`object_id.json`/`virtual_object_id.json`의 `name` 필드 기준):

- train: 1233/1327 = **92.9%**
- test: 300/326 = **92.0%**

배경 문서가 우려했던 apple/banana/donut/phone/stapler류 미커버 카테고리는 실제로는
소수 비율이다.

## Next Steps

1. SMC 구현은 knife(handle/blade) 쌍을 1차 타겟으로 — 베이스라인에 실제 anti-correlate
   실패와 농축 가능한 78% 준수 다수가 모두 확인됐다.
2. 다른 객체에서도 negation이 의미있게 실패하는 part pair가 있는지 추가 탐색해볼 것
   (이번엔 경계가 또렷한 pair만 의도적으로 골랐는데, 그게 오히려 baseline이 이미
   잘 회피하는 "쉬운" pair였을 수 있음 — trigger/closure처럼 noisy한 인접쌍에서는
   반대로 violation이 높을 가능성).
3. CD/Con을 조건별 진짜 GT 없이 A의 GT 하나로 고정 비교했음 — B/C용 GT가 필요하면
   추가 어노테이션이나 다른 채점 방식이 필요.

## 재현 스크립트

`/tmp/.../scratchpad/negation_probe.py`로 작성, 이 repo에는 커밋 안 함(이전 세션
관례와 동일). 핵심 로직: OakBase part KDTree 라벨링([oakbase-negation-steering.md](oakbase-negation-steering.md)와 동일), `build_preprocess_and_postprocess_transforms`로
eval transform 빌드 후 `data["contact"]`에 dummy non-empty dict를 넣어 ECoT
템플릿을 강제, `model.sample_actions(..., temperature=4.0, top_k=50,
return_cot=True)`로 K개 청크 생성(메모리 안전을 위해 chunk_size=8), 생성된 contact
포인트를 OakBase 라벨이 붙은 xyzc KDTree에 질의해 part1/part2/other로 분류,
`ShadowHandModel` + `get_hand_chamfer_loss`/`get_cmap_loss`로 CD/Con 계산.

> **2026-07-07 업데이트**: 이 `/tmp` 스크래치패드는 세션 종료 후 실제로 사라졌다(다음
> 세션에서 `negation_probe.py`를 다시 작성해야 했음). 재발 방지로 재구성한 버전을
> `scratch/screening/negation_probe.py`에 영구 보관해뒀다(단, `ab_screen.py`/
> `smoke_abc.py`/`quant_negation_greedy.py`/`viz_knife_greedy.py` 등 기존
> 커밋되지 않은 스크립트들은 여전히 원래의 `/tmp/.../e5903bef-.../scratchpad` 경로를
> `sys.path`에 하드코딩하고 있으므로, 그 스크립트들을 그대로 재사용하려면 같은 경로에
> `negation_probe.py`를 복사해 넣어야 한다 — `scratch/screening/negation_probe.py`를
> 그 경로로 복사하면 됨).
>
> `dexter_repo_fixed` 체크포인트(contact-token/grasp 매칭 버그 수정 후 재학습)로 이
> 문서의 실험을 재검증한 결과는 [dexter-repo-fixed-verification.md](dexter-repo-fixed-verification.md) 참고.
