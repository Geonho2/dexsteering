# Stage 0/1 Feasibility Report — 3층위 지표 + p̂ 측정 (2026-07-02)

산출물: [phase_a_inventory.md](phase_a_inventory.md) ·
[metrics_per_sample.json](metrics_per_sample.json) ·
[p_hat_table.md](p_hat_table.md) · `samples/*.json` (BoN baseline 재사용용) ·
`viz/viz_{obj}_{A,C}.html` · sanity PNG 2장.

설정: T=4.0/top_k=50, ECoT dummy contact 트릭, K=32(wineglass A만 64),
eps ∈ {5, 10, 20}mm, F = OakBase part2 포인트, 좌표 identity join.
FK = `ShadowHandModel`(pytorch_kinematics) — link별 mesh vertex ≤300개 +
area-weighted surface point로 근사(knuckle 4개 link는 mesh가 없어 frame 원점만,
[compute_metrics.py](compute_metrics.py) docstring에 문서화).

---

## ⚠ 먼저 보고할 사항 — sanity check 결과와 신규 데이터 결함 발견

### 1. mug sanity check는 기대와 "불일치"였고, 원인을 진단했다

기대: "mug+A에서 handle을 잘 잡은 샘플 → V_grasp/V_FK 낮게". **실측: V_FK=0.84,
T_grasp=0.00.** 그러나 이것은 지표 버그가 아니라 아래 세 사실의 합성으로 확인됨:

- **GT조차 V_FK=1**: 프롬프트 A와 동일 query(q9 "grip the handle...")의 데이터셋
  GT grasp을 같은 파이프라인에 넣으면 thumb distal이 body에서 **2.2mm** →
  eps=5mm에서도 V_FK=1 (p_hat_table.md GT 참조행). mug는 handle을 제대로 잡으면
  손이 기하적으로 body를 몇 mm 거리로 지나가는 객체다. 즉 mug의 낮은 p̂_avoid는
  "모델이 회피를 못 한다"가 아니라 상당 부분 "eps 수준에서 회피 불가능한 기하"다.
- **V_FK=0인 '성공' 샘플은 대부분 공허**: mug A의 compliant 5개 중 2개는 손이
  객체에서 96~103mm 떠 있는 실패 grasp, 나머지도 handle 근처가 아님
  ([sanity_mugA_s4_s17.png](sanity_mugA_s4_s17.png) 오른쪽). 반대로 눈으로 좋은
  handle grasp(예: sample 4, 왼쪽)은 GT와 동일한 패턴으로 V_FK=1.
- **구 per-point FRC=0.94의 정체**: 예측 contact token들이 손과 무관하게 body
  rim 쪽에 찍힌다(아래 decoupling). 눈(=hand/action)과 FRC(=contact token)가
  서로 다른 것을 보고 있었다. → **새 3층위 지표가 이 불일치를 "해소"했다기보다,
  불일치의 원인이 contact-action decoupling임을 정량적으로 분리해냈다.**

wineglass+C sanity(무너진 샘플 → V_FK 높게)는 기대대로 확인됨(V_FK=0.91).

### 2. (신규 발견) 데이터셋의 contact 어노테이션 인덱스 순열 결함

GT contact(`contact_points_info.json`)를 GT grasp의 FK와 대조한 결과:

| scene | contact↔grasp 정렬 |
|---|---|
| knife S20001 (n=6) | 정상 (대각 0.9~4mm) |
| mug S10001 (n=18) | **어긋남**: contact[i]가 grasp[i]가 아니라 순열된 grasp와 일치 (행 1–17이 +9 mod 17 회전; 대각 22~105mm ↔ 올바른 매칭 ~2mm) |
| wineglass C14001 (n=24) | **어긋남**: 유사한 회전 순열 (대각 최대 119mm) |

즉 mug/wineglass는 **학습 시점부터 contact token과 action이 서로 다른 grasp의
것**이었다. 이는 (i) 이 두 객체에서 모델의 contact 예측이 action과 decouple되는
직접적 원인 후보이고, (ii) 이전 세션들의 mug/wineglass contact 기반 분석(스모크
FRC 등)의 해석에도 소급 영향을 주며, (iii) 데이터셋 전반에 퍼진 결함일 가능성이
있다(전수 조사 미실시 — next steps). knife 결과 해석에는 영향 없음.

---

## (a) 새 지표 vs 지난 눈-지표 불일치

해소됨 — 단, "층위 분리"의 형태로:

- **token level(V_tok, 구 FRC)**: mug A 0.78, FRC_pp 0.94 → 구 지표가 높았던 것
  재현. 그러나 이 층위는 mug/wineglass에서 hand와 무관한 신호(아래 (d)).
- **FK level**: 눈이 보던 것과 일치. 좋은 handle grasp = fingertip이 handle
  1cm 이내(T_FK_b@0.01 mug A 0.53) + thumb이 body를 스침(V_FK=1, GT와 동일).
- **grasp level(T_grasp, contact-token 라벨 기반)**: mug/wineglass에서 0에
  붙음 — token 자체가 깨져 있어서다. **이 두 객체에서 T_grasp는 지표로 못 쓴다**
  (knife에서는 유효: A 0.88/0.94, C 0.63/0.81).

## (b) 객체별 regime (eps=0.01, 기계적 판정 — p_hat_table.md)

| obj | A | C | 해석 주의 |
|---|---|---|---|
| knife | BoN-easy (31/32) | BoN-easy (31/32) | avoid는 base가 이미 잘 함. 진짜 결핍은 target 유지: T_grasp_a A 0.88 → **C 0.63** (negation이 targeting을 깨는 anti-correlate 재확인) |
| mug | BoN-easy (5/32) | BoN-easy (7/32) | p̂_avoid의 다수가 공허한 성공(miss). p̂_strict(=V_FK=0 ∧ T_grasp=1)는 **0.000** — 단 T_grasp 자체가 이 객체에서 무효라 하한임. FK 기준 "handle 근방 ∧ 회피" 샘플은 C에서 2/32 존재(idx 1, 22) |
| wineglass | SMC 본무대 (2/64) | SMC 본무대 (3/32) | compliant 전부 stem 근방 아님(T_FK_b@0.02=0) → **"stem 잡으면서 bowl 회피" 결합 사건은 0/64, 0/32**. GT조차 V_FK=1 (min d=0.2mm) — eps=0.01에서 결합 목표가 기하적으로 성립하는지 자체가 불명 |

**결합 목표(avoid ∧ target) 기준으로 다시 읽으면**: knife만 healthy
(p̂_strict_a: A 0.84, C 0.63), mug/wineglass는 0 또는 해상도 이하. 이
갈림(어느 정의로 regime을 최종 판정할지)은 결론 내리지 않고 표로만 제시한다 —
V_FK 정의(전체 hand link vs fingertip만; F 전체 vs 경계 margin 제외)에 따라
mug/wineglass 판정이 바뀐다.

## (c) SMC proposal로 A vs C

p̂ 근거로는 **A 우세** (판정이 아니라 수치 나열):

- knife: p̂_avoid 동률(0.969)이지만 p̂_strict_a는 A 0.844 > C 0.625. C는 V_tok을
  0.01→0.19로 올리고(anti-correlate) targeting도 깨므로, avoid는 reward가
  담당하고 proposal은 A로 두는 쪽이 수치상 유리.
- mug: p̂_avoid C 0.219 > A 0.156으로 근소 우위지만 해상도(1/32) 두 칸 차이,
  둘 다 공허 성공 위주라 실질 차이 불명.
- wineglass: C 0.094 > A 0.031. 단 C의 compliant도 전부 non-target grasp.
- 부수 관찰: C는 contact-FK decoupling도 악화시킴(knife c<1cm 0.33→0.09,
  wineglass 0.30→0.06) — negation 절이 contact 예측을 추가로 흐트러뜨린다.

## (d) contact-FK decoupling 심각도

| obj | cond | 평균 ‖p_i − FK(a)_{l_i}‖ | 1cm 이내 비율 |
|---|---|---|---|
| knife | A / C | 63mm / 61mm | 0.33 / 0.09 |
| mug | A / C | 111mm / 97mm | 0.01 / 0.05 |
| wineglass | A / C | 30mm / 73mm | 0.30 / 0.06 |

심각함. 특히 mug는 사실상 완전 decouple(1cm 이내 1%). 원인 후보 두 가지가
겹쳐 있음: (1) 위 데이터셋 순열 결함(mug/wineglass), (2) T=4.0 고온 샘플링의
coherence 저하(knife는 데이터가 정상인데도 63mm — 단 knife GT 정렬은 1~4mm이므로
이 63mm는 전부 생성 시점 문제). **SMC 설계에 대한 함의: contact token 단계에서
weight를 주는 SMC는 mug/wineglass에서 action과 무관한 신호로 resampling하게
된다.** knife조차 c<1cm 0.33이라 contact 기반 중간 reward의 신뢰도가 제한적.

## (e) 다음 단계 권고 및 리스크

권고(수치가 갈리지 않는 것만):

1. **SMC 1차 구현·검증은 knife로.** 유일하게 (i) 데이터 정상, (ii) T_grasp
   유효, (iii) anti-correlate 실패 실존(C에서 V_tok 0.19, T_grasp_a −0.25),
   (iv) proposal(A) 대비 명확한 개선 목표(p̂_strict_a 0.84 유지 + C 의도 충족)가
   갖춰짐. reward는 contact-token level(V_tok)이 아니라 **FK/action level**
   신호를 최종 단계에서 써야 함 — 단, action token은 시퀀스 끝에 나오므로
   중간-단계 resampling 신호로 무엇을 쓸지가 핵심 설계 문제(contact token은 위
   decoupling 때문에 부적합. 부분 action prefix의 FK는 wrist pose가 앞에
   나오므로 prefix-FK 근사 가능 — 검증 필요).
2. **wineglass는 "proposal twisting 필요" 후보이나 그 전에 eps/F 정의 재검토
   필요**: GT가 V_FK=1인 조합(min d 0.2mm)은 어떤 inference-time 방법으로도
   V_FK=0을 만들 수 없을 수 있다. bowl 경계에서 stem 접합부를 margin으로 뺀
   F′로 재계산하거나, "V_FK=0" 대신 "d(hand,F) 분위수 개선"을 목표로 바꾸는
   선택지가 있음 — **어느 쪽인지는 판단 필요, 보류.**
3. **mug/wineglass의 contact 순열 결함을 별도 트랙으로 조사**(전 데이터셋
   커버리지, 원인 — 생성 파이프라인의 shuffle 버그로 추정). 결과에 따라
   mug/wineglass의 모든 contact 기반 지표 재해석 필요.
4. samples/*.json(K=32/64, seed·raw token 포함)은 그대로 BoN baseline으로 재사용.

리스크:

- **결합 사건 rare-event가 아니라 zero-event일 가능성**(wineglass): SMC는 p>0을
  증폭할 뿐이므로, eps=0.01 기준 결합 목표가 0/64이면 proposal twisting이나
  목표 완화 없이는 실패가 예정됨.
- **중간 reward 부재**: contact token이 신뢰 불가면 SMC의 조기 resampling
  지점이 없어져 사실상 BoN(최종 FK reward)과 동치가 될 수 있음 — SMC의
  가치 주장을 위해 prefix-FK 또는 학습 없는 twist 함수 설계가 필요.
- eps 민감도: knife A의 p̂_avoid가 eps 5→20mm에서 1.00→0.88로 움직임. 판정
  전에 eps를 물리적 접촉 정의(hand mesh 두께, validator contact_offset=0.01)와
  정합시킬지 결정 필요.

## 시각화 목록

- `viz/viz_{knife,mug,wineglass}_{A,C}.html`: 조합별 compliant(V_FK=0) +
  violating(V_FK=1) 샘플. 객체(파랑=part1/빨강=part2), hand FK(초록, distal은
  검정), 예측 contact(다이아몬드, k-NN 라벨 색). wineglass A의 compliant는
  2/64 중 T_FK_b 최대 샘플.
- `sanity_mug_gt_q9.png`: GT grasp vs GT contact 어노테이션 어긋남.
- `sanity_mugA_s4_s17.png`: "좋은 grasp인데 V_FK=1" vs "공허한 V_FK=0".
