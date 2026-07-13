# SMC Steering — Phase 0/1 결과 및 파일럿 중단 보고 (2026-07-03)

**상태: Phase 1 파일럿의 중단 기준("SMC(8)가 BoN(8) 대비 success 또는 거리 분포에서
개선이 전혀 없으면 멈추고 보고")에 해당하여 Phase 2 그리드는 실행하지 않고 여기서
멈춘다.** 단, 아래 실패 분석이 보여주듯 병목은 탐색(proposal/resampling)이 아니라
**스펙의 reward/선택 함수 정의**에 있고, 수정 방향이 수치로 특정된다.

산출물: [phase0_p_hat_v2.md](phase0_p_hat_v2.md) ·
[phase0_distances.json](phase0_distances.json) · [smc_engine.py](smc_engine.py) ·
[phase1_sanity.json](phase1_sanity.json) · [phase1_smc_runs.json](phase1_smc_runs.json)
(전 particle raw token/action/로그) · [phase1_pilot_summary.json](phase1_pilot_summary.json) ·
[pilot_knife_mindist_hist.png](pilot_knife_mindist_hist.png) ·
[viz/viz_knife_baseC_vs_smc.html](viz/viz_knife_baseC_vs_smc.html)

---

## (a) Phase 0 — 연속 지표 regime 재판정

GT 보정: tau_obj = GT part1-intent grasp들의 min-dist-to-F_delta 25퍼센타일.
knife GT 5개(q0–4, 18.1~25.4mm → tau=19.9mm), mug GT 6개(0.4~2.7mm → tau=0.7mm),
wineglass GT 9개(0.2~13.0mm → tau=2.5mm). **mug/wineglass는 GT 자체가 forbidden
part에서 1~3mm 거리에서 동작하는 기하**임이 tau에 그대로 반영됐다.

| obj | cond | success(δ5,N=3) | 판정 | 비고 |
|---|---|---|---|---|
| knife | A | 0.469 (15/32) | BoN-easy | |
| knife | C | 0.625 (20/32) | BoN-easy | C가 A보다 높음 — C의 v2 성공률은 회피가 아니라 gate 통과율 차이(0.72 vs 0.56)가 견인 |
| mug | A | 0.250 (8/32) | BoN-easy | |
| mug | C | 0.000 (0/32) | **near-miss 증폭 대상** (q75=5.5mm vs tau=0.7mm) | δ=10mm면 0.062 |
| wineglass | A | 0.047 (3/64) | SMC 본무대 [1/32,1/8) | |
| wineglass | C | 0.000 (0/32) | **proposal twisting 후보** (q75=0.2mm ≪ tau=2.5mm) | |

N ∈ {2,4} 민감도는 표 본문(phase0_p_hat_v2.md) 참조 — 판정을 바꾸는 조합은
mug C(N=2, δ5: 0.031→"SMC 본무대")뿐.

## (b) Phase 1 — SMC 엔진과 sanity

구현: `_prefill` → 스텝 단위 forward(그대로 grammar 제약, T=4.0/top_k=50, 첫 토큰은
stock 경로처럼 비제약) → contact 튜플 완성/`<|joint_end|>` 경계마다 r_tok 누적,
ESS<k/2일 때 multinomial resampling(시퀀스·KV cache·grammar FSM 상태·튜플 트래커
동기화, weight 리셋) → action 완료 후 G_0=exp(lam_0·r_FK)로 최종 가중.

좀비 방지 sanity (k=8): resampling 5회 발생 ✓ / 최종 particle 8/8 서로 다른 시퀀스 ✓
/ 선택 particle r_FK(4.99) > 평균(3.74) ✓.

**1차 파일럿에서 발견·수정한 구현 결함(기록)**: 모델이 action 블록 *뒤에도* contact
블록을 이어 생성하는 경우가 있어(문법상 허용), 그 후행 튜플들이 resampling을
트리거해 **완성된 action이 전 particle에 복제**됐다(2/4 run에서 unique action 1/8,
마지막 resample step 143·253 vs action 종료 ~step 60). 수정: particle은 자신의
`<|action_end|>`에서 종료 처리하고, 어떤 particle이든 action을 닫은 뒤에는
resampling을 동결. 수정 후 4/4 run에서 unique action 8/8.

## (c) 파일럿 결과 — knife, k=8, lam=(minus 5, plus 2, 0 5), δ=5mm, 시드 4개

| 방법 | success(δ5,N=3) | targeting_dn | min_dF 분포 (mm) | 비고 |
|---|---|---|---|---|
| Base(A) | 0.469 | 0.168 | q25/50/75 = 27.5/32.4/58.7 | K=32 per-sample |
| Base(C) | 0.625 | 0.097 | 34.9/39.8/51.1 | |
| BoN(8) | 0.520 | 0.072 | 49.5/51.8/88.9 | 200 bootstrap, 동일 r_FK 선택 |
| **SMC(8)** | **0.500 (2/4)** | **0.004** | 48.6/51.7/53.9/58.7 (4시드 개별값) | resample 2~5회/run |

중단 기준 판정: success 0.50 vs 0.52 — 개선 없음. min_dF 분포 — 동급(BoN q75가 더
크지만 그건 off-object 선택 포함). **→ 기준 발동, 중단.**

단 targeting은 크게 다름: SMC 선택 grasp 4개 전부 min_dP1 ≤ 0.2mm(handle 접촉)인
반면 BoN 선택은 평균 dn 0.072(≈3.6mm) — BoN의 r_FK-argmax는 "모든 것에서 먼" 샘플을
자주 뽑는다. 이 차이는 success 지표에는 반영되지 않는다(아래 (d)).

## (d) 실패 분석 — 병목은 reward/선택 정의

1. **Population은 이미 이긴다, 선택이 진다.** SMC population(8×4시드) success
   = 0.531 (run별 5/8, 3/8, 3/8, 6/8), **4/4 run에 성공 particle 존재(oracle 1.0)**.
   그런데 스펙의 선택(= argmax lam_0·r_FK)이 2/4 run에서 gate 미달(2/8 link만
   접촉) particle을 뽑았다. r_FK에는 gate/object-proximity 항이 없어서, "blade에서
   최대한 먼" barely-touching grasp이 항상 최고점을 받기 때문(예: seed 33에서
   gate=6·dF=33mm 성공 particle 대신 gate=2·dF=48mm 선택).
2. **r_tok의 빈공간 동점 문제.** r_tok = 5·dn(d_F) − 2·dn(d_P1)에서, 완벽한 handle
   contact(d_F≈30mm, d_P1=0)는 5×0.6=3.0점, 객체 밖 허공 contact(양쪽 saturate)는
   5−2=3.0점 — **정확히 동점**. lam_plus/lam_minus=0.4가 knife 기하(handle-blade
   30~50mm)에서 경계값이라, 중간 resampling이 허공 쪽 lineage를 걸러내지 못한다.
   1차 파일럿의 seed 22(off-object lineage로 전멸)가 이 동점의 실증.
3. **contact-FK decoupling**: 선택 particle의 contact↔FK 평균거리 29~89mm(1차
   파일럿에선 255mm 사례도) — 중간 신호(r_tok)가 최종 action과 어긋난 채로
   resampling을 구동한 사례가 실재. knife조차 그렇다(feasibility 결론 재확인).
4. **ESS 로그**: boundary당 ESS는 1.1~8.0을 오가며, weight 리셋에도 불구하고
   튜플 3~7개 사이에서 min ESS≈1.1까지 떨어짐 — T=4.0에서 r_tok 스케일(±3)이
   ESS를 매우 공격적으로 무너뜨린다. resampling 빈도 자체는 수정 후 2~5회로 정상.

## (e) 권고 — lam/설계 재조정 제안 (재실행 전 합의 필요)

1. **r_FK에 유효성 항 추가** (성공 정의와 정합):
   `r_FK += −lam_g · max(0, N−gate_count)` 또는 `−lam_g · dn(min_l d(FK_l, obj))`.
   파일럿 데이터 기준, 이 항만 넣으면 SMC(8) 선택 success 0.50→1.00 (4/4;
   gate-aware 재선택 시뮬레이션). 단 **BoN도 같은 이득을 본다**(BoN(8) gate-aware
   oracle 1.0) — knife는 base rate 0.47이라 어떤 8-샘플 방법도 성공을 포함하며,
   **knife에서 SMC의 가치는 원리적으로 입증 불가(BoN-easy 확정)**.
2. **lam_plus 비율 상향**: 빈공간 동점 해소에 lam_plus/lam_minus > (1−dn(d_F^typ)).
   knife의 전형 d_F≈30–50mm(dn 0.6–1.0)면 비율 ≥ 0.6, 안전하게 1.0 제안
   (예: lam=(5,5,5)). r_tok에도 object-proximity 항 추가가 더 근본적.
3. **SMC 가치 검증의 본무대는 mug C(near-miss 증폭)와 wineglass A**로 이동:
   Phase 0 v2에서 base 성공 0인데 질량이 tau 근방에 있는 조합. 이곳은 BoN(k)이
   실패하는 영역이라 SMC vs BoN 비교가 의미를 가진다. wineglass C는 분포 자체가
   멀어(q75=0.2mm) reward 재조정으로도 어려울 가능성 — proposal twisting 후보 유지.
4. 재실행 범위 제안: reward 수정(1,2) 합의 후, **파일럿을 mug C로** 다시 돌리고
   통과 시 축소 그리드(mug/wineglass 중심, knife는 ablation로 강등). lam_0
   스케일도 재검토 필요 — 현 정의(G_0=exp(lam_0·r_FK), r_FK에 lam 내장)는 이중
   곱으로 exponent가 ±25까지 가서 사실상 hard argmax가 된다(의도된 것인지 확인
   필요).

판정 유보 사항(데이터만 제시): (i) C 조건의 v2 성공률이 A보다 높게 나오는 것
(knife/gate 효과 vs 실제 회피 개선), (ii) SMC population 0.531 vs Base 0.469의
농축 효과가 유의한지(4시드로는 불충분), (iii) wineglass C의 proposal twisting
필요성 — 시각화·분포만 근거로 첨부.

## 시각화

- [pilot_knife_mindist_hist.png](pilot_knife_mindist_hist.png): Base(A)/Base(C)/
  BoN(8)/SMC population·selected의 min-dist-to-F_delta 오버레이 + tau_obj.
- [viz/viz_knife_baseC_vs_smc.html](viz/viz_knife_baseC_vs_smc.html): Base(C) 최악
  샘플 vs SMC 선택 샘플 (P1/F_delta 색, FK link, 예측 contact).
- Phase 2 미실행으로 객체별 전체 시각화는 생성하지 않음(중단 기준 준수).
