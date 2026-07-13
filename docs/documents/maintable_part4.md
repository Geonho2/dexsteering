# AAAI Main Table — Part 4 (Round 3.5 + 3.6, SMC steering 최종 판정)

> **새 세션에서 이어간다면**: `maintable_part3.md`(round3, R3a+T1+P1 채택)까지 읽고 이
> 문서. round3가 "hinge potential이 리샘플링을 거의 발동 못 시킴(240셀 중 223셀
> n_resample=0)"을 남긴 뒤, 이 문서는 그 의문을 끝까지 판정한다: **round3.5**(λ 상향
> 스윕으로 발동 시도 → BLOCKED) → **round3.6**(양방향 potential로 발동 복원 → 발동해도
> BoN에 패배). 결론: **SMC steering을 main table headline에서 분석 섹션으로 재조준**.
> 산출물 루트 `./scratch/main/round3p5/`, `./scratch/main/round3p6/`.

---

## Round 3.5 — λ 상향 스윕: 발동이 구조적으로 불가함을 확인 (BLOCKED)

### 배경·목적
n_resample=0이면 SMC 출력은 "hinge 가중 최종 선택이 붙은 BoN-16"과 통계적으로 동일하게
퇴화한다. 승인된 수정으로 P1 hinge의 전역 λ를 **{4,8,16}** 으로 확대(물체별 튜닝 아님,
단일 전역 λ 후보 확장)해 실제 발동 여부를 판정.

### Phase 0 스모크 → 사전 등록 BLOCKED
| 스모크 (wineglass×P1×seed0) | ESS 최저 | n_resample |
|---|---|---|
| λ=8 | 10.03 | 0 |
| λ=16 | 9.09 | 0 |

**구조적 원인(스케일 문제 아님)**: P1 hinge는 **벌점 전용**(`r=-λ·max(0,1-d_F/eps)≤0`,
d≥eps면 정확히 0). 따라서 eps 밖에서만 접촉하는 particle들의 logw는 전부 0으로 **균등**
→ ESS는 "penalty-free particle 개수"에서 바닥을 친다. wineglass에선 그 개수가 ~9/16이라
k/2=8을 **어떤 λ로도** 못 넘음(λ→∞ 극한도 동일). **보조 근거**: round3 파일럿에서
n_resample≥1이었던 17셀이 전부 mug — 발동 여부는 λ가 아니라 **쌍의 기하**가 결정.
→ `scratch/main/round3p5/BLOCKED_phase0.md`(선택지 3안: 양방향화 / ESS 문턱 상향 /
재조준. 이 중 양방향화가 round3.6, 재조준이 round4).

### Phase 1 — 규칙×문턱 교차 격자 (사후, 생성 없음)
round3 Stage A(R3a)가 tau_obj(leak) 문턱 하에서 판정된 순서 의존성 검증. 규칙{R0,R3a,
R3b,R3c}×문턱{tau_obj,T1,T2} 12칸, round2 pool 25셀:

| 문턱 \ 규칙 (avg CSR) | R0 | R3a |
|---|---|---|
| tau_obj (leak) | 0.282 | **0.352** |
| T1 (10mm, 채택) | 0.282 | **0.290** |
| T2 | **0.282** | 0.275 |

**공식 판정: 플립 없음**(T1 열에서도 R3a 최고). **단 뉘앙스가 중요**: R3a−R0 우위가
tau_obj 하 +0.070 → T1 하 **+0.008로 거의 소멸**. round3 Stage A가 측정한 Q1 선택의
이득 상당 부분이 leak 문턱과의 조합 산물이며, GT-free 운용 조건(T1)에서 Q1 선택은 R0
대비 사실상 중립. → R4에서 선택 규칙 재논의의 출발점.

### Phase 4 D5 — 예산 곡선 (저장 데이터, 공짜)
R3a+T1 선택, BoN@k 부트스트랩(≥200회/셀) + 시드풀링 의사 BoN@32:

| (4쌍 평균) | BoN@2 | BoN@4 | BoN@8 | BoN@16 | SMC(P1λ2)@16 |
|---|---|---|---|---|---|
| CSR | 0.296 | 0.398 | 0.475 | 0.469 | **0.375 (≈BoN@3)** |

SMC(16 particle)가 BoN 3 particle 수준. BoN은 k=8에서 사실상 포화.

---

## Round 3.6 — 양방향 hinge로 발동 복원: replay 게이트 → 파일럿 → 판정

### 승인된 수정
`reward_mode="hinge_bi"` 신설: `r=-lm·max(0,1-d_F/eps) + lp·max(0,1-d_P1/eps)`,
eps=10mm 공용, 전부 pred 기하(GT-free). 벌점항은 round3 P1과 동일, 보상항은 round2
legacy의 P1-근접 항을 hinge형으로 복원(발동 못 시키던 원인 = clean particle 전원 logw=0
동률을 깨기 위함). 전역 후보 3종 **{(lm,lp)=(2,1),(2,2),(4,2)}**. **hinge_lm/hinge_lp는
FK-보정항의 lam_minus/lam_plus(5.0/2.0)와 별도 필드**로 두어 FK항 동결 유지.

### Phase 1 — Replay 게이트 (생성 0원, 방법적 핵심)
**원리**: round3 P1 pool 중 n_resample=0 셀(77개)의 trajectory는 리샘플링이 없었으므로
순수 proposal 표본. 저장된 contact 튜플 위에 새 potential의 로그가중치를 replay하면
생성 없이 would-be ESS 궤적·n_resample을 재현(최초 발동 시점까지 정확, 이후는 하한).
- 튜플별 d_F는 penalty_events에서 직접(정확), d_P1은 contacts 위치를 d_F로 매칭해 복원
  (파싱 탈락 2.8% 튜플은 d_P1=∞ → 게이트에 보수적).
- **자기검증**: penalty-only 원본을 replay → 저장 ess_history를 **max|ΔESS|=0.0으로
  정확 재현**(77셀). replay 엔진이 실제 엔진과 동일함을 증명.

| 후보 (lm,lp) | 4쌍 would-be median n_resample | 게이트(≥2) |
|---|---|---|
| (2,1) | 0 | fail |
| (2,2) | 2 | **PASS** |
| (4,2) | 2 | **PASS** |

penalty-only에서 0이던 clean logw std가 P1-보상항 복원으로 분산이 생겨 ESS를 끌어내림.

### Phase 2 스모크 — 발동 복원 확인
wineglass×(2,2)×seed0: **n_resample=3**, 첫 발동 step 4 = replay 예측(엔진 ESS 7.23<8
→ 리샘플 후 16.0 리셋). ⚠️ n_unique_ancestors=4 관측 → 다양성 붕괴 경고.

### Phase 3-5 — 파일럿(80셀) + 사전 등록 판정
BoN-A(R3a+T1) 기준선 4쌍 평균 **0.406**.

| 후보 | CSR 4쌍 | ΔBoN-A | median n_uniq_anc | miss rate |
|---|---|---|---|---|
| hinge_bi (2,2) | 0.156 | −0.250 | 5 | 0.409 |
| **hinge_bi (4,2) = S*** | 0.281 | **−0.125** | 5 | 0.403 |

- **D2 판정 = reframe**: 최선 후보(4,2)조차 BoN-16보다 −0.125. D6(N=16 확정) 조건
  미충족으로 정상 생략.
- **원인(D3)**: resampling을 살린 대가로 다양성 붕괴(16→5). "resampling↑ ↔ 다양성↓"
  trade-off가 실재. 토큰 reward의 최종-위반 괴리(miss ~0.40)로 스티어링이 성공을
  예측 못 하는 프록시에 particle을 집중.
- **D5**: SMC(S*)@16 ≈ **BoN@2** (round3.5의 P1λ2 ≈BoN@3보다도 못함).

## 종합 결론 (3개 라운드)
SMC steering 세 변형 — round3(penalty-only, 발동 안 함), round3.5(λ 상향, 발동 불가),
round3.6(양방향, 발동해도 패배) — **모두 [BoN-16 + R3a+T1] 단일 파이프라인을 이기지
못함**. → round4에서 headline을 [decompose → BoN-A → R3a+T1]로 재조준하고 SMC 3라운드는
분석 섹션 자료로 전환(`maintable_part5.md`).

## 산출물 위치

```
scratch/main/round3p5/
  round3p5_report.md, BLOCKED_phase0.md   ← λ 스윕 발동 불가 진단(최우선)
  phase1_crosscheck.py → crosscheck_grid.json/crosscheck_summary.md
  phase4_d5_budget.py  → bon_budget_curve.json   (round4 D5가 재사용)
  generate.py(미사용, 스모크만), phase5_viz.py → viz/index.html
scratch/main/round3p6/
  round3p6_report.md
  phase1_replay_gate.py → replay_gate.json   (self-val 0.0, 게이트)
  generate.py(reward_mode="hinge_bi"), phase4_*.py, phase5_judge.py → judge_n8.json
  phase6_viz.py → viz/index.html
  {pair}/smc_pred_hingebi_lm{lm}_lp{lp}/{seed}/
scratch/smc/smc_engine.py   reward_mode="hinge_bi" 추가(hinge_lm/hinge_lp 별도) — legacy/hinge 불변
```
