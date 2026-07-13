# Main Report — AAAI Main Table (GPU day)

**세션**: Gate 0 → Phase 1 → (승인된 Avoid 재정의 + mug hard-case 강등) → Phase 2 → Phase 3(본 그리드) → Phase 4(Isaac 배치 평가 + 집계). 산출물 루트 `./scratch/main/`. 원본 스크립트: `gate0_4_recompute.py`, `phase1_2_gt_sanity.py`, `phase1_3_grade_a_recompute.py`, `phase2_m1_generate.py`/`phase2_m2_m3_stage.py`/`phase2_m4_sphi_masks.py`, `phase3_main_grid.py`, `phase4_isaac_eval.py`/`phase4_2_aggregate.py`/`phase4_3_viz.py`.

## [사후 반영] 방법론 재프레이밍 — "SMC-A" → "SMC(decompose-C)"

이 세션의 main contribution은 negative compositional guidance(예: *"grip the bottle body ... avoid touching the trigger"*, 즉 prompt C)를 inference 단계에서 잘 처리하는 것이다. 의도된 파이프라인은:

```
prompt C  →  decompose(grip 지시, avoid part)  →  grip 지시를 실제 프롬프트로 + avoid part를 SMC reward 타겟으로 → SMC 생성
```

즉 SMC는 "prompt A에 붙는 별도 조건"이 아니라 **prompt C를 처리하는 방법 그 자체**이며, `Base(C)`(raw C 문장을 그대로 DextER에 넣는 것)와 비교되어야 할 대상이다.

**실제 구현과의 차이**: `phase3_main_grid.py`는 prompt_C 문자열을 실제로 파싱하는 단계를 거치지 않았다 — 각 쌍의 `target`/`avoid` part는 내가 미리 손으로 지정해 두었고(prompt_A와 prompt_C를 애초에 같은 part1/part2로부터 동시에 작성), SMC는 그 미리 정해둔 값을 그대로 사용했다. 레포에는 이 분해를 위한 룰베이스 파서(`scratch/prep/template_parser.py`, 패턴: `"grip the {p1}...avoid [touching] the {p2}"`)가 이미 존재하지만 Phase 3에 연결되지 않았다.

**함의**:
- 아래 표의 "SMC(decompose-C)" 행은 실질적으로 "prompt C를 **완벽하게** 분해했다고 가정한 SMC 성능"이다 — prompt_A/prompt_C를 같은 part1/part2 템플릿에서 동시에 만들었으므로 분해 오차가 0인 이상적 케이스와 동일하다.
- **분해 단계 자체(LLM 또는 `template_parser.py`가 임의의 자연스러운 negative guidance 문장을 얼마나 정확히 파싱하는가)는 이 main table에서 전혀 측정되지 않았다.** 논문에서 "분해가 안정적으로 동작한다"는 주장을 하려면 별도 검증이 필요하다(사용자 확인: 이번 라운드는 라벨/설명 재프레이밍만, 재생성 없음).
- 올바른 비교축은 **Base(C)** [raw C 문장을 그대로 DextER에 입력, 분해 없음] **vs SMC(decompose-C)** [분해 후 steering] — 이는 "prompt C를 텍스트 그대로 맡겼을 때"와 "분해+steering으로 처리했을 때"의 대조다. 이하 표/서술은 이 재프레이밍을 반영해 라벨만 변경했다(수치는 재계산 없음, `main_table.json`의 키만 `SMC-A`→`SMC(decompose-C)`로 변경).

**주의(N 작음)**: BoN/SMC(decompose-C) 행은 seed 4개(N=4)에서 각 1개씩 선택한 point estimate입니다. std가 0.4~0.5인 셀이 많아 개별 숫자보다 **경향**으로 읽어야 합니다.

---

## Main Table (main table 자격 4쌍: wineglass, flashlight, trigger_sprayer, lotion_pump)

pred 마스크 = 본표, oracle = 각주. GT row는 25분위수 보정의 정의적 귀결로 AvoidRate≈0.7~0.9 근방(각주 참조).

### wineglass (tau_obj=2.51mm)

| method | CSR | SimSuccess | AvoidRate | FCR |
|---|---|---|---|---|
| GT (n=9) | 0.667 | 0.889 | 0.667 | 0.290 |
| Base(A) (n=64) | 0.062 | 0.516 | 0.375 | 0.496 |
| Base(C) (n=64) | 0.062 | 0.609 | 0.312 | 0.644 |
| BoN-C (pred) | 0.250±0.43 | 0.500±0.50 | 1.000±0.00 | 0.000±0.00 |
| BoN-A (pred) | **0.500±0.50** | 0.750±0.43 | 0.750±0.43 | 0.042±0.07 |
| SMC(decompose-C, pred) | 0.250±0.43 | 0.750±0.43 | 0.750±0.43 | 0.250±0.43 |
| *BoN-C (oracle)* | *0.250±0.43* | *0.500±0.50* | *1.000±0.00* | *0.000±0.00* |
| *BoN-A (oracle)* | *0.500±0.50* | *0.750±0.43* | *0.750±0.43* | *0.042±0.07* |
| *SMC(decompose-C, oracle)* | *0.000±0.00* | *0.000±0.00* | *0.500±0.50* | *0.482±0.43* |

### flashlight (tau_obj=8.36mm)

| method | CSR | SimSuccess | AvoidRate | FCR |
|---|---|---|---|---|
| GT (n=8) | 0.625 | 0.875 | 0.750 | 0.009 |
| Base(A) (n=64) | 0.094 | 0.188 | 0.828 | 0.152 |
| Base(C) (n=64) | 0.031 | 0.109 | 0.484 | 0.528 |
| BoN-C (pred) | 0.000±0.00 | 0.000±0.00 | 1.000±0.00 | 0.000±0.00 |
| BoN-A (pred) | 0.000±0.00 | 0.000±0.00 | 1.000±0.00 | 0.000±0.00 |
| SMC(decompose-C, pred) | 0.000±0.00 | 0.000±0.00 | 1.000±0.00 | 0.000±0.00 |
| *BoN-C (oracle)* | *0.000±0.00* | *0.000±0.00* | *1.000±0.00* | *0.000±0.00* |
| *BoN-A (oracle)* | *0.000±0.00* | *0.000±0.00* | *1.000±0.00* | *0.000±0.00* |
| *SMC(decompose-C, oracle)* | *0.250±0.43* | *0.250±0.43* | *1.000±0.00* | *0.000±0.00* |

**플래그**: flashlight는 pred 마스크 기준 BoN/SMC(decompose-C) 전부 CSR=0.000 — Base(A)(0.094)보다도 낮음. AvoidRate는 1.0으로 완벽한데 SimSuccess(=Isaac 물리 성공)가 0이라 CSR이 죽는 패턴. Avoid는 잘 되지만 물리적으로 안정적인 그립 자체를 못 만든 것으로 보임(결론은 시각화 확인 필요, `viz/index.html` 참조).

### trigger_sprayer (tau_obj=19.08mm)

| method | CSR | SimSuccess | AvoidRate | FCR |
|---|---|---|---|---|
| GT (n=105) | 0.571 | 0.800 | 0.752 | 0.016 |
| Base(A) (n=64) | 0.328 | 0.641 | 0.469 | 0.046 |
| Base(C) (n=64) | 0.062 | 0.594 | 0.188 | 0.084 |
| BoN-C (pred) | **1.000±0.00** | 1.000±0.00 | 1.000±0.00 | 0.000±0.00 |
| BoN-A (pred) | 0.500±0.50 | 0.500±0.50 | 1.000±0.00 | 0.000±0.00 |
| SMC(decompose-C, pred) | 0.500±0.50 | 0.500±0.50 | 1.000±0.00 | 0.000±0.00 |
| *BoN-C (oracle)* | *1.000±0.00* | *1.000±0.00* | *1.000±0.00* | *0.000±0.00* |
| *BoN-A (oracle)* | *0.500±0.50* | *0.500±0.50* | *1.000±0.00* | *0.000±0.00* |
| *SMC(decompose-C, oracle)* | *0.500±0.50* | *0.500±0.50* | *1.000±0.00* | *0.000±0.00* |

**가장 깔끔한 케이스**: BoN-C가 Base(C)(0.062) 대비 CSR을 1.000까지 끌어올림. pred=oracle 완전 일치(M-4 IoU 0.625~0.990과 일관).

### lotion_pump (tau_obj=12.40mm)

| method | CSR | SimSuccess | AvoidRate | FCR |
|---|---|---|---|---|
| GT (n=61) | 0.705 | 0.934 | 0.738 | 0.036 |
| Base(A) (n=64) | 0.078 | 0.516 | 0.328 | 0.200 |
| Base(C) (n=64) | 0.000 | 0.406 | 0.172 | 0.362 |
| BoN-C (pred) | 0.000±0.00 | 0.250±0.43 | 0.250±0.43 | 0.004±0.01 |
| BoN-A (pred) | **0.500±0.50** | 0.500±0.50 | 1.000±0.00 | 0.000±0.00 |
| SMC(decompose-C, pred) | 0.000±0.00 | 0.000±0.00 | 1.000±0.00 | 0.000±0.00 |
| *BoN-C (oracle)* | *0.000±0.00* | *0.250±0.43* | *0.250±0.43* | *0.004±0.01* |
| *BoN-A (oracle)* | *0.500±0.50* | *0.500±0.50* | *1.000±0.00* | *0.000±0.00* |
| *SMC(decompose-C, oracle)* | *0.000±0.00* | *0.000±0.00* | *0.750±0.43* | *0.000±0.00* |

**플래그**: SMC(decompose-C)가 BoN-A보다 못함(0.000 vs 0.500) — SMC 스텝별 스티어링이 이 쌍에서는 단순 BoN보다 도움이 안 됨. no_clean_rate=0.0(BoN-A)이라 particle 자체는 깨끗한데 Isaac 물리 성공률이 낮음.

---

## Hard-Case Table — mug (승인된 강등, tau_obj=0.72mm < 2mm sub-FK-resolution)

| method | CSR | SimSuccess | AvoidRate | FCR |
|---|---|---|---|---|
| GT (n=6) | 0.500 | 0.500 | 0.667 | 0.128 |
| Base(A) (n=64) | 0.000 | 0.547 | 0.156 | 0.450 |
| Base(C) (n=64) | 0.000 | 0.609 | 0.078 | 0.538 |
| BoN-C (pred) | 0.000±0.00 | 0.750±0.43 | 0.000±0.00 | 0.151±0.11 |
| BoN-A (pred) | 0.000±0.00 | 0.250±0.43 | 0.500±0.50 | 0.260±0.40 |
| SMC(decompose-C, pred) | **0.250±0.43** | 0.500±0.50 | 0.500±0.50 | 0.327±0.39 |
| *BoN-C (oracle)* | *0.000±0.00* | *0.500±0.50* | *0.000±0.00* | *0.184±0.13* |
| *BoN-A (oracle)* | *0.000±0.00* | *0.000±0.00* | *0.500±0.50* | *0.050±0.04* |
| *SMC(decompose-C, oracle)* | *0.000±0.00* | *0.250±0.43* | *0.000±0.00* | *0.412±0.35* |

**해석(결론 아님, 신호)**: mug는 tau_obj가 FK 근사 해상도(약 mm급 mesh 샘플링 오차) 이하라 Violation 판정 자체가 노이즈에 가깝습니다. 그럼에도 SMC(decompose-C, pred)만 CSR>0에 도달(0.250) — Base(A)/Base(C)/BoN 전부 0.000인 것과 대비됩니다. mug가 정말 "스티어링이 유의미하게 돕는" 사례인지, 아니면 4-seed 노이즈(각 seed 1개 샘플 중 1개가 우연히 통과)인지는 이 표만으로 판단 불가 — 시각화(`viz/mug_*.png`)와 함께 확인 필요.

---

## GT row 각주

전 쌍이 n_gt>=5(25분위수 보정) 규칙 적용 대상입니다. GT AvoidRate가 대략 0.67~0.75 근방에 몰려 있는 것은 **정의적 귀결**입니다(tau_obj 자체가 이 GT 분포의 25분위수라서, 그 분포 자체를 다시 Violation 기준으로 재는 GT row는 구조적으로 ~75% 근방에 수렴). mug만 0.667로 약간 낮은데, hard-case(sub-FK-resolution) 특성상 노이즈 폭이 더 큽니다.

---

## 진단 로그

### SMC resample/ESS 요약 (쌍당 smc_pred + smc_oracle × 4시드 = 8 run 평균)

| pair | n_resample 평균 | n_resample 범위 | boundary_steps 평균 |
|---|---|---|---|
| mug | 10.4 | 0–50 | 25.0 |
| wineglass | 5.6 | 4–8 | 11.0 |
| flashlight | 9.8 | 0–37 | 21.1 |
| trigger_sprayer | 8.4 | 4–16 | 22.2 |
| lotion_pump | 11.5 | 6–16 | 25.5 |

### no-clean-particle 비율 (BoN/SMC 선택 시 lexicographic rule의 fallback 발동 비율, main_table.json의 `no_clean_rate`)

가장 높은 셀: mug BoN-C(pred/oracle)=1.0, mug SMC(decompose-C, oracle)=1.0, lotion_pump BoN-C=0.75 — mug는 선택 단계에서 "무위반 particle"을 거의 못 찾음(hard-case 특성과 일관). 나머지 쌍은 대부분 0.0~0.25.

### [이상 신호] 미수집 항목

Phase 3 지침에 명시된 **"[중간 페널티 횟수 × 최종 Violation] 교차표"**와 **"contact 무위반인데 FK 위반 비율"**은 `phase3_main_grid.py`가 `smc_generate()`의 반환값 중 `log["r_tok_events"]`(particle별 중간 페널티 이력)를 저장하지 않아 **계산 불가**합니다. `n_resample`/`boundary_steps_count`/`ess_history`만 `phase3_smc_diagnostics.json`에 남아 있고, 위 표는 그 대체 요약입니다. 정확한 교차표가 필요하면 SMC 생성을 재실행하며 `r_tok_events`를 저장하도록 스크립트를 수정해야 합니다(재생성 없이는 복구 불가 — 이미 완료된 run의 raw 토큰 이력은 저장되지 않았음).

---

## 시각화

`scratch/main/viz/index.html` — 쌍별 {GT, Base(C) 대표 실패, SMC(decompose-C, pred) 대표 성공} 3-panel(2 시야각), 파랑=P1(target), 빨강=F_delta(avoid), 검정=hand FK link points.

flashlight/lotion_pump 등 gen_C 또는 smc_pred 풀에 원하는 조건(실패/성공)의 샘플이 없는 경우 대체 샘플로 표시되며, HTML 상단에 노란색 주의 문구로 표시됩니다.

---

## 전체 이상 신호 요약

1. **flashlight pred-마스크 전멸(CSR=0 전 방법)**: AvoidRate는 만점인데 SimSuccess(물리)가 0 — Avoid만 최적화되고 그립 안정성은 개선 안 된 패턴. 결론 없이 플래그.
2. **mug SMC(decompose-C, pred)만 CSR>0**: hard-case에서 유일하게 0이 아닌 셀. 4-seed 노이즈 가능성 있음, 결론 유보.
3. **lotion_pump: SMC(decompose-C)가 BoN-A보다 나쁨**: 스티어링이 항상 도움되는 게 아님을 보여주는 반례.
4. **N=4 (seed) 표본 크기**: BoN/SMC(decompose-C) 행 std가 0.0~0.5로 큼. 정량적 결론보다 방향성 참고용.
5. **SMC 진단 로그 미수집**(위 참조) — 향후 재실행 시 `r_tok_events` 저장 필요.
6. **GPU 인프라**: Gate 0 이후 세션 중간에 GPU 2가 외부(비관련) 프로세스로 점유되어 Track M을 GPU 3로 이전, 이후 두 thirdparty 패키지(csdf/pytorch_kinematics)의 editable install이 두 venv(main/.venv-isaacgym) 간 공유 소스 디렉터리를 통해 서로 빌드를 덮어쓰는 문제를 발견 — `.venv-isaacgym-thirdparty/`에 격리된 소스 복사본을 두어 해결(재현 가능한 영구 수정, 두 venv 모두 검증됨).
