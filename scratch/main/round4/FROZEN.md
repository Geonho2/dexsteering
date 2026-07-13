# FROZEN — Round 4 세팅 동결 선언

> R5 이후 무인 실행과 교수 컨펌의 기준. 아래 파이프라인/상수는 **변경 금지**. 물체별 상수 0개(물체 적응은 s_phi 기하의 고정 함수로만).

## 파이프라인 (headline)

1. LLM decompose (cache-first decomposer.py; rule-based -> hard fallback)
2. proposal p_theta(.|A): grip_prompt as prompt, k=16, T=4.0, top_k=50
3. R3a selection: gate(n_gate>=3) -> clean(min_dF_pred >= T1) -> argmax Q1
4. scoring: GT + tau_obj (frozen); CSR|SimSuccess|AvoidRate|FCR; GT row; mug hard-case separate

## 동결 상수 전수

| 상수 | 값 | 출처 라운드 | GT-free |
|---|---|---|---|
| `K_particles` | 16 | round1 | ✓ |
| `temperature` | 4.0 | round1 | ✓ |
| `top_k` | 50 | round1 | ✓ |
| `eps_tok_mm` | 10.0 | round2 | ✓ |
| `T1_threshold_mm` | 10.0 | round3.5 | ✓ |
| `N_gate_thresh` | 3 | round1 | ✓ |
| `intent_P1_thresh_mm` | 10.0 | round1 | ✗ (채점용 GT, leak 아님) |
| `C_A_contact_mm` | 5.0 | round1 | ✗ (채점용 GT, leak 아님) |
| `F_delta_delta_mm` | 5.0 | round1 | ✗ (채점용 GT, leak 아님) |
| `tau_obj_rule` | n>=5:25th pct; 2<=n<5:min; n<2:10mm | round1 | ✗ (채점용 GT, leak 아님) |
| `avoid_def` | NOT Violation (tau_obj continuous) | round1 | ✗ (채점용 GT, leak 아님) |
| `selection_rule` | R3a: gate->clean(T1)->max Q1 | round3 | ✓ |
| `selection_threshold` | T1 fixed 10mm (GT-free, pred F_delta) | round3.5 | ✓ |
| `Q1_cfg` | DEFAULT_Q1_CFG lambda_torque=10,m=8,mu=1,thres_contact=10mm,thres_pen=5mm | round3 | ✓ |
| `pen_thresh_isaac` | 0.001 | round1 | ✗ (채점용 GT, leak 아님) |
| `ESS_resample_thresh` | k/2 | round1 | ✓ |
| `s_phi_pred_thresh` | 0.5 | round1 | ✓ |
| `decomposer_model_target` | claude-opus-4-8, temperature=0 | round4 | ✓ |

## 물체별 상수 0개 자동 검사

- 상수 키에 무대 물체명이 등장하는지 검사 → offenders=[] → **PASS**.
- GT-free 아님으로 표시된 상수는 전부 **채점(평가) 전용**이며 inference 선택 단계엔 개입하지 않음(선택은 T1=10mm + s_phi pred, GT-free).

## oracle 변형

- selection uses GT avoid mask instead of s_phi pred (upper bound, starred); main table = pred

## main table 행

- GT
- Base(A)
- Base(C)
- BoN-C(R3a+T1)
- BoN-A(R3a+T1) [ours]
- BoN-A(oracle mask) [*]
- oracle-selection upper [headroom]
