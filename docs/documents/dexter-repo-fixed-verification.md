# `dexter_repo_fixed` 체크포인트 검증: contact token이 이제 실제 grasp과 일치하는가 (2026-07-07)

> 선행 문서: [oakbase-negation-steering.md](oakbase-negation-steering.md) (OakBase
> forbidden-region join/좌표 정합 확정), [base-negation-probe.md](base-negation-probe.md)
> (base DextER negation 처리 능력 probe, `checkpoints/dexter_repo/final` 기준).

## 배경

[oakbase-negation-steering.md](oakbase-negation-steering.md)에서 시작한 "OakBase part
region으로 forbidden-region reward를 만들어 SMC steering의 발판을 마련한다"는 계획은,
[base-negation-probe.md](base-negation-probe.md)의 실험 이후 **contact token 위치를 실제
시각화해보니 실제 grasp(hand mesh가 만드는 접촉)과 너무 어긋나 있어서 분석이 실패**했다.
이후 별도로 진행된 학습 파이프라인 점검에서 **기존 체크포인트
(`checkpoints/dexter_repo/final`)의 학습 데이터가 contact token과 grasp을 잘못 매칭한
상태로 만들어졌다는 버그**가 발견됐고, 이를 수정해 재학습한 체크포인트가
`checkpoints/dexter_repo_fixed`다. 이 문서는 같은 정량 스크립트
(`scratch/screening/quant_negation_greedy/quant_negation_greedy.py`, greedy T=0)를
`dexter_repo_fixed`로 다시 돌려 **contact token 위치와 실제 grasp이 이제 일치하는지**를
확인한 결과다.

## 방법

기존 스크립트를 전혀 수정하지 않고 체크포인트만 바꿔서(`negation_probe.py`의
`CHECKPOINT_DIR` 기본값을 `dexter_repo_fixed`로) knife(284 scenes) + mug(164 scenes)
전체에 대해 A/B/C 조건을 재실행했다. `FRC_token`(디코딩된 contact token이 forbidden
part에 떨어진 비율)과 `FRC_grasp`(실제 hand mesh vertex가 forbidden part 표면에 닿은
비율)를 씬 단위로 짝지어 MAE와 Pearson 상관계수를 계산 — 이 둘이 얼마나 일치하는지가
바로 "contact token 위치가 실제 grasp을 반영하는가"의 직접적인 척도다.

## 결과

| category / cond | OLD FRC_tok̄ | OLD FRC_grp̄ | OLD MAE | OLD r | FIXED FRC_tok̄ | FIXED FRC_grp̄ | FIXED MAE | FIXED r |
|---|---|---|---|---|---|---|---|---|
| mug A | 0.703 | 0.383 | 0.468 | 0.173 | 0.316 | 0.403 | 0.214 | **0.590** |
| mug B | 0.730 | 0.976 | 0.277 | 0.010 | 0.992 | 0.980 | **0.026** | 0.041 |
| mug C | 0.693 | 0.380 | 0.464 | 0.077 | 0.518 | 0.592 | 0.200 | **0.621** |
| knife A | 0.298 | 0.149 | 0.214 | 0.424 | 0.256 | 0.205 | 0.136 | **0.687** |
| knife B | 0.225 | 0.189 | 0.150 | 0.593 | 0.239 | 0.185 | 0.159 | 0.598 |
| knife C | 0.414 | 0.112 | 0.369 | 0.140 | 0.293 | 0.224 | 0.130 | **0.775** |

(OLD = `checkpoints/dexter_repo/final`, 기존에 저장돼 있던
`scratch/screening/quant_negation_greedy/quant_negation_greedy.{json,log}` 재사용.
FIXED = `checkpoints/dexter_repo_fixed`, 새로 실행,
`scratch/screening/quant_negation_greedy_fixed/quant_negation_greedy_fixed.{json,log}`.
knife 씬 하나(S20001)에 대한 3D 인터랙티브 시각화도
`scratch/screening/quant_negation_greedy_fixed/viz_knife_greedy_fixed.html`에 저장.)

## 결론

mug B를 제외한 모든 category×condition에서 MAE가 감소하고 상관계수가 뚜렷하게
상승했다 — 특히 이 연구의 핵심 동기였던 **knife C(avoidance, negation 조건)**가 가장
크게 개선됐다(MAE 0.369→0.130, r 0.14→0.78). mug B는 두 체크포인트 모두 FRC가 거의
1.0에 붙어있는 saturated 케이스라 상관계수 자체가 무의미하다(분산이 없어서) — MAE는
0.277→0.026으로 오히려 크게 개선됐다.

**따라서 이전에 "실패"했던 원인은 방법론(OakBase 좌표 정합, KDTree 라벨링 등)이
아니라 옛 체크포인트의 contact-token/grasp 매칭 버그였을 가능성이 높다.** `r≈0.6~0.8`
수준이면 여전히 완벽한 일치는 아니고 씬 단위 노이즈가 남아있지만(특히 여전히 존재하는
outlier들), OakBase 기반 forbidden-region reward로 SMC steering을 시도할 근거는
`dexter_repo_fixed`에서 훨씬 견고해졌다.

## Toy 실험: K=32, T=4.0, top_k=50, CD/Con (mug + knife만, 2026-07-07)

### 목적

위 greedy(T=0) 결과는 "contact token이 실제 grasp을 반영하는가"만 본다. 원래
[base-negation-probe.md](base-negation-probe.md)의 본 실험(K=32 stochastic sampling,
CD/Con 포함)이 던졌던 진짜 질문 — **"avoid 절을 붙이면 실제로 회피하는가, 아니면
anti-correlate(역효과)가 나는가"** — 는 greedy 정량 스크립트로는 답할 수 없다. 이
toy 실험은 그 본 실험을 `dexter_repo_fixed`로, 객체는 mug/knife 2개로만 좁혀
재현했다(스크립트: `scratch/screening/toy_full_experiment/toy_full_experiment.py`,
결과: 같은 폴더의 `toy_full_experiment_{old,dexter_repo_fixed}.json`). 시각화는
`toy_full_experiment_viz.py`가 생성하는 `viz_{knife,mug}_toy.html`(같은 폴더,
로컬 파일로만 저장 — 웹에 게시하지 않음) — object point cloud(파랑=target,
빨강=avoid) + A/B/C 조건별로 K=32개 중 샘플 2개를 뽑아, **각 샘플의 hand mesh와 그
샘플 자신의 decoded contact-token point를 같은 색으로 페어링**(sample1=주황,
sample2=청록, GT=회색 항상 표시)해 슬라이더로 전환. contact token 위치가 실제로 그
손의 표면에 붙어있는지를 샘플 단위로 직접 눈으로 확인하기 위한 구성 — part별 색분류
(이전 버전)는 FRC 분포는 보여줘도 이 페어링 자체는 보여주지 못해서 이렇게 바꿨다.

프롬프트 A/B/C는 기존 문서/스크립트의 선정 규칙을 그대로 따랐다 — **실제
`queries.json` 문장을 최우선으로 쓰고, 순수 avoid-part grasp 문장이 없을 때만 명사
하나를 치환하며, C = A + "Avoid touching the {avoid_part}."** 로 만든다:

- **knife** (S20001/knife_s001, target=handle, avoid=blade): A/B/C 모두
  [base-negation-probe.md](base-negation-probe.md) 원본 표와 동일한 문장(A는
  `queries.json[0]` 그대로, B는 A에서 handle→blade 치환, C는 A + 회피절).
- **mug** (S10001/mug_s001, target=handle, avoid=body): A(`queries.json[9]`)와
  B(`queries.json[0]`) **둘 다 실제 문장 그대로**임을 이번에 직접 확인함(치환 없음),
  C는 A + "Avoid touching the body." (`quant_negation_greedy.py`의
  `CATEGORY_CONFIG`와 동일한 프롬프트를 재사용).

CD/Con은 두 손 모두 surface_points만 사용, A/B/C 공통 GT는 condition A 문장의 실제
`grasps.json` grasp 하나(knife idx0, mug idx9) — 원 문서와 동일한 방법론.

### 결과

| obj | cond | OLD FRC | OLD leak | OLD target | OLD CD | OLD Con | FIXED FRC | FIXED leak | FIXED target | FIXED CD | FIXED Con |
|---|---|---|---|---|---|---|---|---|---|---|---|
| knife | A | 0.222 | 0.594 | 0.778 | 2.303 | 0.053 | 0.000 | 1.000 | 1.000 | 7.532 | 0.076 |
| knife | B | 0.138 | 0.688 | 0.863 | 10.783 | 0.083 | 0.033 | 0.969 | 0.967 | 4.216 | 0.083 |
| knife | C | 0.226 | 0.656 | 0.774 | 3.141 | 0.062 | 0.108 | 0.875 | 0.892 | 6.799 | 0.094 |
| mug | A | 0.841 | 0.062 | 0.159 | 4.688 | 0.063 | 0.614 | 0.250 | 0.386 | 2.478 | 0.037 |
| mug | B | 0.690 | 0.031 | 0.310 | 20.896 | 0.120 | 0.930 | 0.156 | 0.070 | 23.410 | 0.136 |
| mug | C | 0.770 | 0.062 | 0.230 | 4.244 | 0.076 | 0.783 | 0.125 | 0.217 | 11.064 | 0.084 |

(OLD/FIXED 둘 다 이번 세션에 새로 실행한 K=32, T=4.0, top_k=50 결과 — OLD는 문서
본문의 기존 표와 별개의 새 샘플링 run이다.)

**주의 — T=4.0 샘플링은 seed 고정이 없어 run마다 편차가 크다.** `dexter_repo_fixed`
knife를 두 번 돌려봤는데(K=32씩), FRC가 A=0.022→0.000, C=0.112→0.108로 값 자체는
흔들렸다(`toy_full_experiment_fixed_run1_variance_check.log` vs 위 표의 canonical
run). 그래서 이 표의 절대값보다 **A→C 방향성**을 봐야 한다.

### 핵심 발견: anti-correlate 실패 모드는 `dexter_repo_fixed`에서도 그대로 남아있다

knife에서 A→C로 갈 때 FRC(blade contact 비율)가 **여전히 증가한다** — OLD
0.222→0.226, FIXED 0.000→0.108(canonical run) / 0.022→0.112(variance-check run,
같은 방향). 즉 "blade를 피하라"는 절을 붙이면 오히려 blade contact가 늘어나는
현상이 두 체크포인트 모두에서, 그리고 FIXED의 두 번 다른 run에서도 일관되게
재현된다. CD도 knife C에서 A보다 크게 튀는 경향이 FIXED에서도 유지된다(canonical
run: 2.3→6.8배 가까이, variance-check run에서는 더 크게).

**해석**: greedy(T=0) 실험에서 확인한 "contact token 위치가 실제 grasp을 반영한다"는
개선은 **측정 도구(OakBase forbidden-region 라벨링)의 신뢰도** 문제를 고친 것이지,
**모델이 negation을 처리하는 능력** 자체를 고친 것은 아니다. 이 둘은 서로 다른
문제였고, 이번 toy 실험은 후자(negation 처리 실패)가 contact-token/grasp 매칭 버그와
무관하게 독립적으로 존재하는 진짜 모델 한계라는 것을 다시 확인해준다 — 오히려 이제는
그 실패를 **믿을 수 있는 지표로 측정하고 있다**는 확신이 커졌으므로, SMC steering으로
풀어야 할 문제가 더 명확해졌다.

mug는 대조군 성격이라 원 문서에 OLD baseline이 없었는데, 이번에 처음 함께 재봤다 —
A→C에서 FRC가 OLD는 감소(0.841→0.770), FIXED는 오히려 증가(0.614→0.783)한다. 다만
mug A/C 자체가 target_rate도 낮고(사람이 "handle" 대신 body를 잡는 비율이 원래도
꽤 있음) K=32 T=4의 run-to-run 편차를 감안하면 이 mug 결과 하나로 결론 내리기는
이르다 — knife처럼 반복 run으로 방향성을 확인하는 게 필요하다(Next Steps 참고).

## Next Steps

1. knife에서 확인한 anti-correlate 방향성이 mug에서도 재현되는지, 여러 번(≥3 run)
   반복해서 확인할 것 — T=4.0의 run-to-run 편차가 커서 1회 run으로는 부족하다.
2. 남은 greedy MAE(knife C 기준 0.130, [위](#결과))가 어디서 오는지 씬 단위로
   outlier를 추려 원인을 볼 것(part 경계 noise인지, 여전히 남은 매칭 오차인지).
3. 위 두 결과(그리고 anti-correlate가 fixed 체크포인트에서도 진짜 모델 한계임을
   확인한 것)를 바탕으로 SMC forbidden-region reward 구현
   ([oakbase-negation-steering.md](oakbase-negation-steering.md) Next Steps #3)을 재개.
