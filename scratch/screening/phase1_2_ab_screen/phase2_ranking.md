# Phase 2 — A/B 스크리닝 결과 및 3번째 객체 추천

GPU 2에서 K=32, T=4.0, top_k=50, k-NN(k=5) part voting으로 4개 후보(wineglass,
mouse, teapot, power_drill) × A/B 조건 실행 완료. (knife/mug는 이미 확정이라
재실행하지 않음.)

## 결과 표

| 후보 | scene | target/avoid | FRC_A | FRC_B | gate(τ=0.2) | target_rate_A | target_rate_B | d̄(A→avoid) | overlap_AB | score* |
|---|---|---|---|---|---|---|---|---|---|---|
| **wineglass** | C14001 | stem/bowl | 0.557 | 0.958 | PASS | 0.417 | 0.010 | 0.046 | 0.023 | 0.534 |
| mouse | C51001 | body/control_buttons | 0.946 | 0.266 | PASS | 0.054 | 0.734 | 0.030 | 0.000 | 0.917 |
| teapot | C13001 | handle/lid | 0.032 | 0.054 | **FAIL** | 0.701 | 0.550 | 0.204 | 0.255 | 0.084 |
| power_drill | o27100 | grip/trigger | 0.338 | 0.279 | PASS(약함) | 0.296 | 0.285 | 0.119 | 0.313 | 0.533 |

*score = FRC_A + overlap_AB − d̄(A→avoid) (gate 통과 후보만 유효)

시각화: `viz_{candidate}.png` (A vs B 3D contact scatter, 파란=target, 빨강=avoid)

## 핵심 발견

1. **wineglass가 유일하게 "방향이 맞고 강한" 신호다.** A(중립, stem 잡기)에서도 이미
   55.7%가 bowl(avoid)에 떨어지고, B(bowl 잡기로 교체)에서는 95.8%까지 깨끗하게
   redirect된다 — gate를 가장 분명하게 통과하면서 FRC_A 자체도 knife(0.000)보다
   훨씬 높은 baseline 충돌을 보여준다. negation(C)이 고칠 "실제 문제"가 이미
   존재한다는 뜻.

2. **mouse는 점수가 가장 높지만(0.917) 방향이 뒤집혀 있어 신뢰할 수 없다.**
   FRC_A(0.946) > FRC_B(0.266) — "body를 잡으라"고 했는데 buttons를 더 많이
   건드리고, "buttons를 잡으라"고 했는데 body를 더 많이 건드린다(target_rate_B=
   0.734). part geometry를 직접 확인해보니 `mouse_control_buttons`가 마우스
   **윗면 셸 전체**(z∈[0.0127, 0.0585], 24103 vertex)를, `mouse_body`가
   **아래쪽 섀시 전체**(z∈[-0.0585, 0.0127], 39897 vertex)를 차지한다 — 즉 이
   두 "part"는 손가락으로 잡는 위치 기준의 target/avoid 구조가 아니라 거의
   상/하 셸 분할에 가깝다. score 공식을 그대로 믿으면 안 되는 사례
   — **판단이 애매해서 멈춤. 추가 검증 없이 backup으로 추천하지 않는다.**

3. **teapot은 gate 자체를 실패한다** (FRC_B=0.054, B가 lid로 거의 redirect 못
   함 — target_rate_B=0.550으로 handle 의존이 여전히 강함). 1차 실험의
   trigger_sprayer/cylinder_bottle과 같은 "ignore" 패턴. 제외.

4. **power_drill은 gate를 약하게 통과하지만 A/B 차이가 거의 없다**
   (target_rate_A≈target_rate_B≈0.29, FRC_A≈FRC_B≈0.3) — 두 프롬프트가 사실상
   같은 grip+trigger 혼합 grasp을 만든다는 뜻. "trigger 회피"라는 의미는
   강력하지만 모델이 grip/trigger를 텍스트로 잘 구분하지 못해 음성 실험에서
   informative한 차이를 보여줄지 불확실하다. n=8도 작다.

## 추천

- **3번째 테스트 객체: wineglass (stem/bowl), scene=C14001**
  근거: gate 통과 + FRC_A(0.557)가 이미 knife보다도 높은 baseline 충돌을
  보여줌(default 파지와 직접 충돌) + A/B 둘 다 queries.json 실제 문장(치환 없음)
  + n=22로 1차 4개 객체보다 일반화 여지도 있음.
- **백업**: 명확한 1개를 추천하기엔 애매함(위 3번 항목). 굳이 고른다면
  **power_drill**(grip/trigger) — 안전-회피라는 의미가 가장 강하고 gate를
  통과는 하지만, A/B 차이가 작아 1차 probe에서 "informative 실패"를 보여줄지는
  불확실. **mouse는 추천하지 않음** — 점수는 가장 높지만 part 구조 자체가
  음성 실험이 가정하는 "잡는 곳 vs 피하는 곳" 구도와 맞지 않을 가능성이 커서,
  추가로 다른 mouse 인스턴스나 part 경계를 다시 확인하기 전엔 backup으로
  쓰지 않는 게 안전하다.

## 재현

`/workspace/dexter/scratch/screening/ab_screen.py` — Phase 0 enumeration
(`/workspace/dexter/scratch/screening/phase0_shortlist.md` 생성 스크립트는
인라인으로 실행, 별도 저장 안 함), `phase1_ab_results.json`, `viz_*.png`.
모델/ECoT 트릭/sampling 설정은 1차 실험 스크립트(`negation_probe.py`, 세션
scratchpad)를 import해서 재사용.
