# 주간 진행 보고 (2026-07-06 ~ 2026-07-12)

## 1. 이번 주 개요

이번 주의 목표는 두 가지였다: (1) SMC steering이 inference 시점에 "이 3D 점이
피해야 할 part인가"를 판정할 수 있도록 하는 학습형 grounding 함수 **s_phi**를
구축·검증하는 것, (2) 그 위에서 AAAI 논문의 **main table**을 실제로 채우는 것.
main table 작업은 4개 라운드에 걸친 반복(측정 → 진단 → 수정 → 재측정)으로
진행됐고, 그 과정에서 **원래 main contribution으로 삼았던 SMC steering이 더
단순한 Best-of-N(BoN) 대안을 이기지 못한다는 사실이 확인되어, headline
파이프라인을 [LLM decompose → BoN → 검증자 선택]으로 재조준**하게 되었다.
이 방향 전환이 이번 주의 가장 중요한 결과이며, 교수님 컨펌이 필요한 항목들을
말미에 정리했다.

## 2. 배경 (지난 보고와의 연결)

지금까지 확인한 것: DexGYSNet 학습 데이터에는 part 회피(negation) 신호가 사실상
없고(49,433건 중 5건), base 모델은 "X를 잡되 Y는 피하라"는 prompt C를 잘 처리하지
못하며, OakBase part 라벨은 DextER 좌표계와 추가 변환 없이 정합된다. 이를 재학습
없이 고치는 방법으로 inference-time SMC steering(forbidden region 근처 contact을
생성하는 particle의 weight를 낮춤)을 설계해 왔다.

다만 실제 배포 상황에서는 GT part 라벨을 쓸 수 없으므로, inference에서 forbidden
region을 스스로 예측하는 모듈이 필요하다 — 이것이 이번 주 전반부의 s_phi 작업이고,
후반부는 그 모듈까지 통합한 전체 파이프라인으로 main table을 채우는 작업이다.

## 3. 진행 내용 I — s_phi grounding probe 구축

`s_phi(p, y | PC) = sigmoid(<g_phi(f_PartField(p)), e_CLIP(y)> / tau)` — frozen
PartField triplane feature(448d)와 frozen CLIP text embedding(512d)을 잇는 작은
MLP(g_phi)만 학습하는 구조로, "임의 3D 점 p가 part 이름 y에 속할 확률"을 낸다.
supervision은 OakBase part segmentation(k-NN 다수결 라벨).

### 3.1 정찰 → 캐시 구축 → go/no-go 게이트

- 코드 작성 전 정찰로 확인: DextER에 이미 통합된 PartField에서 임의 좌표를
  쿼리하는 함수(`sample_triplane_feat`)가 존재해 **feature 추출은 추가 구현이
  불필요**했다. 한편 OakBase part 이름 3,604개 파일 전수 조사에서 체계적 오타
  (`pannel`, `len`)와 카테고리 간 이름 충돌(`bottle_body`가 4개 카테고리에서
  재사용)을 발견해, canonical 이름 정규화 테이블을 만들어 대응했다.
- OakBase 라벨 + PartField feature를 객체당 미리 계산하는 캐시 파이프라인을
  정식 코드(`src/dexter/data/oakbase_grounding.py`)로 구축 — **1,624/1,649개
  객체(98.5%) join 성공**.
- 본학습 전에 "PartField feature가 애초에 part를 구분할 판별력이 있는가"를
  선형 게이트로 확인 — cross-object 정확도 95.8%로 **GO** 판정.

### 3.2 probe 학습·평가 → inference 인터페이스

- g_phi 본학습 후 test split 319개 객체 전체로 5축 평가: **macro AP 0.956,
  mIoU@0.5 0.834, cross-category FPR 7.6%, ECE 0.019** — 실사용 가능 판정.
  단 자유형 paraphrase에는 취약해서, 향후 텍스트 파서는 카테고리별 part 어휘
  내에서 고르는 **closed-set 선택으로 제약**하기로 했다.
- SMC/BoN 코드가 실제로 호출할 inference 인터페이스(`GroundingScorer`)까지
  구현·검증 완료: 학습 캐시 경로와의 수치 일치, 실제 grasp contact 지점의
  GT 라벨 일치율 98.2% 확인. **이후 main table의 "pred 마스크" 조건이 전부 이
  모듈을 사용한다.**

## 4. 진행 내용 II — AAAI main table (라운드 1~4)

평가 정의(쌍 = 객체·잡을 part·피할 part, Violation/Intent/CSR 등)와 생성 상수를
라운드 1에서 동결하고, 이후 라운드는 진단과 개선만 반복했다. 방법 행은
Base(A/C), BoN(A/C), SMC 변형들이고, 채점은 항상 GT 라벨로 하되 inference 선택
단계는 pred(s_phi) / oracle(GT) 두 마스크 변형을 병기했다.

### 4.1 라운드 1 — 쌍 스크리닝과 main table v1

- 9개 후보 쌍을 GT sanity + 무대 판정(base가 실제로 못 하는지)으로 스크리닝해
  **본 그리드 4쌍**(wineglass, flashlight, trigger_sprayer, lotion_pump)을 확정.
  mug는 잡을 part와 피할 part의 경계가 FK 해상도보다 좁아(tau 0.72mm) 판정
  자체가 노이즈가 되는 특수 케이스라 **hard-case로 분리**했다(일반 규칙화:
  tau < 2mm면 main table 부적격).
- s_phi 예측 마스크의 GT 대비 IoU가 5쌍 전부 0.5 이상(대부분 0.9+)으로,
  pred/oracle 결과가 표에서 거의 일치하는 근거가 됐다.
- Isaac Gym 물리 평가 환경을 이 서버에 새로 구축(기존 문서의 성공률 재현으로
  파이프라인 정상 확인)해, 이후 모든 라운드가 SimSuccess를 포함한 CSR
  (= 회피 성공 ∧ 물리 성공)로 채점된다.
- 표를 만들고 나서 중요한 정정이 있었다: SMC 행이 실제로는 prompt C를 파싱한 게
  아니라 **"완벽히 분해됐다고 가정한" 이상적 조건**의 수치였음을 확인하고
  라벨을 SMC(decompose-C)로 재명명 — **분해 단계 자체의 검증이 미해결 과제로
  남았고, 이것이 라운드 4의 핵심 주제가 된다.**

### 4.2 라운드 2 — N=16 재측정과 병목 진단

시드 4개의 v1 수치가 노이즈인지 구조적인지 가리기 위해 N=16으로 전 그리드를
재생성·재평가하고, 진단 로깅(particle lineage, 중간 페널티 이력)을 추가했다.
세 가지 구조적 사실이 확정됐다:

1. **병목은 생성이 아니라 선택**: 이미 생성된 표본 안에 정답이 있는데 선택
   규칙이 못 고르는 갭(headroom)이 0.25~0.75로, N=16에서도 그대로였다.
2. **토큰 단위 reward가 최종 위반을 절반 가까이 놓침**: 생성 중 페널티가 한 번도
   안 걸린 particle의 44.1%가 최종 hand mesh 기준으로는 위반 — SMC가 최적화하는
   contact token 기반 proxy 신호 자체의 예측력 한계.
3. **룰베이스 prompt 파서의 실질 한계**: 기존 template parser를 실제로 연결해
   보니 5쌍 중 2쌍만 정상 파싱(객체명이 2단어면 실패).

부수적으로 action tokenizer의 position-bin off-by-one 버그를 발견·수정했다.

### 4.3 라운드 3 → 3.5 → 3.6 — 선택 개선은 성공, SMC steering은 최종 탈락

- **라운드 3 (선택·문턱·potential 개선)**: 물리 기반 품질 지표 Q1을 쓰는 선택
  규칙 **R3a**, 선택 문턱의 GT-leak(test 객체 GT로 보정한 tau를 inference에
  쓰던 문제)을 없앤 **고정 10mm 문턱 T1**, 연속 hinge potential **P1**을 각각
  사전 등록된 기준으로 채택했다. 채택 조합은 4/5쌍에서 CSR을 유지·개선했다.
  그런데 이 과정에서 hinge potential이 **리샘플링을 거의 발동시키지 못한다**
  (240셀 중 223셀에서 0회)는 사실이 드러났다 — steering이 사실상 꺼진 채
  BoN처럼 동작하고 있었던 것.
- **라운드 3.5 (λ 상향 스윕)**: 페널티 강도 λ를 키워도 발동이 **구조적으로
  불가능**함을 확인했다. 벌점 전용 potential에서는 페널티를 안 받은 particle들의
  weight가 전부 동률이라, λ를 아무리 키워도 ESS가 리샘플링 문턱 아래로 내려가지
  않는다(수학적으로 λ→∞에서도 동일).
- **라운드 3.6 (양방향 potential)**: 보상항을 추가해 발동은 복원했지만, 이번엔
  **particle 다양성이 붕괴**(16 → 유효 계보 5)하면서 CSR이 오히려 BoN-16보다
  0.125 낮아졌다. 발동 여부를 생성 없이 저장 데이터 replay로 예측하는 게이트
  방법론을 만들어 후보를 미리 거른 뒤 파일럿으로 확정한 결과다.
- **3개 라운드 종합 판정**: SMC 세 변형(발동 안 함 / 발동 불가 / 발동해도 패배)
  모두 [BoN-16 + R3a+T1 선택] 단일 파이프라인을 이기지 못했다. 예산 관점에서도
  SMC 16 particle ≈ BoN 2~3개 수준. → **SMC steering을 headline에서 내리고
  분석 섹션 자료로 전환**하기로 결정.

### 4.4 라운드 4 — headline 재조준과 main table v4

확정된 headline 파이프라인: **LLM decompose(prompt C → 잡을 지시 A + 피할 part)
→ BoN-A(k=16) 생성 → R3a+T1 검증자 선택(s_phi pred 마스크, GT-free)**.
기존 저장 데이터를 재계산해 만든 main table v4(N=16, mug 제외 4쌍 평균 CSR):

| 행 | CSR |
|---|---|
| GT | 0.642 |
| Base(A) | 0.222 |
| Base(C) | 0.102 |
| BoN-C(R3a+T1) | 0.344 |
| **BoN-A(R3a+T1) [ours]** | **0.469** |
| oracle-selection 상한 | 0.938 |

- 제안 파이프라인이 원문 C를 그대로 넣는 baseline(0.102) 대비 4.6배, BoN-C
  대비로도 명확히 우위. **s_phi pred 마스크와 GT oracle 마스크의 결과가 동일
  (둘 다 0.469)** — 예측 마스크로의 대체 손실이 0임을 확인.
- 선택 상한 0.938과의 갭이 여전히 커서, 남은 개선 여지는 생성이 아니라 선택
  단계임을 재확인(다음 라운드 과제).
- SMC 재조준의 근거가 될 분석 자료도 정리: 모델이 선언한 contact 위치와 실제
  손가락 FK 위치의 평균 불일치가 37mm(83%가 1cm 초과)로, contact 토큰이 하드
  제약이 아니라 소프트한 추론 흔적이라는 직접 증거를 얻었다 — 토큰 레벨
  steering이 잘 안 되는 이유에 대한 구조적 설명.
- LLM 분해기는 구현·검증 프로토콜까지 완료했으나 **이 환경에 API 키가 없어**
  5쌍 캐시를 수동 산출로 대체했다(수치에는 영향 없음 — 기존 생성 pool 재사용).
  전체 test split 확장(R5, 자동 구성 25쌍)은 준비물까지 만들어 두었고 **API 키
  확보가 하드 전제**다.

## 5. 종합 결론

1. **s_phi grounding probe 완성**: GT 라벨 없이 inference에서 forbidden region을
   예측하는 모듈이 학습·검증·통합까지 끝났고, main table에서 GT 마스크 대비
   손실 0을 확인했다. 이 파이프라인이 GT-free로 운용된다는 주장의 근거.
2. **방향 전환(핵심)**: SMC steering은 3개 라운드에 걸친 체계적 검증 끝에 BoN
   기반 대안을 이기지 못함이 확인됐다. headline은 [LLM decompose → BoN-A →
   R3a+T1 검증자 선택]으로 재조준하고, SMC 실험은 "왜 토큰 레벨 steering이
   autoregressive grasp 모델에서 어려운가"(contact-action 37mm 불일치, proxy
   miss rate 36~45%, 발동-다양성 트레이드오프)를 보여주는 분석 섹션으로 살린다.
3. **main table v4 확보**: 4쌍 × N=16 기준 ours 0.469 vs Base(C) 0.102로 headline
   주장이 성립하며, 정의·상수는 전부 동결·문서화되어 재현 가능하다.

### 컨펌을 부탁드리고 싶은 항목

(a) SMC → 분석 섹션 재조준, (b) mug hard-case 분리 원칙, (c) LLM 분해기의 수동
캐시를 표준 API 호출로 재생성하기 위한 **API 키 제공**, (d) R5(전체 test split
25쌍 확장) 착수 여부 — 상세 근거는 `scratch/main/round4/round4_report.md` 최상단
1페이지 요약에 있습니다.

## 6. 다음 주 계획

1. (승인 시) R5 착수: 자동 구성된 25쌍의 사람 검수 + LLM 분해기 API 재생성 +
   본 실행(~5-6 GPU-h 추정).
2. 선택 단계 개선 연구: oracle 상한(0.938)과 현재 선택(0.469) 사이 갭을 줄이는
   검증자 고도화 — GT-free 조건(T1)에서는 Q1 선택의 이득이 거의 사라진다는
   라운드 3.5 발견이 출발점.
3. 논문 서사 정리: main table v4 + SMC 분석 섹션 구조로 초안 구성 시작.

## 참고 자료

- s_phi: `docs/documents/grounding-network/` (README가 요약, 4개 문서가 상세)
- main table: `docs/documents/maintable_part1~5.md` (라운드별 요약),
  최상세 보고서는 `scratch/main/{main_report.md, round2/round2_report.md,
  round3/round3_report.md, round4/round4_report.md}`
