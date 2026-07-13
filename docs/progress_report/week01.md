# 주간 진행 보고 (2026-06-22 ~ 2026-06-28)

## 1. 이번 주 개요

이번 주의 목표는 두 가지였다: (1) DextER(language-driven dexterous grasp generation
모델, Qwen2.5-0.5B 백본)를 로컬 GPU 환경에 올리고 제공받은 baseline 체크포인트가
정상적으로 학습되었는지 확인하는 것, (2) 그 위에서 진행할 연구 주제인 **negation
(회피 지시) steering**이 실제로 풀 만한 문제인지 — 즉 "이 연구를 왜 하는가"에 대한
근거를 데이터와 모델 행동 양쪽에서 직접 확인하는 것이다. 환경 구축과 baseline 검증은
이후 모든 실험이 신뢰할 수 있는 토대 위에서 이뤄지도록 하기 위한 선행 작업이고,
나머지는 본 연구의 동기(motivation)를 좁혀가는 과정이다.

## 2. 연구 배경

DextER는 자연어 지시("물건을 어떻게 잡아라")를 받아 grasp pose를 생성하는 모델이다.
그런데 학습 데이터가 거의 전부 **긍정 명령형**이라, "칼을 잡되 칼날은 피해라"처럼
특정 부위를 명시적으로 **회피**하라는 negation 지시를 잘 처리하지 못할 것이라는
가설을 세웠다. 이를 보완하기 위해 모델을 다시 학습시키지 않고, 생성(inference) 시점에
**SMC(Sequential Monte Carlo) steering**으로 "피해야 할 3D 영역(forbidden region)"에
contact가 닿는 particle의 weight를 낮춰 회피를 유도하는 방법을 검토하고 있다. forbidden
region의 출처는 OakInk의 part segmentation 데이터셋인 **OakBase**다.

이 방법이 의미를 가지려면 최소 두 가지가 사전에 성립해야 한다:
- OakBase의 part 영역과 DextER가 contact를 생성하는 3D 좌표가 같은 프레임을
  가리켜야 한다 (기술적 전제조건).
- 실제로 base 모델이 negation을 못 처리하는 사례가 충분히 있어야 한다 (연구
  동기 자체의 전제조건). 그렇지 않으면 steering으로 고칠 문제가 없다.

이번 주 작업은 이 두 전제조건을 순서대로 확인해 나간 과정이다.

## 3. 진행 내용

### 3.1 환경 구축 (2026-06-23~24)

4× NVIDIA TITAN RTX(Turing, sm_75) 서버에 Docker 없이 `uv` 기반으로 네이티브 설치를
진행했다. 저장소의 기본 빌드 설정(`TORCH_CUDA_ARCH_LIST="9.0 8.6 8.0"`)이 H100/A6000용이라
이 GPU에서는 CUDA 커널이 아예 빠지는 문제가 있어 `7.5`로 직접 override해야 했고, CUDA
extension(pointops, chamferdist, pytorch3d, csdf 등)들의 빌드 순서 문제(setuptools/torch가
설치되기 전에 그것들을 import하려는 chicken-and-egg 문제)도 해결했다.

### 3.2 Baseline 체크포인트 검증 (2026-06-23~24)

본 연구를 그 위에 쌓기 전에, 제공받은 `dexter_repo` 체크포인트가 논문 수치를 재현하는지
먼저 검증했다. 이 단계가 없으면 이후 실험에서 나오는 이상값이 "내 방법의 문제"인지
"baseline 자체의 문제"인지 구분할 수 없기 때문이다.

- **품질 지표(chamfer/cmap)**: 저장소 기본 평가 스크립트(`scripts/test.py`)가 논문보다
  2~3배 나쁜 수치를 냈는데, 원인은 DexGYS가 객체당 평균 33개의 valid GT grasp을
  허용하는데 기본 스크립트가 그중 하나만 비교하기 때문이었다. 모든 GT 후보에 대해
  Hungarian 매칭을 수행하는 `benchmark/dexgys/chamfer.py`로 다시 측정하니 논문과
  비교 가능한 수치(hand_chamfer_loss 1.5642, cmap_loss 0.0366)가 나왔다.
- **Isaac Gym 성공률**: 이 하드웨어(Turing + driver 535.288.01)에서 GPU PhysX가
  세그폴트를 일으키는 문제를 발견해 CPU PhysX로 전환하는 패치를 적용했다. 전체
  DexGYS 테스트셋(306개 객체, 9099개 grasp) 기준 **성공률 64.6%** 로, 논문 수치
  67%와 근접해 체크포인트와 평가 파이프라인이 정상임을 확인했다.

### 3.3 Negation steering을 위한 좌표 정합 확인 (2026-06-25)

본 연구의 첫 번째 전제조건, 즉 OakBase part 영역과 DextER의 contact 디코딩 좌표가
동일 프레임인지를 확인했다. 결과는 **identity(추가 변환 불필요)**:

- DextER 내부에서 point cloud는 raw 데이터(`xyzc.npy`)를 그대로 쓰고, centering/scale
  정규화/회전 변환이 전혀 없음을 코드 레벨에서 확인했다.
- OakBase part `.ply` 파일도 이미 같은 frame으로 정렬되어 저장돼 있어, 별도 변환을
  적용하면 오히려 정합이 깨짐을 실험으로 보였다(예: 가상 객체에 저장된 scale/rotation
  메타데이터를 재적용하면 extent가 망가짐).
- 4개 검증 객체(knife, trigger_sprayer×2, cylinder_bottle)에서 xyzc 포인트와 OakBase
  part 간 nearest-neighbor 거리가 bbox 대각선의 0.14~0.19%로, 메쉬 샘플링 noise
  수준임을 확인했다. 비대칭 part(blade, trigger, nozzle)까지 시각적으로 정확히
  일치해 회전 누락 가능성도 배제했다.

이 확인이 있어야 "OakBase part를 forbidden region으로 써서 SMC steering을 한다"는
전체 설계가 기술적으로 성립한다.

### 3.4 Base 모델의 negation 처리 능력 probe (2026-06-25~, 진행 중)

두 번째 전제조건, "실제로 base 모델이 negation을 못 처리하는 사례가 있는가"를
확인하기 위해 여러 객체에 대해 중립(A) / 회피 대상으로 직접 잡으라는 지시(B) /
회피 지시(C) 세 가지 프롬프트 조건으로 K=32 샘플씩 생성해 forbidden-region contact
비율(FRC) 등을 집계했다. 그런데 집계 수치만 보면 객체별로 양상이 들쭉날쭉해서 —
특히 일부 객체에서 수치가 직관과 다르게 나와서 — 실제로 무슨 일이 일어나는지
object mesh, contact token, 최종 grasp pose를 함께 시각화해서 직접 들여다봤다.
객체별로 양상이 상당히 다르게 나타났다:

- **knife**: 거의 모든 grasp이 일관되게 handle을 향해 생성되고, contact token과
  최종 grasp(action token)의 일관성도 괜찮아 보인다.
- **mug**: 가장 문제가 되는 케이스로 보인다. A/C 조건의 grasp을 보면 contact
  token은 대부분 body 위에 찍히는데, 실제 grasp pose는 handle 쪽을 향하는 경우가
  많다 — 학습 데이터에서 body를 잡는 케이스의 분포가 handle보다 훨씬 많아서
  생기는 현상으로 추정된다. 게다가 contact token이 mug에서 한참 떨어진 엉뚱한
  위치에 찍히는 경우도 적지 않게 나타난다. 노이즈가 한두 개 섞이는 정도는
  괜찮지만, 이 정도 빈도로 contact token이 엉뚱한 곳에 찍히거나 contact token과
  grasp이 서로 따로 노는 건 모델 자체의 문제보다는 실험(평가) 스크립트 쪽 문제일
  가능성도 있어서 원인을 더 파봐야 한다.
- **wineglass**: 지금까지 본 것 중 가장 깨끗한 케이스다. contact token과
  action token의 일관성이 좋고, stem(forbidden 후보)을 향하는 grasp 자체가
  학습 데이터에 적어 빈도는 낮지만 완전히 없는 건 아니라서 steering으로 그
  빈도를 바꿔볼 여지가 있어 보인다.

이 시각화 점검은 아직 진행 중이며, 정량 지표만으로는 드러나지 않던 문제(특히
mug의 contact-grasp 불일치)를 보여줬다. 다음 단계로는 이 불일치가 모델 자체의
한계인지 평가 스크립트의 버그인지를 먼저 구분해야 할 것 같다.

### 3.5 전체 데이터셋 기준 동기 재검증 (2026-06-26)

4개 객체 샘플만으로는 "knife가 특별한 경우인지, 우연인지"를 알 수 없어 DexGYSNet 전체
49,433개 guidance 텍스트(표본이 아니라 train+test 전체)를 직접 스캔해 검증했다.

- negation 키워드(avoid/without/not/prevent 등)가 등장하는 문장은 26건(0.053%)뿐이고,
  `don't`/`never`/`must not` 같은 정형화된 부정 표현은 데이터셋 전체에서 **단 한 번도**
  등장하지 않는다.
- 이 26건을 전부 직접 읽고 분류한 결과, 19건은 "떨어뜨리지 마라/흘리지 마라" 같은
  결과(outcome) 회피이고, **part를 명시적으로 회피하라는 진짜 compositional negation
  ("X는 잡되 Y는 피하라")은 5건(0.010%)뿐**이었다. 이 5건은 binoculars, bowl,
  flashlight, knife, mug 5개 카테고리에 1건씩만 분산돼 있다.
- 즉 knife 카테고리는 287개 scene·3,997개 guidance라는 큰 모수를 갖고 있음에도
  part-avoidance 학습 신호는 **단 1건**뿐이었다 — 3.4절에서 본 객체별 차이가
  우연이 아니라, negation을 일반화할 학습 신호 자체가 데이터 전체에 구조적으로
  부족하다는 데서 기인할 가능성을 뒷받침한다.
- 추가로 OakBase↔DexGYSNet join 커버리지를 카테고리 표기 차이(예: `pen`→`marker`)까지
  보정해 재측정한 결과 **98.2%** 로 확인되어(이전 추정 92%보다 높음), forbidden-region
  steering이 데이터셋 대부분에 적용 가능함도 함께 확인했다.

## 4. 종합 결론

이번 주를 통해 다음을 확보/관찰했다:

1. **기술적 전제**: OakBase part 좌표와 DextER의 contact 디코딩 좌표는 추가 변환 없이
   동일 프레임이다 → forbidden-region을 직접 가져다 쓸 수 있다.
2. **모델 행동 근거**: 정량 지표(FRC 등)만으로는 객체별 결과가 들쭉날쭉해서, contact
   token과 grasp pose를 직접 시각화해 확인했다. knife와 wineglass는 contact-grasp
   일관성이 좋아 steering을 적용해볼 만한 후보로 보이고, mug는 contact token이
   엉뚱한 위치에 찍히거나 grasp과 따로 노는 패턴이 자주 보여 — 모델의 진짜 한계인지
   평가 스크립트 문제인지 아직 구분하지 못했다.
3. **데이터 근거**: 학습 데이터 전체에 part-avoidance negation 패턴이 49,433건 중
   5건(0.01%)뿐이라는 구조적 공백을 확인했고, 이것이 모델이 negation을 일반화할
   신호가 거의 없다는 근거가 된다.

종합하면, knife/wineglass를 SMC 적용 후보로 두고 다음 단계를 진행하되, mug에서
발견된 contact-grasp 불일치는 원인을 먼저 규명할 필요가 있다.

## 5. 다음 주 계획

1. mug에서 발견된 contact token-grasp 불일치의 원인을 규명(모델 자체의 한계인지,
   평가 스크립트의 버그인지 구분).
2. knife/wineglass 후보에 대해 forbidden-region reward를 SMC particle weighting에
   실제로 구현.
3. part 경계(특히 작고 인접한 part 간) nearest-point 라벨링의 noise를 줄이기 위한
   margin 또는 k-NN 다수결 보정 설계.
4. 구현한 steering이 실제로 violation_rate를 낮추는지(=SMC가 작동하는지)를 3.4절과
   동일한 측정 프로토콜(FRC/leak_rate/CD/Con)로 재평가.