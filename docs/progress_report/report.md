# s_phi Part-Grounding Network 구축 보고 (2026-07-08)

## 1. 배경

이전 보고에서 확인했듯, negation(회피) 지시를 처리하기 위해 모델을 재학습하지 않고
inference 시점에 SMC steering으로 "피해야 할 3D 영역"에 닿는 particle의 weight를
낮추는 접근을 취하고 있다. 이 steering의 reward는 "이 3D 점이 금지된 part에 속할
확률"을 필요로 하는데, inference에서 OakBase의 GT part label을 직접 참조하는 것은
test-time leakage이다. 이번 기간의 작업은 이 확률을 학습된 함수로 대체하는 것,
즉 **grounding 함수 s_phi를 설계·학습·검증**하는 것이었다:

```
s_phi(p, y | PC) = sigmoid( <g_phi(f_PartField(p)), e_CLIP(y)> / tau )
```

`f_PartField`(frozen PartField encoder가 만드는 임의 3D 점의 국소 feature)와
`e_CLIP`(frozen CLIP text encoder가 만드는 part 이름 임베딩)은 고정하고, 이 둘을
잇는 작은 MLP `g_phi`와 temperature `tau`만 학습한다. 이렇게 하면 inference에서는
GT part label을 전혀 참조하지 않고도 forbidden region을 판정할 수 있다.

## 2. 진행 내용

작업은 "이게 가능한 설계인가" → "데이터가 준비됐는가" → "실제로 학습되는가" →
"SMC가 갖다 쓸 수 있는 형태인가" 순서로 진행했다.

**(1) 실현 가능성 정찰.** PartField는 이미 DextER 인코더로 통합되어 있었고,
조사 결과 triplane(128×128×448)에서 임의의 3D 좌표를 bilinear interpolation으로
조회하는 함수가 이미 코드베이스에 존재해 `f_PartField(p)`를 추가 구현 없이 확보할
수 있음을 확인했다. 다만 PartField 내부 좌표 정규화가 "입력이 이미 [-1,1] 범위"라는
고정 가정일 뿐 객체별로 적응하지 않는다는 점을 발견했는데, DextER의 raw 좌표를 그대로
넣으면 물체가 그 범위의 약 11%만 채우는 것으로 나타나 — 객체마다 bounding box 기준으로
다시 정규화해서 넣는 편이 유리하다고 판단했다(3항에서 실측으로 확인). 아울러 OakBase의
part 이름 67종을 전수조사해 오타 2건을 정정하고 CLIP 입력에 적합한 자연어 표현으로
정리했다.

**(2) 학습 데이터 구축과 go/no-go 게이트.** OakBase part label(점마다 k=5 최근접점
다수결로 라벨링)과 PartField feature를 객체당 미리 계산해 캐싱하는 파이프라인을
구현했다. 전체 1,649개 후보 객체 중 1,624개(98.5%)가 성공적으로 매칭되어, 이전
보고에서 표본으로 측정했던 커버리지(98.2%)와 사실상 일치함을 재확인했다. 본격적인
학습에 앞서 "PartField feature가 애초에 part를 구분할 만한 판별력이 있는가"를
저비용 선형 분류기로 먼저 점검했다: 객체 내부 판별 정확도 99.85%, **서로 다른
객체 간 일반화(cross-object) 정확도 95.8%**로 GO 판정을 내렸다. 이 단계에서
"객체별 재정규화가 필요하다"는 (1)의 가설도 실측으로 확인됐다 — 정규화 없이는
같은 지표가 81.2%에 그쳤다.

**(3) g_phi 학습 및 평가.** PartField와 CLIP은 고정한 채 작은 MLP(448→512→512)와
temperature만 학습했고, 같은 part(positive) / 같은 객체의 다른 part(negative) /
아예 무관한 카테고리의 part 이름(negative)을 섞은 대조학습으로 18 epoch 만에
조기수렴했다. 보지 못한 319개 test 객체에서 **macro AP 0.956, mIoU@0.5 0.834**를
얻었고, 카테고리와 무관한 이름을 질의했을 때 오탐율은 7.6%, calibration error(ECE)는
0.019로 사전에 정한 성공 기준(AP≥0.90, ECE≤0.05)을 통과했다. 한 가지 유의미한
한계도 발견했는데, part 이름을 카테고리 맥락 없는 추상적 표현("the grip" 등)으로
바꿔 질의하면 AP가 크게 하락했다 — 이는 CLIP 임베딩 공간 자체의 한계로 보이며,
추후 지시문 파서는 자유형 텍스트 생성이 아니라 **사전 정의된 66개 part 이름 중에서
선택하는 closed-set 방식**으로 설계해야 한다는 결론으로 이어졌다.

**(4) SMC용 inference 인터페이스.** 학습에 쓴 캐시는 고정된 10,000개 점에 대해서만
feature를 갖고 있어 SMC가 실제로 판정해야 할, 디코딩된 임의의 contact 좌표에는 쓸 수
없다. 이를 위해 객체당 PartField forward를 한 번만 수행하고 triplane을 유지한 채
임의 좌표를 반복 조회하는 인터페이스를 구현했다. 학습 때 쓴 캐시 경로와 이 실시간
경로의 점수가 수치적으로 일치함(오차 1e-3 이내, 캐시의 fp16 저장에 따른 양자화
수준)을 확인했고, 실제 DextER가 생성한 grasp의 contact 55개 중 54개(98.2%)가
OakBase 정답과 일치함을 end-to-end로 검증했다. 표면에서 거리에 따라 점수가 어떻게
변하는지도 측정했는데, 5mm 이내에서는 완만히 감소하지만 칼날처럼 얇은 part는 15mm
근방에서 급격히 무너지는 비단조 구간이 있어, SMC reward를 단순 threshold 하나로
설계하기보다 표면 근접 거리 정보를 함께 고려할 필요가 있음을 확인했다.

## 3. 종합 결론

s_phi 구축의 네 단계(실현 가능성 → 데이터/게이트 → 학습/평가 → inference 인터페이스)를
모두 마쳤고 각 단계의 성공 기준을 통과했다. 특히 (a) 객체별 좌표 정규화가 이론적
우려가 아니라 실측으로 유의미한 성능 차이(81.2% vs 95.8%)를 만든다는 점, (b) part
이름의 표현 방식에 따라 성능이 크게 갈려 향후 파서 설계를 제약해야 한다는 점은
이번 기간에 새로 얻은, 다음 단계 설계에 직접 영향을 주는 결론이다. s_phi는 이제
SMC 코드에서 바로 호출 가능한 형태로 준비되었다.

## 4. 다음 단계

1. s_phi를 SMC particle weighting(forbidden-region reward)에 실제로 연결.
2. 지시문에서 회피 대상 part를 추출하는 파서를, 자유형이 아닌 closed-set part
   이름 선택 방식으로 설계.
3. off-surface 비단조 감쇠를 반영한 reward 함수 설계(거리 기반 보정 포함).
4. steering 적용 전/후로 이전 보고의 측정 프로토콜(FRC/leak-rate)을 다시 돌려
   실제로 violation이 줄어드는지 확인.
