# grounding-network — s_phi part-grounding probe

negation steering(SMC)이 "이 3D 점이 금지된 part에 속하는가"를 inference에서
판정하기 위한 학습형 그라운딩 함수:

```
s_phi(p, y | PC) = sigmoid( <g_phi(f_PartField(p)), e_CLIP(y)> / tau )
```

- `f_PartField(p)`: frozen PartField triplane에서 임의 3D 점 `p`를 interpolation한
  per-point feature (448d)
- `e_CLIP(y)`: frozen CLIP(`openai/clip-vit-base-patch32`) text encoder가 만든
  part 이름 임베딩 (512d)
- `g_phi`: 유일한 학습 대상, 448→512(GELU)→512 MLP + 학습형 temperature `tau`
- supervision: OakBase part segmentation (k=5 최근접점 다수결 라벨)

**현재 상태: probe 학습·평가 SUCCESS, inference 인터페이스(`GroundingScorer`)까지
구현·검증 완료.** 다음 단계는 SMC steering 본체에 실제로 연결하는 것(N4 이후,
아직 미착수).

## 한눈에 보는 수치

| 단계 | 핵심 결과 |
|---|---|
| OakBase↔PartField 통합 정찰 | triplane 128×128×448, 임의 좌표 쿼리 함수(`sample_triplane_feat`) 기존 존재 확인 |
| feature 캐시 + go/no-go 게이트 | 1624/1649 객체 join 성공(98.5%), 게이트 **GO** (per-object 정규화 frame cross-object acc 95.8%) |
| probe 본학습 + 평가 | test macro AP **0.956**, mIoU@0.5 **0.834**, cross-category FPR@0.5 7.6%, ECE 0.019 → **SUCCESS** |
| inference 인터페이스 | 캐시 경로 vs 실시간 경로 불일치 <1e-3(fp16 양자화 수준), 실제 grasp contact 54/55(98.2%) GT 일치 |

## 문서 구성 (읽는 순서)

1. **[partfield-probe-recon.md](partfield-probe-recon.md)** — 착수 전 정찰.
   PartField가 DextER에 이미 통합돼 있는지, triplane에 임의 좌표를 쿼리하는
   길이 있는지, OakBase part 이름 체계가 어떤지, 학습 인프라에 뭘 재사용할 수
   있는지 코드를 직접 읽고 확인한 결과. *"이걸 만들 수 있는가?"*에 대한 답.
2. **[grounding-cache-and-gate.md](grounding-cache-and-gate.md)** — OakBase
   part label + PartField feature를 객체당 미리 계산해 캐싱하는 파이프라인
   (`src/dexter/data/oakbase_grounding.py`, `scripts/build_grounding_cache.py`)과,
   본학습에 들어가기 전 "PartField feature가 애초에 part를 구분할 만큼
   판별력이 있는가"를 확인한 go/no-go 게이트. *"본학습이 성공할 근거가
   있는가?"*에 대한 답 — **GO**.
3. **[grounding-probe-training.md](grounding-probe-training.md)** — 실제
   g_phi 학습(`scripts/train_grounding_probe.py`)과 5축 평가
   (`scripts/eval_grounding_probe.py`): per-part AP/IoU, cross-category 거부,
   calibration, paraphrase 강건성, 정성 시각화. *"학습된 probe가 실제로
   쓸만한가?"*에 대한 답 — **SUCCESS**, 단 자유형 paraphrase에는 취약해서
   향후 파서는 closed-set 선택으로 제약해야 함.
4. **[grounding-scorer-interface.md](grounding-scorer-interface.md)** — SMC가
   실제로 호출할 inference 인터페이스(`GroundingScorer`, 학습 캐시가 아니라
   PartField triplane을 객체당 1회 만들어 들고 있다가 임의 좌표를 쿼리)와 그
   검증(캐시 경로와의 일치성, off-surface 감쇠 거동, 처리량, 실제 grasp로
   end-to-end 스모크). *"SMC 코드에서 바로 불러 써도 되는가?"*에 대한 답 —
   된다, 사용 예시 코드 포함.

각 문서는 파일:라인 인용과 확인됨/불확실 구분을 유지한다. 이 README는 요약이고,
구체적 수치·근거·불확실한 부분은 위 문서를 참고할 것.

## 시각화

s_phi 예측을 OakBase 정답과 나란히 비교하는 인터랙티브 3D 뷰어(mug/knife/
flashlight/binoculars/teapot 5개 객체, part 선택 + threshold 슬라이더 + 불일치
강조 체크박스):
https://claude.ai/code/artifact/9fb2ffb2-2ccb-48fc-b490-3784f6ccebce

생성 스크립트: `scratch/grounding_viz/gen_viz_data.py` (데이터 추출) +
`scratch/grounding_viz/template.html` (뷰어).

## 코드/자산 지도

```
assets/grounding/
  part_name_canonical.json     # OakBase 67개 원문 part 이름 -> canonical/display (오타 정규화)
  category_part_vocab.json     # OakBase 29개 카테고리 -> canonical part 목록 (closed-set 파서용)
  excluded_objects.json        # 조사했으나 제외하지 않은/제외한 객체와 사유 (s20201 등)

src/dexter/data/oakbase_grounding.py   # join, k=5 라벨러, 캐시 빌더, PooledSplit, 배치 샘플러
src/dexter/models/probe/
  grounding_mlp.py              # g_phi (GroundingMLP)
  clip_text.py                  # frozen CLIP 텍스트 인코더 + 템플릿
  grounding_scorer.py            # GroundingScorer (inference 인터페이스)

scripts/
  build_grounding_cache.py      # 캐시 빌드 (1624개 객체, /root/data/grounding_cache)
  train_grounding_probe.py      # g_phi 학습 (checkpoints/grounding_probe_v0)
  eval_grounding_probe.py       # 5축 평가

checkpoints/grounding_probe_v0/  # 학습된 체크포인트 (git 미추적, checkpoint*/ gitignore)
```

## 선행 연구 (이 폴더 밖)

이 네트워크를 만들게 된 배경 — negation steering 동기, OakBase↔DextER 좌표
정합, 데이터셋 전수 조사 — 는 `docs/documents/`의
[oakbase-negation-steering.md](../oakbase-negation-steering.md),
[dataset analysis.md](../dataset%20analysis.md),
[base-negation-probe.md](../base-negation-probe.md)에 있다(이 폴더 안 문서들이
"이미 검증된 사실"로 인용하는 선행 문서들).
