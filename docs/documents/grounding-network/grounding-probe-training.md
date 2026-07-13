# s_phi grounding probe 본학습 + 평가 (2026-07-08)

> 선행 문서: [grounding-cache-and-gate.md](grounding-cache-and-gate.md) (게이트 GO 판정,
> 캐시 위치/포맷), [partfield-probe-recon.md](partfield-probe-recon.md) (권장 파일 구조,
> CLIP 사용 방침). 캐시(`/root/data/grounding_cache`, 1624객체)와 canonical 테이블은
> 재사용, 재생성하지 않았다.

## Pre-step — s20201(knife) 조사 결과

게이트 체크에서 cross-object 정확도 0.459(최저치)로 나왔던 `s20201`(`knife_s201`)을
조사했다:

- **좌표 정합**: `xyzc` → OakBase part 최근접점 평균 거리 0.000184(bbox 대각선의
  0.09%) — [oakbase-negation-steering.md](../oakbase-negation-steering.md)에서 검증된
  다른 4개 객체(0.14~0.19%)와 동일 수준. **정합 문제 없음(확인됨)**.
- **라벨 분포**: `knife_blade` 78.6% / `knife_handle` 21.4% — knife 287개 인스턴스
  중 blade 비율 기준 **97.5 백분위**. blade 길이 0.154m vs handle 길이 0.048m로,
  다른 knife보다 blade가 훨씬 길고 handle이 훨씬 짧은 극단적 형상.
- `xyzc` vs OakBase part overlay 시각화(z-y 평면, `scratch/grounding_gate/s20201_overlay.png`)에서
  두 소스가 완전히 일치함을 육안으로 확인.
- **결론**: 라벨링/정합 버그가 아니라 **진짜 geometric outlier**. 게이트의 낮은
  cross-object 정확도는 이 개체가 knife 카테고리 내에서 형상적으로 크게 벗어난
  out-of-distribution 사례이기 때문으로 해석. → **exclusion 없이 포함 유지**
  (`assets/grounding/excluded_objects.json`의 `investigated_not_excluded`에 사유 기록).

## 구현물

- `src/dexter/models/probe/grounding_mlp.py` — `GroundingMLP`(448→512 GELU→512,
  L2-normalize, 학습 가능한 `log_tau`). `score_logits`/`score`가
  `<g_phi(f(p)), e_CLIP(y)>/tau`를 계산(SigLIP 스타일 pairwise sigmoid — 클래스 집합에
  대한 softmax가 아니라 open-vocabulary (point, text) 쌍 단위 쿼리이므로).
- `src/dexter/models/probe/clip_text.py` — frozen `transformers.CLIPModel`
  (`openai/clip-vit-base-patch32`) 로더, 4종 템플릿, canonical table의
  `display`("the X of a Y")를 파싱해 템플릿에 꽂는 `render_templates`, 66개
  canonical 이름 × 4템플릿 = **264개** 텍스트 임베딩을 학습/평가 시작 시 1회
  계산해 재사용하는 `precompute_text_embeddings`(원문 67개가 아니라 canonical
  dedup 후 66개 기준 — camera 오타 병합 1건으로 1개 절약).
- `src/dexter/data/oakbase_grounding.py`에 추가:
  `PooledObject`/`PooledSplit`/`load_pooled_split`(캐시를 agreement≥0.8로 필터링해
  RAM에 전부 적재), `GroundingPairBatcher`(positive/within-object negative/
  cross-category negative 배치 샘플링).
- `configs/probe/grounding_probe.yaml`, `scripts/train_grounding_probe.py`(순수
  PyTorch 루프, HF Trainer 미사용), `scripts/eval_grounding_probe.py`(평가 1-5 전부).
- 체크포인트: `checkpoints/grounding_probe_v0/`
  (`model_best.pt`, `model_final.pt`, `config.yaml`, `history.json`,
  `val_obj_ids.json`, `calibration.json` — 3.8MB 전체).

## 학습

### 데이터/배치 구성 (사전 결정 그대로 구현)

- train split 1305개 객체(agreement≥0.8 필터, `s20201` 등 exclusion 없음 —
  `excluded_objects.json`의 `excluded`는 현재 빈 딕셔너리).
- 배치(`batch_size=1024`, `cross_category_frac=0.15`): positive/within-object
  negative가 나머지 85%를 1:1로 채우고, 15%는 해당 객체 카테고리에 구조적으로
  없는 part 이름(cross-category negative)으로 채움. 텍스트는 canonical
  `display` 문자열을 4종 템플릿으로 스텝마다 랜덤 augment.
- Loss: per-point BCE(`binary_cross_entropy_with_logits`, logits는 이미
  `/tau` 적용됨). Optimizer AdamW(lr 1e-3, wd 0.01), `CosineAnnealingLR`
  (`T_max = max_epochs(50) * steps_per_epoch(200)`).
- val = test split 319개 중 무작위 20%(64개, seed 고정) — **오직 early-stopping
  모니터용**. 최종 평가(아래 Task 1-5)는 test split 319개 전체를 사용(사전 결정
  사항 그대로 — val이 최종 평가 집합에 포함되는 것은 의도된 설계).

### 학습 곡선

`max_epochs=50`, `early_stopping_patience=5`로 설정했으나 **18 epoch(0-17)만에
조기 종료**됨(epoch 12 이후 5 epoch 연속 개선 없음):

| epoch | train_loss | val_macro_ap | tau |
|---|---|---|---|
| 0 | 0.3506 | 0.8634 | 0.0590 |
| 1 | 0.2332 | 0.9145 | 0.0489 |
| 2 | 0.1853 | 0.9289 | 0.0415 |
| 3 | 0.1583 | 0.9399 | 0.0361 |
| 4 | 0.1387 | 0.9334 | 0.0319 |
| 5 | 0.1244 | 0.9382 | 0.0287 |
| 6 | 0.1163 | 0.9441 | 0.0261 |
| 7 | 0.1074 | 0.9397 | 0.0241 |
| 8 | 0.1043 | 0.9432 | 0.0224 |
| 9 | 0.0976 | 0.9393 | 0.0210 |
| 10 | 0.0954 | 0.9462 | 0.0198 |
| 11 | 0.0915 | 0.9408 | 0.0188 |
| **12** | **0.0884** | **0.9466 (best)** | 0.0179 |
| 13-17 | 0.0868→0.0787 | 0.9390→0.9377 | 0.0172→0.0150 |

`model_best.pt` = epoch 12 (`val_macro_ap=0.9466`). 학습된 `tau`는 초기값
0.07에서 0.0179까지 계속 줄어듦(모델이 점점 더 날카로운/확신에 찬 스코어 분포로
수렴) — 50 epoch까지 다 돌리지 않고도 이미 성공 기준을 크게 상회해 조기 종료.

## 평가 (test split 319개 객체 전체)

평가 방법론: 카테고리별로 그 카테고리에 valid한 canonical part 각각에 대해
"이 점이 이 part다(1) vs 같은 카테고리 내 다른 part다(0)" one-vs-rest pool을
구성(`build_eval_pairs`), part별 AP/IoU를 계산 후 매크로 평균. (cross-category,
즉 아예 무관한 카테고리와의 구분은 별도로 Task 2에서 다룸.)

### Task 1 — per-part macro AP + mIoU@0.5

**macro AP = 0.9561, macro IoU@0.5 = 0.8336** (26개 카테고리, 66개 part-카테고리 쌍).

카테고리별 요약(AP 내림차순 일부):

| category | n_parts | mean AP | mean IoU@0.5 |
|---|---|---|---|
| frying_pan / pincer / scissor / screwdriver | 2 | 0.999+ | 0.91-0.997 |
| squeeze_tube / hammer / toothbrush | 2 | 0.997-0.999 | 0.75-0.96 |
| knife | 2 | 0.9912 | 0.9391 |
| lotion_bottle | 1 | 0.9894 | 0.9417 |
| headphones / eyeglasses | 3 | 0.985-0.986 | 0.93-0.97 |
| game_controller | 2 | 0.9849 | 0.8806 |
| marker / camera | 3 | 0.969-0.973 | 0.84-0.86 |
| mug | 2 | 0.9543 | 0.9034 |
| teapot | 4 | 0.9457 | 0.7757 |
| power_drill | 5 | 0.9095 | 0.8358 |
| **binoculars** | 2 | **0.8621** | 0.6886 |
| **bottle** | 3 | **0.8150** | 0.6484 |

(전체 26개 카테고리 수치는 `docs/documents/grounding-network/grounding_probe_eval_assets/eval_results.json`
`task1_ap_iou.category_summary`에 있음.)

가장 낮은 개별 part: `drill_trigger`(power_drill, AP 0.587, n_pos=173/9939 —
극도로 희소한 part), `bottle_handle`(bottle, AP 0.646, n_pos=763/99550, bottle
카테고리 57개 인스턴스 중 소수만 handle 보유 — [grounding-cache-and-gate.md](grounding-cache-and-gate.md)
에서 확인한 "8/29 카테고리는 인스턴스마다 part 구성이 다르다"는 사실과 일치),
`eyepiece`(binoculars, AP 0.759 — 아래 정성 분석 참고).

### Task 2 — cross-category negative rejection

각 test 객체당 그 카테고리에 구조적으로 없는 canonical part 이름 최대 3개를
질의(957개 질의, 총 9,549,162개 point-query 쌍):

- **mean score = 0.0825** (무관한 part 질의 시 평균 점수가 0에 가까움 — 좋은 신호)
- **FPR@0.5 = 0.0763** (7.6%만 threshold 0.5를 넘음)

학습 시 cross-category negative를 배치의 15%로 명시적으로 넣은 설계가 test-time
거부 능력으로 잘 전이됨을 확인.

### Task 3 — calibration

- **ECE (보정 전, 원래 학습된 tau) = 0.0188** — 이미 상당히 잘 보정돼 있음.
- val 64개 객체에서 temperature scaling(`tau_calib`) 적합 → **tau_calib = 1.147**.
- **ECE (보정 후, test) = 0.0198** — 보정 전보다 미세하게 **악화**됨(0.0188→0.0198).
- reliability diagram(`grounding_probe_eval_assets/reliability_diagram.png`):
  보정 전 그래프가 이미 대각선에 가깝고(약한 under-confidence 경향 — 특정 신뢰도
  구간에서 실제 정확도가 예측 신뢰도보다 살짝 높음), temperature scaling이 이를
  거의 바꾸지 못함.
- 두 값 모두 성공 기준(≤0.05)을 여유 있게 통과하므로 판정에는 영향 없으나,
  **temperature scaling 단계가 이번 체크포인트에서는 실질적 개선을 주지 못했다는
  점은 있는 그대로 기록**한다(val 64개 객체라는 작은 표본 크기, 혹은 애초에 모델이
  BCE로 직접 학습되어 이미 잘 보정된 상태였을 가능성). `tau_calib=1.147`은
  `checkpoints/grounding_probe_v0/calibration.json`에 `tau_trained`(0.0179)와
  함께 저장.

### Task 4 — paraphrase robustness (knife/mug/teapot/binoculars/flashlight)

canonical 텍스트 대비 3종 수동 paraphrase의 평균 AP를 비교(전체 12개 part,
`docs/documents/grounding-network/grounding_probe_eval_assets/eval_results.json`
`task4_paraphrase_robustness`에 전체 수치):

| part | ap_canonical | mean_ap_paraphrase | drop |
|---|---|---|---|
| knife_blade | 0.9962 | 0.9925 | +0.004 |
| **knife_handle** | 0.9848 | 0.7495 | **+0.235** |
| mug_body | 0.9923 | 0.9832 | +0.009 |
| **mug_handle** | 0.9084 | 0.7030 | **+0.205** |
| teapot_body | 0.9831 | 0.7951 | +0.188 |
| **teapot_handle** | 0.9573 | 0.3480 | **+0.609** |
| teapot_lid | 0.8950 | 0.5979 | +0.297 |
| teapot_spout | 0.9840 | 0.7172 | +0.267 |
| **eyepiece** | 0.7588 | 0.4031 | **+0.356** |
| objective_lens | 0.9557 | 0.9642 | -0.009 |
| bulb_and_reflector | 0.9182 | 0.6705 | +0.248 |
| flashlight_handle | 0.9270 | 0.9281 | -0.001 |

**평균 AP 하락폭 = 0.201** (12개 part 평균). 패턴이 뚜렷하다: paraphrase가
카테고리 단어를 유지하거나 part를 직접적으로 지칭하면(`"knife blade"`,
`"flashlight handle"`, `"the front light head"`) AP가 거의 유지되지만,
**카테고리 맥락 없이 추상적/기능적으로 표현하면**(`"the grip"`, `"the part you
hold"`, `"the cover"`, `"the eye lens"`) **AP가 극적으로 무너진다**
(`teapot_handle`의 `"the grip"` → AP 0.037, `"the part you hold"` → AP 0.054 —
거의 무작위 수준). 이는 CLIP 텍스트 임베딩 자체가 카테고리 문맥이 없는 짧은
기능적 구절("grip", "the part you hold")을 다른 물체의 유사 개념과 잘 구분하지
못하기 때문으로 보인다(g_phi/probe의 결함이라기보다 CLIP 임베딩 공간의 한계).

### Task 5 — 정성 시각화 (negation census clean 사례 5건)

`docs/documents/grounding-network/grounding_probe_eval_assets/heatmap_{obj_id}.png`:

| obj_id (category) | y_neg | mean score | 육안 평가 |
|---|---|---|---|
| s20231 (knife) | knife_blade | 0.536 | **정확**: blade 영역(긴 얇은 부분)만 밝게, handle은 완전히 어둡게 분리됨 |
| s10169 (mug) | mug_handle | 0.084 | **정확**: handle 스트립만 밝게, body 전체는 어둡게 — 매우 깨끗한 분리 |
| o23101 (flashlight) | bulb_and_reflector | 0.468 | **정확**: 헤드(구근형) 부분만 밝게, handle 원통은 완전히 어둡게 |
| o42117 (binoculars) | objective_lens | 0.841 | 부분 정확: eyepiece 원형 테두리는 정확히 어둡게(=objective_lens 아님) 구분되지만, 몸통 전체가 objective_lens로 밝게 나옴 — binoculars는 part가 2개(eyepiece/objective_lens)뿐이라 OakBase 원본 라벨 자체가 "eyepiece가 아니면 전부 objective_lens"인 이분법이라 이 결과가 반드시 오류는 아님(Task1의 낮은 eyepiece AP=0.759와 일관) |
| s12184 (bowl) | bowl_body | 0.980 (전부 threshold 이상) | **구조적 한계**: OakBase bowl은 part가 `bowl_body` 1개뿐이라 "contents"에 대응하는 부분이 아예 없음(포인트클라우드 자체가 그릇 고체 표면만 샘플링하고 내용물은 샘플링하지 않음). 이 negation 유형은 part-segmentation 기반 grounder로는 원천적으로 답할 수 없는 사례 — probe 버그가 아니라 **coverage gap**으로 기록 |

## 성공 판정

**판정: SUCCESS → s_phi 인터페이스 확정 단계(N4)로 진행**

- test macro AP = **0.9561 ≥ 0.90** ✓
- temperature scaling 후 ECE = **0.0198 ≤ 0.05** ✓ (다만 보정이 실질적 개선을
  주지 못한 점은 위에 기록)
- 1차 기준(“AP ≥ 0.90 & ECE ≤ 0.05 → SUCCESS”)을 그대로 충족.

**단, Task 4에서 관찰된 큰 paraphrase 하락(평균 -0.20, 최대 -0.61)은 사전 결정된
두 번째 판정 조건("AP는 높은데 paraphrase에서 크게 무너짐")에 해당** —
따라서 다음 결론을 함께 기록한다:

> **향후 지시문 파서는 자유형 텍스트 생성이 아니라, canonical part 이름
> vocabulary(`assets/grounding/part_name_canonical.json`의 67개, 또는 그
> display 문자열)에 대한 **closed-set 선택** 방식으로 제약해야 한다.** CLIP
> 텍스트 임베딩이 카테고리 문맥 없는 추상적 기능 표현("the grip", "the cover")을
> 안정적으로 구분하지 못하므로, 파서가 자유형으로 part를 지칭하는 문장을 생성하게
> 두면 s_phi 성능이 크게 떨어질 위험이 있다.

## 불확실 목록

1. **temperature scaling이 이번 체크포인트에서 ECE를 개선하지 못함**
   (0.0188→0.0198, 근소하게 악화). val 64개 객체라는 작은 표본, 혹은 val/test
   분포 차이 때문일 수 있으나 확정하지 않았다.
2. **binoculars/bottle 카테고리가 상대적으로 저조함**(macro AP 0.86/0.82).
   bottle은 8/29 "part 구성이 인스턴스마다 다른" 카테고리 중 하나([grounding-cache-and-gate.md](grounding-cache-and-gate.md))라
   `bottle_handle`처럼 표본이 매우 희소한 part가 있는 것이 원인 중 하나로
   보이나, binoculars는 그런 이슈가 없는데도 낮다 — eyepiece/objective_lens
   이분법 자체의 애매함(정성 분석 참고) 때문일 가능성이 높지만 확정적 원인
   분석은 하지 않았다.
3. **paraphrase 강건성의 근본 원인**(CLIP 임베딩 공간 한계 vs g_phi가 canonical
   문구에 과적합)은 이번 12-part 표본만으로는 완전히 분리해서 진단하지 못했다.
   linear-head(텍스트 없는 67-way 분류) ablation을 돌리면(성공 기준 문서의
   "macro AP < 0.80" 케이스 대응 절차) 더 명확히 분리 가능하나, 이번엔 macro
   AP가 0.80 미만이 아니었으므로 수행하지 않았다.
4. **s20201 외 다른 잠재적 geometric outlier**를 전수 조사하지는 않았다 —
   s20201은 게이트에서 우연히 눈에 띈 사례만 조사한 것.
5. **drill_trigger 등 극희소 part**(n_pos=173)의 AP(0.587)는 표본 크기가 작아
   신뢰구간이 넓다 — 더 많은 power_drill 데이터 없이는 실제 성능인지 노이즈인지
   확정하기 어렵다.

## 재현

```
CUDA_VISIBLE_DEVICES=0 python scripts/train_grounding_probe.py \
    --config configs/probe/grounding_probe.yaml

CUDA_VISIBLE_DEVICES=0 python scripts/eval_grounding_probe.py \
    --checkpoint-dir checkpoints/grounding_probe_v0 \
    --out-dir docs/documents/grounding-network/grounding_probe_eval_assets
```

체크포인트: `checkpoints/grounding_probe_v0/model_best.pt` (epoch 12,
val_macro_ap=0.9466). 평가 결과 원본: `docs/documents/grounding-network/grounding_probe_eval_assets/eval_results.json`.
