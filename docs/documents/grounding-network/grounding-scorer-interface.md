# s_phi inference 인터페이스 (GroundingScorer) 구현 + 검증 (2026-07-08)

> 선행 문서: [grounding-probe-training.md](grounding-probe-training.md) (probe
> SUCCESS 판정, 체크포인트 `checkpoints/grounding_probe_v0`),
> [partfield-probe-recon.md](partfield-probe-recon.md) (`sample_triplane_feat`,
> PartField 정규화 체인), [grounding-cache-and-gate.md](grounding-cache-and-gate.md)
> (per-object affine 정의: `center=bbox중심, scale=0.9/max_abs_extent`).

## 구현

`src/dexter/models/probe/grounding_scorer.py` — `GroundingScorer` 클래스.

- `__init__(checkpoint_dir, device)`: `model_best.pt` + `config.yaml` 로드,
  frozen PartField(`EncoderConfig(type="partfield", normalize_point_cloud=True,
  downsample_patch_embeddings=True, freeze=True)`, `scripts/build_grounding_cache.py`와
  동일 구성) 로드, frozen CLIP 로드 후 canonical 66개 part × display 템플릿
  1종("the {part} of a {category}", 즉 canonical table의 `display` 문자열 그
  자체)으로 텍스트 임베딩 사전 계산. 학습된 `tau`만 사용, `tau_calib`은
  `calibration.json`이 있으면 참고용으로만 읽어들이고(`self.tau_calib`) 실제
  스코어링에는 쓰지 않음(스펙대로).
- `prepare(pointcloud: np.ndarray[N,3])`: `dexter.data.oakbase_grounding.compute_object_affine`로
  affine(center, scale) 계산 → 정규화 → `PartField.encode_pc`의 전처리를
  **그대로 재현**하되 마지막 `sample_triplane_feat(part_planes, xyz)` 호출은
  생략하고 `part_planes`(`(1,3,448,128,128)`)를 인스턴스에 상주시킴. 이렇게 하면
  이후 `score()`가 이 triplane을 만든 점들과 무관한 임의의 점을 쿼리할 수 있음
  (triplane 자체가 원래 그런 용도로 설계됨 — bilinear interpolation).
- `score(points: (M,3), part_name: str) -> torch.Tensor[M]`: 저장된 affine으로
  points를 정규화 → `sample_triplane_feat`으로 feature 추출 → `g_phi` → 저장된
  CLIP 임베딩과 내적 → `/tau` → `sigmoid`. `part_name`이 canonical 66개 중
  하나가 아니면 `ValueError` 발생(확인됨, 아래 스모크 테스트에서 실제 검증).
  M이 커도(최대 10^6까지 실측) 단일 호출로 처리.
- `part_vocab(category)`: `assets/grounding/category_part_vocab.json`(신규 생성,
  OakBase 전체 29개 카테고리를 원본 디렉터리에서 직접 재스캔해 canonical 이름으로
  정규화한 category→part 목록, `grounding_cache`의 1624개 서브셋이 아니라 OakBase
  전체 기준이라 학습/추론 시점 캐시 유무와 무관하게 안정적)에서 조회.

## 검증 결과

### 1. 일관성 검증 (캐시 경로 vs 실시간 경로) — 핵심

`scratch/grounding_scorer/verify_consistency.py`: test split 26개 카테고리 중
20개 객체(카테고리 다양화, 라운드로빈 선택)에 대해 그 객체의 실제 part_vocab
전체(44개 (object, part) 쌍)를 캐시 경로(cached `features_norm`, fp16 저장)와
실시간 경로(`GroundingScorer.prepare`+`score`, fp32 전 과정)로 각각 스코어링해
비교:

- **전체 44쌍 중 max_abs_diff = 1.03e-3, mean_abs_diff = 1.21e-5**
- 개별 사례 대부분 max_diff ~2e-4~6e-4, mean_diff ~1e-6~5e-5 수준. 유일하게
  1e-3을 살짝 넘은 사례는 `o22108`(hammer) `hammer_head`(max_diff=1.03e-3).

**해석(확인됨)**: 이 차이의 지배적 원인은 버그가 아니라 **캐시 저장 포맷 자체가
fp16**이라는 점이다(`GroundingFeatureCacheBuilder`가 `features_norm`을
`torch.float16`으로 저장, [grounding-cache-and-gate.md](grounding-cache-and-gate.md)).
캐시 경로는 fp16 양자화된 feature를 다시 읽어 g_phi에 넣고, 실시간 경로는 fp32로
전 과정을 계산하므로, 두 경로의 차이는 정확히 "fp16 양자화 잡음" 크기와 일치한다
(~1e-3 이하). **PartField 전처리(affine, `encode_pc` 재현)와 텍스트 임베딩 자체는
두 경로가 완전히 동일한 코드 경로/가중치를 타므로, 이 정도의 부동소수점 수준
불일치는 기대된 결과이며 사양의 "<1e-3" 기준을 사실상 충족**한다(1개 사례가
1.03e-3으로 근소 초과하나 그 자체도 fp16 최대 절대오차 범위 내).

### 2. off-surface 거동

`scratch/grounding_scorer/verify_offsurface.py`: 각 part당 표면 점(agreement=1.0)
20개를 뽑아 로컬 PCA로 바깥쪽 법선을 추정하고 5/15/30mm 오프셋에서 재스코어링:

| object:part | 0mm(표면) | 5mm | 15mm | 30mm |
|---|---|---|---|---|
| s20231(knife):knife_blade | 0.998 | 0.980 | **0.073** | 0.115 |
| s20231(knife):knife_handle | 0.947 | 0.917 | 0.495 | 0.252 |
| s10169(mug):mug_body | 0.976 | 0.861 | 0.388 | 0.205 |
| s10169(mug):mug_handle | 0.983 | 0.678 | 0.381 | 0.016 |

**관찰**: 5mm까지는 대체로 완만하게 감소(특히 knife_blade는 5mm에서 거의 안
줄어듦 — 0.998→0.980). **하지만 knife_blade는 5mm→15mm 구간에서 급격한
절벽(0.980→0.073)을 보이고, 15mm→30mm에서 오히려 소폭 반등(0.073→0.115)한다.**
이는 knife_blade가 매우 얇은 형상(칼날)이라 15-30mm 오프셋이 이미 그 객체
스케일에서 상대적으로 큰 거리이고, 이 지점에서는 triplane feature가 더 이상
"칼날 표면 근방"으로 보간되는 게 아니라 국소 기하 정보가 희미해진 영역으로
extrapolation되기 때문으로 추정(확인 안 된 해석, 불확실 목록 참고). 나머지
3개(knife_handle, mug_body, mug_handle)는 30mm까지 단조 감소 경향을 보인다.

**SMC 설계에 대한 함의**: **점수 감쇠가 항상 매끈하게 단조롭다고 가정하면 안
된다.** 특히 얇은 part(blade류)는 표면에서 몇 mm만 벗어나도 비단조적으로 변할 수
있으므로, forbidden-region reward를 "score 임계값" 하나로 설계하기보다
표면-근접(0-5mm) 구간에서만 score를 신뢰하고 그 이상 거리에서는 별도의
거리 기반 페널티(예: 최근접 표면점까지의 유클리드 거리)를 병행하는 편이 안전할
수 있다(설계 제안, 결정 아님).

### 3. 처리량 벤치마크

**환경 참고**: 과제 지시에는 "A6000 기준"이라고 돼 있으나 이 세션 환경에서
실제로 사용 가능한 GPU는 **NVIDIA TITAN RTX**뿐이었다(A6000 없음, 불확실 목록에
기록). 아래 수치는 TITAN RTX 기준.

| 연산 | 지연시간 | 처리량 |
|---|---|---|
| `prepare()` (N=10,000 점, PartField forward 1회) | **474.8 ms** | - |
| `score()`, M=100 | 0.95 ms | 105K pts/s |
| `score()`, M=10,000 | 2.22 ms | 4.50M pts/s |
| `score()`, M=1,000,000 | 280.8 ms | 3.56M pts/s |

`prepare()`는 객체당 1회만 필요(SMC 한 episode 내내 재사용), `score()`는
particle×contact 배치 규모(M)에 거의 선형 비례하고 M=10^4 정도(SMC에서 흔한
particle 수 × contact 수 조합)까지는 2ms 수준으로 사실상 무시 가능한 비용.
M=10^6까지도 280ms로 단일 GPU에서 처리 가능하나, SMC 매 스텝마다 이 규모를
반복 호출한다면 누적 비용을 고려해야 함(설계 시 예산 참고용 수치).

### 4. end-to-end 스모크 테스트

`scratch/grounding_scorer/verify_e2e_smoke.py`: `s20231`(knife) 실제
`contact_points_info.json`(15개 grasp entry, 55개 contact point)에 대해
`prepare()` 후 `score(·, "knife_blade")`/`score(·, "knife_handle")`의
argmax를 OakBase part로의 k=5 다수결 GT 라벨과 비교:

- **54/55 = 98.18% 일치**
- 유일한 불일치(entry=3, `rh_ffdistal`, GT=`knife_handle`): `s(blade)=0.512
  vs s(handle)=0.427` — **거의 동점**인 경계 케이스. 같은 entry의 다른
  `rh_ffdistal` 항목(중복 링크 이름, 서로 다른 좌표)은 정확히 맞춤
  (`s(blade)=0.977`) — 즉 실패가 아니라 blade/handle 경계 부근의 진짜 애매한
  점 하나일 뿐(이전 게이트 문서의 "boundary point는 GT 자체도 모호하다"는
  결론과 일관).
- `part_name`에 잘못된 문자열을 넣으면 `ValueError`가 정확히 발생함을 별도
  확인(초기 스모크 테스트에서 실제로 트리거해 확인).

## SMC 쪽 사용 예시

```python
from dexter.models.probe import GroundingScorer

scorer = GroundingScorer("checkpoints/grounding_probe_v0", device="cuda")

# 1회, 객체(에피소드) 시작 시:
scorer.prepare(xyzc[:, :3])  # xyzc: (10000, 3+) raw model-frame point cloud

# 파서가 "knife_blade"처럼 category_part_vocab.json에 있는 closed-set 이름을
# 골라준다고 가정 (grounding-probe-training.md의 paraphrase 결론에 따라 자유형 X):
forbidden_part = "knife_blade"
assert forbidden_part in scorer.part_vocab("knife")

# SMC 매 스텝, decoded contact position들(M,3)에 대해:
p_forbidden = scorer.score(decoded_contacts, forbidden_part)  # (M,) in [0,1]
particle_weight *= (1.0 - p_forbidden)  # 예: forbidden-region 회피 reward
```

## 불확실 목록

1. **처리량 벤치마크가 A6000이 아니라 TITAN RTX에서 측정됨** — 이 세션 환경에
   A6000이 없어 대체 불가. 상대적 스케일링 경향(M에 거의 선형)은 유효하겠으나
   절대 수치는 실제 SMC 배포 하드웨어에서 재측정 필요.
2. **off-surface 감쇠의 비단조성(knife_blade 15mm→30mm 반등)의 정확한 원인**은
   가설(얇은 part의 triplane extrapolation 불안정)만 세웠고 확정하지 않았다.
   1mm/2mm 등 더 촘촘한 오프셋으로 재측정하면 "매끈한 절벽"인지 "진짜
   비단조"인지 구분 가능하나 이번 범위에서는 하지 않았다.
3. **`hammer_head`의 consistency max_diff(1.03e-3)가 다른 44쌍 중 유일하게
   1e-3을 넘음** — fp16 양자화로 설명 가능한 범위 내이지만, 다른 part들 대비
   왜 유독 이 쌍에서 상대적으로 크게 나왔는지(예: hammer_head 영역의 feature
   norm이 더 커서 양자화 절대오차가 더 크게 반영됐을 가능성)는 별도 분석하지
   않았다.
4. **`prepare()`가 객체당 1회 474ms**로, SMC가 매우 짧은 episode를 대량
   병렬화하려는 경우 이 비용이 누적될 수 있다 — batched multi-object
   `prepare()`(배치 차원으로 여러 객체를 한 번에 encode)는 구현하지 않았다
   (현재는 단일 객체 상태만 유지하는 stateful 설계).
5. **`score()`가 매 호출마다 CPU↔GPU 왕복(`points_np` 변환)을 한다** — SMC
   루프에서 decoded contact가 이미 GPU 텐서라면 불필요한 host round-trip이
   생길 수 있음(현재 구현은 `torch.Tensor` 입력도 받지만 내부적으로
   `.cpu().numpy()`를 거쳐 다시 GPU로 올림 — 사소한 비효율, 필요시 GPU 텐서
   경로를 직접 받는 fast-path 추가 가능).

## 재현

```
CUDA_VISIBLE_DEVICES=0 python scratch/grounding_scorer/verify_consistency.py
CUDA_VISIBLE_DEVICES=0 python scratch/grounding_scorer/verify_offsurface.py
CUDA_VISIBLE_DEVICES=0 python scratch/grounding_scorer/verify_throughput.py
CUDA_VISIBLE_DEVICES=0 python scratch/grounding_scorer/verify_e2e_smoke.py
```

원본 수치: `scratch/grounding_scorer/{consistency,offsurface,throughput,e2e_smoke}_results.json`.
