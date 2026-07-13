# s_phi grounding 네트워크 구축을 위한 정찰 (2026-07-07)

> **선행 문서** (이미 검증된 사실, 재확인 불필요): [oakbase-negation-steering.md](../oakbase-negation-steering.md)
> (좌표 정합/join 경로), [dataset analysis.md](../dataset%20analysis.md) (negation census, 카테고리 전수 조사).
> 이 문서는 그 위에서 grounding 함수
> `s_phi(p, y | PC) = sigmoid(<g_phi(f_PartField(p)), e_CLIP(y)>/tau)`를 학습하기 위한
> **코드 작성 없는 순수 정찰** 결과다. Task A/B/C 세 갈래를 병렬 서브에이전트로 조사했고,
> 각 에이전트가 실제로 코드를 읽고 스크립트를 실행해 확인한 내용을 이 문서에 종합했다.
> 검증 스크립트는 관례대로 `/tmp`에만 있고 이 repo에는 커밋하지 않았다.

## Task A — PartField 인코더 통합 상태

### A1. 코드 경로 (확인됨)

- **Wrapper**: `src/dexter/models/encoders/partfield.py:108` (`class PartField(nn.Module)`).
- **로딩 지점**: `src/dexter/models/dexter/modeling_dexter.py:122-125` —
  `config.encoder.type == "partfield"` → `PartField.from_pretrained(config.encoder)`.
- **Config**: `configs/model/dexter.yaml:5-9` (`model_type: dexter_partfield_qwen2_5`,
  `vlm.model_id: Qwen/Qwen2.5-0.5B-Instruct`, `encoder.normalize_point_cloud: true`,
  `encoder.downsample_patch_embeddings: true`). 스키마는
  `src/dexter/models/dexter/configuration_dexter.py:6-23` (`EncoderConfig`).
- **체크포인트**: `download_partfield_checkpoint()` (`partfield.py:483-509`)가 HF repo
  `mikaelaangel/partfield-ckpt`의 `model_objaverse.ckpt`를 받아 state_dict만 추출,
  `model_objaverse_weights_only.ckpt`로 캐싱. **이미 디스크에 존재함** (실측):
  `/root/.cache/huggingface/hub/models--mikaelaangel--partfield-ckpt/snapshots/.../model_objaverse.ckpt`.
- **forward 흐름** (`PartField.forward` → `encode_pc`, `partfield.py:227-228, 195-225`):
  1. `xyz = pc[:, :, :3]` (원본/비정규화 좌표, `partfield.py:199`)
  2. `TriPlanePC2Encoder.encode` (`encoder_pc.py:194-261`) — 내부 정규화(A2) → PVCNN으로
     voxel feature 추출 → xy/yz/xz 평면 투영(`generate_plane_features`,
     `encoder_pc.py:21-41`, 해상도 128) → 3D-aware UNet 정제 →
     `(B, 3, 256, 128, 128)` 초기 triplane.
  3. `triplane_transformer(planes, return_tokens=True)` (`partfield.py:205`,
     `triplane.py:415-427`) — 128→32 downsample, 6-layer transformer, 32→128 upsample →
     최종 `(B, 3, 512, 128, 128)`.
  4. `downsample_patch_embeddings=True`면 32×32×3=3072 토큰을 avg_pool로 16×16×3=768로
     추가 downsample (`partfield.py:208-217`) — 이게 VLM에 들어가는 visual token
     (`modeling_dexter.py:298-301`, `return_point_features=False`).
  5. `sdf_planes, part_planes = split(planes, [64, 448], dim=2)` (`partfield.py:222`),
     `point_feat = sample_triplane_feat(part_planes, xyz)` (`partfield.py:224`) —
     **여기 쓰이는 xyz는 1번의 원본(비정규화) 좌표 그대로, 추가 변환 없음.**

### A2. 내부 좌표 정규화 — 확인됨 (핵심)

PartField 내부에 **입력의 실제 bbox/centroid를 관찰하는 adaptive 정규화는 없다.**
대신 "입력이 이미 `[-1,1]` unit cube"라고 가정하는 **고정 affine 3중 체인**이 있고,
서로 상쇄되어 최종적으로는 항등변환에 가깝다:

1. `TriPlanePC2Encoder.encode` (`encoder_pc.py:202-204`):
   `p1 = (p - shape_min)/shape_length - 0.5`, `shape_min=-1.0, shape_length=2.0`
   (고정 상수, `partfield.py:140-141`) → 대수적으로 `p1 = p/2`.
2. `PVCNNEncoder.forward` (`pc_encoder.py:97`): `features = input_pc.permute(0,2,1) * 2`
   (주석: "make point cloud [-1, 1]") — 1)에서 절반으로 줄인 걸 다시 2배로 복원.
3. `Voxelization.forward` (`pv_module/voxelization.py:41-69`): `assert not normalize`
   (line 47, adaptive 경로 자체가 인스턴스화 시점에 막혀있음), 실제 경로는
   `norm_coords = (coords+1)/2.0` (line 62-63) — 다시 "입력이 [-1,1]" 가정 하의 고정 rescale.

**결론: 실제 point cloud 크기/중심을 관찰하는 코드가 어디에도 없다.** PartField가
Objaverse 스타일(중심 0, unit cube를 채우는 정규화된 메시)로 학습됐다는 가정을
인코딩한 것. 이 가정이 깨지면(=물체가 unit cube보다 훨씬 작으면) triplane grid의
일부만 실질적으로 쓰인다 (A5에서 실측).

### A3. Triplane 접근성 — 확인됨

- **Native full triplane** (point query에 쓰이는 `part_planes`): 해상도 **128×128**,
  채널 **448** (`(B,3,448,128,128)`, 실측). `TriplaneTransformer` 최종 출력
  `(B,3,512,128,128)`을 `torch.split(planes,[64,448],dim=2)` (`partfield.py:222`)로 자른 것 —
  앞 64채널은 SDF decoder용(`sdf_planes`, 미사용), 나머지 448채널이 `part_planes`.
- **3×16×16은 native triplane이 아니라 LLM용으로 압축된 요약 토큰이다.** 128→32
  downsample 후 transformer를 태운 `tokens (B,3072,1024)` (`triplane.py:382-389`)를,
  `downsample_patch_embeddings=True`일 때 `avg_pool2d(kernel=2,stride=2)`로 다시
  32×32→16×16 (`partfield.py:208-217`)로 줄인 것 (실측 `(1,768,1024)`). **per-point 좌표
  조회(f_PartField(p))는 이 16×16이 아니라 128×128×448 `part_planes`를 써야 한다** —
  `sample_triplane_feat`가 실제로 `part_planes`를 인자로 받음 (`partfield.py:224`).
- 128은 `pvcnn.z_triplane_resolution: 128` (`partfield.py:89`) 및
  `TriplaneTransformer(..., triplane_high_res=128, ...)` (`partfield.py:118-126`)에서,
  32는 `triplane_low_res=32` (`partfield.py:123`)에서 유래.

### A4. 임의 좌표 쿼리 함수 — 이미 존재함 (확인됨)

`sample_triplane_feat(feature_triplane, normalized_pos)` —
`src/dexter/models/encoders/partfield_modules/PVCNN/encoder_pc.py:92-119`.

```python
def sample_triplane_feat(feature_triplane, normalized_pos):
    """normalized_pos [-1, 1]"""
    tri_plane = torch.unbind(feature_triplane, dim=1)   # xy, yz, xz
    x_feat = F.grid_sample(tri_plane[0], pos[..., [0,1]], padding_mode="border", align_corners=True)
    y_feat = F.grid_sample(tri_plane[1], pos[..., [1,2]], padding_mode="border", align_corners=True)
    z_feat = F.grid_sample(tri_plane[2], pos[..., [0,2]], padding_mode="border", align_corners=True)
    final_feat = x_feat + y_feat + z_feat
```

- 입력 `(B,3,C,H,W)` triplane + `(B,M,3)` 임의 점 → 출력 `(B,M,C)`. bilinear,
  `padding_mode="border"`(범위 밖 clamp, NaN 없음), `align_corners=True`.
- 호출부: `partfield.py:224, 267, 356-361, 445`.
- 대안 구현 `sample_from_planes`/`project_onto_planes` (`triplane.py:22-70`, EG3D 스타일)도
  존재하지만 **정의부 외 호출 0건 — 죽은 코드**(확인됨).
- **결론: 추가 구현 불필요.** `f_PartField(p) = sample_triplane_feat(part_planes, p_norm)`.

### A5. 실측 검증 — 확인됨 (GPU에서 실제 실행)

데이터: `/root/data/dexgys_final/data/A01001/xyzc.npy` (`xyz = xyzc[:,:3]`, 10000점).

**raw xyz range** (model_frame, 미터 단위):
```
min: [-0.0324, -0.0511, -0.1137]   max: [0.0324, 0.0513, 0.1137]   abs max: 0.1137
```
→ PartField가 가정하는 `[-1,1]` cube의 **약 11%만 채움**. pixel index ≈
`floor((p+1)*64)` 기준 128픽셀 중 대략 57~71번 구간(약 14픽셀 폭)만 실사용.

- **(a) shape**: forward 성공, 전 구간 실측 확인 —
  `tokens (1,768,1024)`, `point_feat (1,10000,448)`,
  `pre-transformer planes (1,3,256,128,128)`, `post-transformer planes (1,3,512,128,128)`,
  `sdf_planes (1,3,64,128,128)`, `part_planes (1,3,448,128,128)`.
- **(b) 유한성**: `isnan`/`isinf` 전부 `False` — 10000점 448차원 feature 전부 finite.
- **(c) part-aware sanity**: 10개 기준점 평균 — **near(가장 가까운 5점) cosine sim ≈ 0.992**
  (범위 0.985~0.997), **far(가장 먼 5점) cosine sim ≈ 0.156** (범위 0.035~0.269).
  → 가까운 표면 점끼리는 feature가 거의 동일, 먼 점끼리는 뚜렷이 다름 — locality 확인됨.
  (단, 이건 "같은 물체 표면 점들" 비교일 뿐 실제 OakBase part label과 대조한 건 아님 —
  part **경계**에서 feature가 실제로 갈리는지는 불확실, 별도 검증 필요.)

**A5 종합**: checkpoint 다운로드부터 forward, 좌표 조회까지 실패 없이 전부 성공.
raw 좌표를 그대로 넣는 것(추가 변환 없음)이 PartField 내부 관행과 일치하지만,
물체가 grid의 중심 소부분만 쓰는 저효율 상태 — s_phi 설계 시 이 스케일을 그대로
쓸지 bbox 기준 재스케일할지는 **설계 선택으로 남음** (불확실, ablation 필요).
현재 방식(raw)도 cosine sim 상 locality 자체는 잃지 않는 것으로 보임.

---

## Task B — OakBase part 이름 체계 전수 조사

방법론: `/root/data/OakInk/OakBase/{category}/{instance}/part_*.json` **3,604개 파일
전수**(표본 아님) 파싱. 배경 확인 사실(1,784 인스턴스, 카테고리별 개수)과 재계산 결과가
정확히 일치해 census 로직 자체도 교차 검증됨.

### B1. JSON 스키마 (확인됨)

예: `/root/data/OakInk/OakBase/knife/knife_a1/part_01.json`:
```json
{"attr": ["cut_sth", "stab_sth"], "name": "knife_blade"}
```
`part_02.json`: `{"attr": ["held_by_hand"], "name": "knife_handle"}`.

- 최상위 키는 3,604개 파일 전부 예외 없이 `{"attr", "name"}` 두 개뿐(파싱 오류 0).
- **파일명(`part_01.json`, `part_02.json`, ...)에는 part 이름 정보가 없다** — 항상
  2자리 인덱스 패턴, 이름은 오직 `name` 필드 값.
- 인덱스↔이름 대응은 **카테고리 단위로 고정**(knife는 모든 인스턴스에서 `part_01`=blade,
  `part_02`=handle) — 전 카테고리에서 인덱스가 인스턴스마다 다른 이름을 가리키는 경우 0건.

### B2. 29개 카테고리 전수 census (확인됨)

- 전체 instance 1,784개, part_*.json 3,604개, **전역 unique part-name 67개**.
- **8/29 카테고리는 인스턴스마다 part 구성(개수/집합)이 다르다**: bottle, camera, can,
  cylinder_bottle, lotion_bottle, marker, mug, power_drill.

| category | #instances | part vocab | 구성 변동 |
|---|---|---|---|
| binoculars | 33 | eyepiece, objective_lens | 없음 |
| bottle | 57 | bottle_body, bottle_cap, bottle_handle | {body,cap} 48 / {body,cap,handle} 5 / {body} 4 |
| bowl | 101 | bowl_body | 없음 (1개뿐) |
| camera | 59 | camera_body, camera_grip_and_control_panel/**pannel**(오타), camera_len | {body,panel,len} 21 / {body,pannel,len} 33 / 기타 소수 |
| can | 102 | can_body, can_lid | {body,lid} 99 / {body} 3 |
| cup | 20 | cup_body | 없음 (1개뿐) |
| cylinder_bottle | 551 | bottle_body, bottle_cap | {body,cap} 379 / {body} **172 (31.2%)** |
| eyeglasses | 105 | lens_and_bridge, left/right_template_bar | 없음 |
| flashlight | 19 | bulb_and_reflector, flashlight_handle | 없음 |
| frying_pan | 7 | pan_body, pan_handle | 없음 |
| game_controller | 16 | controller_handles, controller_pannel | 없음 |
| hammer | 16 | hammer_grip, hammer_head | 없음 |
| headphones | 49 | headband, left/right_ear_cap | 없음 |
| knife | 287 | knife_blade, knife_handle | 없음 |
| lightbulb | 10 | bulb, lightbulb_connector | 없음 |
| lotion_bottle | 19 | bottle_body, bottle_handle, pump_head | {body,pump_head} 17 / {body,handle,pump_head} 2 |
| marker | 66 | pen_body, pen_cap, pen_head | 항상 2개지만 {body,cap} 19 / {body,head} 47 (상호배타) |
| mouse | 9 | mouse_body, mouse_control_buttons | 없음 |
| mug | 168 | mug_body, mug_handle | {body,handle} 166 / {body} 2 |
| pincer | 2 | pincer_handle, pincer_jaws | 없음 |
| power_drill | 9 | drill_battery/bit/chuck/grip/motor/trigger (6개, 최다) | 4~6개로 변동(가장 불안정) |
| scissor | 2 | scissor_blades, scissor_handle | 없음 |
| screwdriver | 8 | screwdriver_handle, screwdriver_tip | 없음 |
| squeeze_tube | 4 | tube_body, tube_cap | 없음 |
| teapot | 22 | teapot_body/handle/lid/spout | 없음 |
| toothbrush | 6 | brush_handle, brush_head | 없음 |
| trigger_sprayer | 14 | bottle_body, closure, nozzle, trigger | 없음 |
| wineglass | 22 | wineglass_base/bowl/stem | 없음 |
| wrench | 1 | wrench_handle, wrench_head | 없음(1개뿐) |

→ **21/29 카테고리는 모든 인스턴스가 동일 part 집합.** 나머지 8개는 스캔/라벨링 시점
일부 part 누락으로 보임(예: cylinder_bottle 551개 중 172개, 31.2%가 `bottle_cap` 없이
`bottle_body`만) — probe 학습 시 "그 part가 물리적으로 없음"과 "라벨 누락"을 구분해야
하나, 실제로 어느 쪽인지는 ply 형상 확인이 필요(**불확실**, 이번 조사 범위 밖).

### B3. 라벨 공간/CLIP 입력 적합성 평가

- **"{category}_{part}" 규칙은 절반만(14/29, 48%) 준수됨(확인됨).** binoculars, eyeglasses,
  headphones, trigger_sprayer 등은 접두어가 아예 없고(`eyepiece`, `headband`, `nozzle`),
  cylinder_bottle/lotion_bottle→`bottle_*`, marker→`pen_*`(DexGYSNet cate_id 매핑과
  동일한 "약칭 prefix" 패턴), flashlight는 `bulb_and_reflector`(불일치)/`flashlight_handle`(일치)
  혼재.
- **오타로 인한 카테고리 내부 라벨 분열(확인됨, 중요)**: camera에서 동일 물리 part가
  `camera_grip_and_control_panel`(21건)과 `..._pannel`(33건) 두 문자열로 쪼개짐 — CLIP
  임베딩상 유사하지만 별개 벡터가 되어 학습 시 다른 클래스로 취급될 위험. 표면적으로
  `camera_`로 시작해 "규칙 준수"처럼 보이는 카테고리에도 `camera_len`(lens 오타, 54개
  인스턴스 전부 이 철자, 인스턴스 간 불일치 아니라 데이터셋 전체의 체계적 오타)이 숨어
  있어 **prefix 문자열 매칭만으로 일관성을 판단하면 오판**.
- **카테고리 간 문자 그대로 동일한 이름 재사용(확인됨, embedding collision 확정 리스크)**:
  `bottle_body`가 bottle/cylinder_bottle/lotion_bottle/trigger_sprayer 4개 카테고리에서,
  `bottle_cap`이 2개, `bottle_handle`이 2개에서 동일 문자열로 재사용 — CLIP에 그대로
  넣으면 서로 다른 카테고리가 동일 임베딩을 공유. 의도적 설계(범주 불변 파트 공유)인지
  라벨 스킴 결함인지는 **결정 필요**(불확실, 설계 판단은 범위 밖).
- **generic placeholder 이름(`part_0`, `unknown` 등)은 0건(확인됨)**, 다만 `closure`,
  `nozzle`, `trigger`, `bulb` 같은 category-agnostic 일반명사가 일부 있어 카테고리 문맥
  없이는 CLIP이 무엇의 part인지 알 수 없음.
- **평가**: 대부분 문자열은 CLIP에 그대로 넣어도 어느 정도 동작하겠지만, `_`→공백 치환 +
  "the {part} of a {category}" 템플릿 + **오타 정규화(pannel→panel, len→lens)**가 전처리
  단계에서 사실상 필수로 보인다(실증적으로 확인된 가장 실용적인 다음 단계).

---

## Task C — 학습 인프라 구조

### C1. 진입점/config 시스템 (확인됨)

- 진입점: `scripts/train.py:66-67`, `@hydra.main(version_base="1.3", config_path="../configs", config_name="config")` → `main(cfg)`. 사용법: `python scripts/train.py model=dexter_qwen3 data=dexgys`.
- `configs/config.yaml:1-21` — `defaults`로 `model`/`training`/`data` 세 그룹 조합 + `_self_`.
- 구조:
  ```
  configs/config.yaml          # top-level: defaults + wandb + experiment_name
  configs/model/                # dexter.yaml, dexter_1.5B.yaml, dexter_qwen3.yaml, ...
  configs/data/                 # dexgys.yaml, dexgys_no_ecot.yaml, dexonomy.yaml, ...
  configs/training/default.yaml
  ```
- 조립 흐름: `get_model_cls/get_model_config` (`scripts/train.py:37-63`) →
  `build_preprocess_and_postprocess_transforms` (`:137-139`) → `DexGYSDataset`/`DexonomyDataset`
  선택(`:141-153`) → HF `TrainingArguments` + `CustomTrainer`(`:164-214`) → `trainer.train()`(`:220`).

### C2. 신규 probe 학습 스크립트 배치 제안

- **PartField 자체를 학습/파인튜닝하는 선례는 repo에 없음(확인됨)**: `PartField.from_pretrained()`
  (`partfield.py:159-189`)는 HF Hub에서 사전학습 체크포인트를 내려받아 로드만 함. 메인
  학습에서도 encoder는 `freeze: false`로 두고 VLM과 통째로 학습시킬 뿐, "인코더만 별도
  학습"하는 패턴 자체가 없다 — **이번 probe 스크립트가 이 repo 최초의 독립 보조
  학습 스크립트가 됨.**
- **경량 standalone 스크립트 선례는 있음**: `scripts/test.py` — `@hydra.main` 풀 앱이
  아니라 argparse 기반, `from train import get_model_cls, get_model_config`로 헬퍼만
  재사용, 체크포인트 디렉터리의 `config.yaml`을 `OmegaConf`로 직접 읽는 스타일
  (`scripts/test.py:1-40`). 신규 probe 스크립트는 이 패턴을 따르는 게 자연스러움.
- **Dataset 클래스 선례**: `DexGYSDataset` (`src/dexter/data/dexgys.py:16-38`, 표준
  `torch.utils.data.Dataset` + `data_path`/`split`/`transform` 시그니처)가 표준 형태.
  `DexGYSVisualizationDataset`/`DexGYSPredictionDataset` (`src/dexter/data/dexgys_tools.py:203-272`)이
  `object_id.json`/`virtual_object_id.json` join의 부분 선례를 보이지만, **OakBase part-label
  KDTree 매칭 로직 자체는 `src/`에 없음** — 현재 `docs/documents/oakbase-negation-steering.md`에
  문서화만 되어 있고 실제 코드는 세션 스크래치(`/tmp`)에만 있다가 유실된 전례가 있음.
  probe용 OakBase 라벨링 Dataset은 **`src/`에 정식 이식**해야 재사용성이 확보됨.
- **불확실**: `scripts/`가 현재 flat(4개 파일뿐)이라 "auxiliary script는 어디에 둔다"는
  명시적 컨벤션은 없음 — 서브디렉터리 여부는 판단의 여지.

**권장 v0 파일 구조** (경로만):
```
scripts/train_grounding_probe.py          # standalone 진입점 (scripts/test.py 패턴: argparse/경량 hydra, CustomTrainer/RankedLogger 재사용)
configs/probe/grounding_probe.yaml        # 신규 config 그룹 (configs/training/default.yaml과 동급)
src/dexter/data/oakbase_grounding.py      # 신규 Dataset (DexGYSDataset 패턴; OakBase part-label KDTree 로직을 scratch에서 정식 이식)
src/dexter/models/probe/grounding_mlp.py  # 신규 g_phi MLP (PartField/CLIP 임베딩 결합, frozen encoder wrapping)
```

### C3. 재사용 가능한 유틸 (확인됨)

- **로깅**: `RankedLogger` (`src/dexter/utils/logger.py:20-111`, rank-zero-only) — 전 스크립트 공용.
- **W&B**: 별도 wrapper 없음, `scripts/train.py:83-91`에서 `wandb.init(...)` 직접 호출 패턴,
  `configs/config.yaml:9-12`의 `wandb.enabled/project/entity` 재사용 가능.
- **Trainer/체크포인트**: `CustomTrainer` (`src/dexter/training/trainer.py:113-166`, HF
  `transformers.Trainer` 상속). 체크포인트 저장은 HF `Trainer`의 `save_steps`/
  `save_total_limit` (`scripts/train.py:186-188`) + `model.save_pretrained()`
  (`scripts/train.py:223-224`)에 위임 — **g_phi가 HF `PreTrainedModel`이 아닌 순수
  `nn.Module`이면 이 경로를 그대로 못 쓰고 `torch.save(state_dict, ...)` 수동 저장이
  필요할 가능성이 높음**(불확실, 설계 선택).
- **PartField 체크포인트 로딩**: `download_partfield_checkpoint`/`load_partfield_checkpoint`
  (`partfield.py:483-529`), `PartField.from_pretrained(cfg)` (`:158-189`) 그대로 재사용 가능.
- **Freeze 관용구**: `DexterPreTrainedModel._freeze_if_requested`
  (`modeling_dexter.py:133-141`, `param.requires_grad = False` 루프) — 그대로 복붙 가능.

### C4. CLIP 의존성 (확인됨)

- **openai/CLIP("clip") 패키지**: `pyproject.toml`에 직접 선언은 없지만 `point-e`의
  transitive dependency로 `uv.lock`에 고정(`clip 1.0`, git 소스), `.venv`에 실제 설치됨
  확인. 단 `src/` 어디서도 `import clip` 없음 — point-e 부수 설치물일 뿐 능동 사용 안 함.
- **transformers.CLIPModel/CLIPTokenizer**: `transformers>=4.53.0,<5`가 핵심 의존성이라
  **추가 설치 없이 바로 동작 확인**(`from transformers import CLIPModel, CLIPTokenizer` 성공).
  `src/`에 실사용 코드는 없음(신규 작성 필요).
- **권장**: 새 패키지 추가 없이 `transformers.CLIPModel.from_pretrained("openai/clip-vit-base-patch32")`
  같은 형태 사용 — `PartField.from_pretrained`와 동일한 `.from_pretrained` 스타일이라
  코드 일관성도 확보되고 `pyproject.toml`/`uv.lock` 변경이 불필요함.

---

## 불확실 목록 (종합)

1. **PartField 좌표 스케일 선택**: raw `xyzc[:,:3]`(현재 DextER가 쓰는 그대로, abs max
   ≈0.11)을 `f_PartField`에 그대로 넣을지, 물체 bbox 기준으로 `[-1,1]`을 더 채우도록
   재스케일할지 — g_phi 학습 품질에 어느 쪽이 유리한지 ablation 필요 (Task A5).
2. **Part 경계에서의 feature 판별력**: A5의 cosine sim 실험은 "같은 물체 표면 점들"
   비교일 뿐 실제 OakBase part 경계와 대조하지 않음 — part-boundary에서 feature가
   실제로 갈리는지는 미검증.
3. **8개 카테고리의 part 구성 변동 원인**: 라벨링 누락인지 실제 물리적 부재인지
   (예: cylinder_bottle 31.2%가 `bottle_cap` 없음) — ply 형상 확인 필요 (Task B2).
4. **카테고리 간 동일 part 이름 재사용이 의도적 설계인지**: `bottle_body`가 4개
   카테고리에서 문자 그대로 공유됨 — CLIP 임베딩 충돌을 그대로 둘지 카테고리
   접두어로 구분할지 결정 필요 (Task B3).
5. **g_phi를 HF PreTrainedModel로 감쌀지 순수 nn.Module로 둘지**: 이에 따라 체크포인트
   저장 경로(HF 자동 저장 vs 수동 `torch.save`)가 달라짐 (Task C3).
6. **`scripts/` 서브디렉터리 컨벤션 부재**: 현재 flat 구조라 신규 auxiliary 스크립트
   배치 위치는 명시적 컨벤션이 아니라 판단의 문제 (Task C2).

---

## probe v0 구현 착수 시 권장 파일 구조 (초안)

```
scripts/train_grounding_probe.py          # 진입점 (scripts/test.py 패턴 따름)
configs/probe/grounding_probe.yaml        # 신규 config 그룹
src/dexter/data/oakbase_grounding.py      # OakBase part-label 데이터셋 (KDTree 라벨링 정식 이식)
src/dexter/models/probe/grounding_mlp.py  # g_phi MLP + frozen PartField/CLIP wrapping
```

핵심 재사용 요소:
- `f_PartField(p)` = `sample_triplane_feat(part_planes, p_norm)`
  (`src/dexter/models/encoders/partfield_modules/PVCNN/encoder_pc.py:92-119`) — 이미 존재, 구현 불필요.
- `e_CLIP(y)` = `transformers.CLIPModel`/`CLIPTokenizer` (`openai/clip-vit-base-patch32` 등),
  추가 의존성 설치 없이 바로 사용 가능하나 **part 이름 문자열 정규화(오타 수정,
  `_`→공백, 템플릿화)를 먼저 적용**해야 함 (Task B3).
- Freeze 관용구는 `DexterPreTrainedModel._freeze_if_requested`
  (`src/dexter/models/dexter/modeling_dexter.py:133-141`) 패턴 재사용.
- 로깅은 `RankedLogger`(`src/dexter/utils/logger.py:20-111`), W&B는
  `scripts/train.py:83-91` 패턴 재사용.
