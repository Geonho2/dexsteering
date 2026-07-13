# Phase 0-a — 인벤토리 (새 checkpoint `dexter_repo_fixed`, 2026-07-08)

## 사전 확인: "이전 서버 산출물 없음" 전제에 대한 정정

작업 지시의 "이 서버는 새로 구축된 환경이며 이전 서버의 산출물은 없다고 가정한다"는
전제는 **사실과 다르다.** 이 저장소에는 구 checkpoint(`checkpoints/dexter_repo/final`)
기준으로 이미 완료된 SMC 파일럿(`scratch/smc/`, knife, k=8 — 중단 기준 도달, 원인
진단 완료), s_phi/GroundingScorer 전체 구현+검증(`scratch/grounding_scorer/`,
오늘 날짜), OakBase part-labeling·FK 유틸(`scratch/feasibility/compute_metrics.py`)이
남아있다. 사용자 확인 결과 — **기존 코드 재사용, Phase 1 reward는 지시문 스펙 그대로
먼저 실행** 방침으로 진행한다. 아래 인벤토리는 이 기존 자산 기준으로 작성했다.

## 진입점 / 코드 경로

| 기능 | 경로 | 비고 |
|---|---|---|
| 모델 로드 (`load_model`) | `scratch/screening/negation_probe.py` (+ 동일 사본 `/tmp/claude-0/.../e5903bef.../scratchpad/negation_probe.py`, sys.path 우선순위상 실제로 이 사본이 import됨) | `CHECKPOINT_DIR` 기본값이 이미 `checkpoints/dexter_repo_fixed`로 갱신되어 있음(`DEXTER_CHECKPOINT` env로 override 가능) |
| prefill | `model._prefill` (`src/dexter/models/dexter/modeling_dexter.py:439`) | |
| 토큰 생성 (stock) | `model._generate_tokens` (`modeling_dexter.py:478`) | T/top_k 샘플링, `constrain_to_actions` |
| 파싱 | `model._parse_generated` (`modeling_dexter.py:553`) | `return_cot=True`시 contact_reasoning 포함 |
| 고수준 진입점 | `model.sample_actions` (`modeling_dexter.py:584`) | `generate_chunked`이 이걸 씀; raw token 미반환 → Phase 0-b/1은 `_prefill→_generate_tokens→_parse_generated` 직접 호출 경로 사용 |
| ECoT dummy contact | `negation_probe.py:_build_raw_item` | `contact={"rh_palm": [[0,0,0]]}`로 비어있지 않은 dict 전달 필요 확인됨(템플릿 스위치가 존재 여부만 체크). `steer_link_num` 미설정 유지 |
| Grasp 문법 제약 | `GraspGrammarLogitsProcessor` (`src/dexter/models/dexter/generation_dexter.py:17`) | SMC 커스텀 디코딩 루프에서 재사용 |
| Contact 디코딩 상수 | `checkpoints/dexter_repo_fixed/config.yaml` `model.action`: `position_bins=256`, `min_position=-0.4`, `max_position=0.4` | **구 checkpoint(`dexter_repo/final`)와 완전히 동일** — 큐브/bin 변경 없음, 그대로 사용 확정 |
| ShadowHandModel / FK | `src/dexter/utils/shadowhand.py:188` (`ShadowHandModel.__call__`, `axis_angle_to_matrix`); link-local point 근사·world FK 함수는 `scratch/feasibility/compute_metrics.py`(`build_link_local_points`, `fk_link_points`) | mesh vertex ≤300/link + surface_points, knuckle류(원점 근사) 방식 이미 문서화됨 |
| Contact link 이름 | `CONTACT_JOINT_NAMES` (`src/dexter/models/action_tokenizer.py:21`), rh_*→robot0:*_child 매핑은 `compute_metrics.py:CONTACT2FRAME` | |
| SMC 엔진 | `scratch/smc/smc_engine.py` | k-particle 배치, ESS<k/2 resampling, G_j/G_0 potential — 지시문 스펙과 사실상 동일하게 이미 구현·sanity 통과 이력 있음(구 checkpoint 기준) |
| OakBase part label | `src/dexter/data/oakbase_grounding.py` (`load_oakbase_part_points`, k-NN(k=5) voting), `scratch/screening/phase1_2_ab_screen/ab_screen.py` (`build_xyzc_label_index_knn`, `label_points_knn`) | identity 좌표(모델 스케일 재적용 없음) 확정 문서: `docs/documents/oakbase-negation-steering.md` |
| s_phi (GroundingScorer) | `src/dexter/models/probe/grounding_scorer.py` (`GroundingScorer.prepare`/`.score`), checkpoint `checkpoints/grounding_probe_v0/model_best.pt` | PartField triplane 상주 후 임의 좌표 쿼리 가능. `assets/grounding/category_part_vocab.json`에 canonical part name 정의 |

## 데이터 확보 상태 (3객체)

| 객체 | scene id | OakBase name | point cloud | part label | part1-intent GT grasp |
|---|---|---|---|---|---|
| knife | S20001 | knife/knife_s001 | `xyzc.npy` 존재 | OakBase part_*.ply 존재 | `queries.json`에서 "handle" 포함·"blade" 미포함 쿼리로 선별(구 Phase0에서 5개 확인) |
| mug | S10001 | mug/mug_s001 | 존재 | 존재 | "handle" 포함·"body" 미포함 (6개 확인) |
| wineglass | C14001 | wineglass/contactpose_wineglass | 존재 | 존재 | "stem" 포함·"bowl" 미포함 (9개 확인) |

데이터 루트: `/root/data/dexgys_final`(`data/{scene}/xyzc.npy,queries.json,grasps.json,contact_points_info.json`), `/root/data/OakInk/OakBase`. 세 객체 모두 확보됨 — 누락 자산 없음.

## 재사용 시 필요했던 보정

`negation_probe.py` 두 사본 모두에 `build_batch = _collate_repeated` 별칭을 추가했다
(기존 `scratch/smc/*`, `scratch/feasibility/sample_feasibility.py`가 참조하는
이름이 최근 "복구본" 재작성 시 `_collate_repeated`로 바뀌어 있었음 — 순수
호환성 alias, 로직 변경 없음).
