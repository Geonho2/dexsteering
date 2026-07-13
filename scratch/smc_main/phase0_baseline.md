# Phase 0 — 환경 인벤토리 + 새 checkpoint 재베이스라인 + s_phi 검증 (2026-07-08)

checkpoint: `checkpoints/dexter_repo_fixed` (contact-token/grasp 매칭 버그 수정판).
설정: T=4.0, top_k=50, K=32, ECoT dummy-contact 트릭, 큐브 [-0.4,0.4]^3/256 bins
(구 checkpoint와 동일 — `checkpoints/dexter_repo_fixed/config.yaml` vs
`checkpoints/dexter_repo/config.yaml` 대조로 확인, 변경 없음).

## 사전 정정: "이전 서버 산출물 없음" 전제 오류

작업 지시서의 전제와 달리 이 저장소에는 구 checkpoint 기준 SMC 파일럿
(`scratch/smc/`, 이미 중단기준 도달·원인 진단 완료)과 s_phi/GroundingScorer
전체 구현·검증(`scratch/grounding_scorer/`)이 이미 존재했다. 사용자 확인 하에
**기존 코드 재사용 + Phase 1은 지시문 스펙 그대로 먼저 실행** 방침으로
진행했다. 세부는 [phase0a_inventory.md](phase0a_inventory.md) 참조.

## (a) 인벤토리

[phase0a_inventory.md](phase0a_inventory.md) — 모든 필요 자산(진입점, contact
디코딩 상수, FK 유틸, OakBase 데이터, s_phi) 확보 확인, 누락 없음. 재사용 코드에서
발견된 사소한 호환성 결함 2건(`build_batch`, `load_oakbase_part_points` 함수명이
"복구본" 재작성 시 이름이 바뀌어 있었음) 수정 — 로직 변경 없이 alias/래퍼만 추가.

## (b) 재베이스라인 — 3객체 × A/C × K=32

전체 표: [phase0b_metrics.md](phase0b_metrics.md). 원본 데이터:
[phase0_distances.json](phase0_distances.json), 샘플 원본(raw token/contact/action/seed):
`samples/{obj}_{cond}.json`.

### consistency (contact-token ↔ FK action 정합) — 구 checkpoint 대비 개선 검증

| obj | cond | consistency mean (cm) NEW | OLD (dexter_repo) | 개선 |
|---|---|---|---|---|
| knife | A | 2.85 | 6.33 | O |
| knife | C | 1.81 | 6.08 | O |
| mug | A | 1.19 | 11.14 | O (대폭) |
| mug | C | 4.04 | 9.73 | O |
| wineglass | A | 3.32 | 3.02 | **X (소폭 악화)** |
| wineglass | C | 4.76 | 7.31 | O |

6개 조건 중 5개에서 개선(특히 mug A는 11.14→1.19cm로 대폭 개선) — "새 checkpoint가
contact-action align을 개선했다"는 서사와 일치한다. 유일한 예외는 wineglass A로
3.02→3.32cm 소폭 악화(방향 반전이지만 크기가 작아 노이즈 범위일 가능성 있음, 씬 단위
outlier 확인은 하지 않았음).

### regime 판정 변화 — **구 checkpoint 대비 중요한 변화**

| obj | cond | success(δ5,N3) 구 | 판정 구 | success(δ5,N3) 신 | 판정 신 |
|---|---|---|---|---|---|
| knife | A | 0.469 | BoN-easy | 0.656 | BoN-easy |
| knife | C | 0.625 | BoN-easy | 0.750 | BoN-easy |
| mug | A | 0.250 | BoN-easy | 0.125 | BoN-easy |
| mug | C | 0.000 | **near-miss 증폭 대상** (q75=5.5mm vs tau=0.7mm) | 0.000 | **proposal twisting 후보** (q75=0.2mm ≪ tau=0.7mm) |
| wineglass | A | 0.047 | **SMC 본무대 [1/32,1/8)** | 0.188 | BoN-easy |
| wineglass | C | 0.000 | proposal twisting 후보 | 0.188 | BoN-easy |

**새 checkpoint에서 구 checkpoint가 지목했던 "SMC가 원리적으로 가치를 낼 수 있는
후보"가 사실상 사라졌다.** wineglass A(구 checkpoint의 유일한 "SMC 본무대")와
wineglass C 모두 BoN-easy로 이동했다 — 새 checkpoint의 베이스 생성 품질 자체가
좋아져서(contact-action align 개선의 부수 효과로 추정) K=32 중 성공 샘플이 이미
1/8 이상 나온다. 남은 유일한 실패 지점은 mug C인데, 그마저 "near-miss"(성공
문턱 바로 근처에 질량이 몰림 — SMC의 중간 resampling이 효과적일 조건)에서
"proposal twisting"(문턱에서 한참 먼 곳에 질량이 몰림 — 최종 reward 기반
resampling만으로는 풀기 어렵고 proposal 자체를 트는 게 필요한 조건)으로
악화됐다. **즉 Phase 2 그리드가 원래 겨냥했던 표적 자체가 재검토가 필요하다**
(Phase 1 knife 파일럿 결과와 함께 뒤에서 같이 보고).

## (c) s_phi (GroundingScorer) 검증

전체 결과: [phase0c_sphi_results.json](phase0c_sphi_results.json).

| obj | accuracy | IoU(target) | IoU(avoid) | IoU(avoid, δ=5mm erosion) | mismatch 수 | mismatch 경계거리(mm) med/q75/max |
|---|---|---|---|---|---|---|
| knife | 0.995 | 0.994 | 0.974 | 1.000 | 46/10000 | 2.0/2.4/3.8 |
| mug | 0.996 | 0.914 | 0.996 | 1.000 | 40/10000 | 2.7/2.8/3.9 |
| wineglass | 0.998 | 0.968 | 0.998 | 1.000 | 19/8506 | 2.1/2.6/4.5 |

IoU < 0.6 대상 없음(전 조건 ≥0.91). 모든 mismatch는 P1/F 경계로부터 4mm 이내
(median ~2mm)에 몰려 있고, δ=5mm 침식(F_delta)을 적용하면 mismatch가 전부
사라진다(IoU_avoid=1.000) — 즉 s_phi의 불일치는 실제 grounding 실패가 아니라
순수 라벨링 경계(oracle k-NN vote 자체의 boundary noise) 문제다. **s_phi를 Phase
1/2의 pred mask source로 사용하기에 충분히 신뢰할 수 있다.**

## 다음 단계

Phase 1 knife 파일럿(지시문 스펙 그대로, lam=(5,2,5))으로 진행. 단, 위 regime
변화 때문에 Phase 2 그리드의 mask-source 축 자체는 유효하나(둘 다 신뢰 가능),
**"SMC 본무대" 객체 선정은 Phase 1 knife 결과를 본 뒤 재검토가 필요할 수 있음**을
미리 표시해둔다.
