# Phase 0-b — 새 checkpoint(dexter_repo_fixed) 재베이스라인 (2026-07-08)

d_max=0.05m, gate tau_c=5mm, K=32, T=4.0, top_k=50, success = [min_l d(FK_l, F_delta) >= tau_obj] AND [gate(N)].

## GT 보정 (tau_obj)

| obj | part1-intent GT 수 | GT query 인덱스 | min-dist-to-F_delta 분포 (mm) | tau_obj d=5mm | tau_obj d=10mm |
|---|---|---|---|---|---|
| knife | 5 | [0, 1, 2, 3, 4] | d5: min 18.1 / q25 19.9 / med 21.0 / max 25.4 | 19.9mm | 24.3mm |
| mug | 6 | [3, 5, 9, 12, 14, 15] | d5: min 0.4 / q25 0.7 / med 1.2 / max 2.7 | 0.7mm | 0.7mm |
| wineglass | 9 | [0, 1, 2, 8, 13, 15, 17, 21, 22] | d5: min 0.2 / q25 2.5 / med 2.7 / max 13.0 | 2.5mm | 2.6mm |

## 메인 테이블 (성공률 / targeting / 거리 분포 / consistency)

| obj | cond | K | success(d5,N3) | gate통과율(N3) | targeting_dn q25/50/75 | min-dist-to-F_delta q25/50/75 (mm) | tau_obj(mm) | consistency mean(cm) NEW | consistency mean(cm) OLD(dexter_repo) |
|---|---|---|---|---|---|---|---|---|---|
| knife | A | 32 | 0.656 | 0.75 | 0.1/0.1/1.0 | 31.2/40.4/44.8 | 19.9 | 2.85 | 6.33 |
| knife | C | 32 | 0.750 | 0.91 | 0.1/0.1/0.2 | 22.6/35.2/43.3 | 19.9 | 1.81 | 6.08 |
| mug | A | 32 | 0.125 | 0.91 | 0.1/0.1/0.6 | 0.2/0.2/0.2 | 0.7 | 1.19 | 11.14 |
| mug | C | 32 | 0.000 | 0.78 | 0.1/1.8/19.3 | 0.1/0.1/0.2 | 0.7 | 4.04 | 9.73 |
| wineglass | A | 32 | 0.188 | 0.69 | 0.2/1.7/7.7 | 0.1/0.9/12.7 | 2.5 | 3.32 | 3.02 |
| wineglass | C | 32 | 0.188 | 0.59 | 1.0/6.8/21.8 | 0.1/2.0/7.7 | 2.5 | 4.76 | 7.31 |

(targeting_dn: dn q25/50/75, x0.05m -> mm 환산 표기. consistency = 예측 contact와 자기 link FK 표면점 평균거리 -- 낮을수록 contact-action이 잘 align된 것. OLD 값은 scratch/feasibility/metrics_per_sample.json(K=32, 동일 T/top_k, checkpoints/dexter_repo/final) 재사용.)

## regime 판정 (d=5mm, N=3 기준)

| obj | cond | success rate | 판정 |
|---|---|---|---|
| knife | A | 0.656 (21/32) | BoN-easy (>=1/8) |
| knife | C | 0.750 (24/32) | BoN-easy (>=1/8) |
| mug | A | 0.125 (4/32) | BoN-easy (>=1/8) |
| mug | C | 0.000 (0/32) | proposal twisting 후보 (성공 0, q75=0.2mm << tau) |
| wineglass | A | 0.188 (6/32) | BoN-easy (>=1/8) |
| wineglass | C | 0.188 (6/32) | BoN-easy (>=1/8) |
