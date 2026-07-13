# Phase 2 (M-4) — s_phi pred vs GT mask IoU

쌍당 1회 prepare()+score() 계산(캐시). threshold=0.5(sigmoid). IoU<0.5는 플래그(oracle-pred 격차 해석용).

| pair | target(P1) | P1 IoU | avoid(F) | F IoU | 플래그 |
|---|---|---|---|---|---|
| mug | mug_handle | 0.900 | mug_body | 0.986 | — |
| wineglass | wineglass_stem | 0.940 | wineglass_bowl | 0.998 | — |
| flashlight | flashlight_handle | 0.991 | bulb_and_reflector | 0.994 | — |
| trigger_sprayer | bottle_body | 0.990 | trigger | 0.625 | — |
| lotion_pump | bottle_body | 0.990 | pump_head | 0.968 | — |
