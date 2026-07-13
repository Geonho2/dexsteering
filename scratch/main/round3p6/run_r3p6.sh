#!/usr/bin/env bash
# Round 3.6 orchestrator -- Phase 3 -> 4 -> 5 -> (conditional D6) -> 6.
# Idempotent (per-cell DONE, incremental json). GPU 0. Launch with:
#   nohup bash scratch/main/round3p6/run_r3p6.sh >> ./scratch/main/round3p6/orchestrator.log 2>&1 &
set -u
cd /workspace/dexter
R36=scratch/main/round3p6
VENV=.venv/bin/python
IVENV=.venv-isaacgym/bin/python
export CUDA_VISIBLE_DEVICES=0
CANDS=lm2_lp2,lm4_lp2

log(){ echo "[$(date '+%Y-%m-%d %H:%M:%S')] ORCH: $*" | tee -a $R36/progress.md; }

log "Phase 3 generation start (candidates=$CANDS seeds 0-7)"
$VENV $R36/generate.py --candidates $CANDS --seeds 0-7 || log "generate(0-7) returned $?"

log "Phase 4a Isaac eval"
$IVENV $R36/phase4_isaac_eval.py || log "isaac returned $?"
log "Phase 4b GT metrics"
$VENV $R36/phase4_metrics.py || log "metrics returned $?"
log "Phase 4c Q1/pen"
$IVENV $R36/phase4_scores.py || log "scores returned $?"

log "Phase 5 judge N=8"
DEC=$($VENV $R36/phase5_judge.py --stage n8 | tee -a $R36/orchestrator.log | grep '^D6_DECISION')
log "judge n8 -> $DEC"
WINNER=$(echo "$DEC" | sed -n 's/.*winner=\([^ ]*\).*/\1/p')

if [ "$WINNER" != "NONE" ] && [ -n "$WINNER" ]; then
  log "D6: winner=$WINNER non-inferior+ -> generating seeds 8-15"
  $VENV $R36/generate.py --candidates $WINNER --seeds 8-15 || log "generate(8-15) returned $?"
  $IVENV $R36/phase4_isaac_eval.py || log "isaac(n16) returned $?"
  $VENV $R36/phase4_metrics.py || log "metrics(n16) returned $?"
  $IVENV $R36/phase4_scores.py || log "scores(n16) returned $?"
  log "Phase 5 judge N=16"
  $VENV $R36/phase5_judge.py --stage n16 | tee -a $R36/orchestrator.log
else
  log "D6 skipped (verdict reframe or no S*)"
fi

log "Phase 6 report + viz"
$VENV $R36/phase6_report.py || log "report returned $?"
$VENV $R36/phase6_viz.py || log "viz returned $?"
log "ALL DONE"
