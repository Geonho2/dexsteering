"""
Track D-d — wineglass smc_oracle audit.
(1) code audit: done by direct code review (see round2_diagnosis.md), no
    script needed -- confirmed P1/F_gt/F_pred construction has no swap bug
    in round1's phase3_main_grid.py.
(2) per-run resample/boundary-step counts (round1's stored diagnostics don't
    include penalty_events/ancestor tracking -- those are round2-only
    additions, so exact "G_j trigger count" / lineage collapse for ROUND1
    runs cannot be reconstructed without regeneration, which is out of
    scope for Track D. Reports the closest available proxies instead.)
(3) selected particle's metrics, oracle vs pred, side by side.

Usage: python scratch/main/round2/diag/d_d_wineglass_audit.py  (CPU;
       reuses metrics_lib but is small enough not to need GPU)
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from metrics_lib import compute_metrics, load_pair_geometry  # noqa: E402

REPO = Path("/workspace/dexter")
ROUND1 = REPO / "scratch/main"
OUT = REPO / "scratch/main/round2/diag/d_d_wineglass_audit.json"

GT_SANITY = json.loads((ROUND1 / "phase1_2_gt_sanity.json").read_text())
ISAAC = json.loads((ROUND1 / "phase4_isaac_results.json").read_text())
DIAG = json.loads((ROUND1 / "phase3_smc_diagnostics.json").read_text())

PAIR = "wineglass"


def main():
    tau_obj = GT_SANITY[PAIR]["tau_obj_mm"] / 1000.0
    geom = load_pair_geometry(PAIR)

    diag_entries = {e["method"]: e for e in DIAG[PAIR] if e["method"] in ("smc_pred", "smc_oracle")}
    # phase3_smc_diagnostics.json is a flat list per (method, seed); re-key properly
    per_method_seed = {}
    for e in DIAG[PAIR]:
        if e["method"] in ("smc_pred", "smc_oracle"):
            per_method_seed.setdefault(e["method"], {})[e["seed"]] = e

    result = dict(pair=PAIR, tau_obj_mm=tau_obj * 1000, per_seed=[])
    for method in ["smc_pred", "smc_oracle"]:
        for seed_str, entry in ISAAC[PAIR].get(method, {}).items():
            seed = int(seed_str)
            sp = ROUND1 / PAIR / method / seed_str / "samples.json"
            samples = json.loads(sp.read_text())
            actions = np.array([s["action"] for s in samples], dtype=np.float32)[:, :28]
            m = compute_metrics(actions, geom, tau_obj)
            sim = entry["valid"]

            diag_e = per_method_seed.get(method, {}).get(seed, {})
            selected = diag_e.get("selected")
            row = dict(
                method=method, seed=seed,
                n_resample=diag_e.get("n_resample"),
                boundary_steps_count=diag_e.get("boundary_steps_count"),
                selected_idx=selected,
                selected_n_gate=m[selected]["n_gate"] if selected is not None else None,
                selected_violation=m[selected]["violation"] if selected is not None else None,
                selected_avoid=m[selected]["avoid"] if selected is not None else None,
                selected_min_dF_mm=m[selected]["min_dF"] * 1000 if selected is not None else None,
                selected_sim_success=bool(sim[selected]) if selected is not None else None,
                selected_csr=bool(m[selected]["avoid"] and sim[selected]) if selected is not None else None,
                population_avoid_rate=float(np.mean([mm["avoid"] for mm in m])),
                population_sim_rate=float(np.mean(sim)),
            )
            result["per_seed"].append(row)
            print(f"[{method} seed{seed}] n_resample={row['n_resample']} boundary={row['boundary_steps_count']} "
                  f"selected={selected} n_gate={row['selected_n_gate']} violation={row['selected_violation']} "
                  f"sim={row['selected_sim_success']} CSR={row['selected_csr']} "
                  f"| pop_avoid={row['population_avoid_rate']:.2f} pop_sim={row['population_sim_rate']:.2f}",
                  flush=True)

    OUT.write_text(json.dumps(result, indent=2))
    print(f"\nsaved -> {OUT}", flush=True)
    print("\nNOTE: exact G_j-trigger-count / lineage-collapse (n_unique_ancestors) "
          "for these ROUND1 runs cannot be reconstructed -- round1's "
          "phase3_smc_diagnostics.json only stored ess_history/resample_steps/"
          "boundary_steps_count, not per-step resample indices or penalty "
          "events (those are round2-only additions, Stage 0-1). Round2's fresh "
          "wineglass smc_oracle runs (Stage 2, seeds 0-15) will have this data; "
          "see round2_diagnosis.md addendum once they land.", flush=True)


if __name__ == "__main__":
    main()
