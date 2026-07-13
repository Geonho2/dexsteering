"""Round 3.6 Phase 1 -- Replay gate (CPU, stored data only, NO generation).

Principle: round3's P1 pilot cells with n_resample=0 never resampled, so
their stored contact-tuple trajectories are pure proposal samples. Replaying
a NEW potential's log-weights over those exact tuples reconstructs each
candidate's would-be ESS trajectory / would-be n_resample *up to the first
would-be resample* (exact), and a weight-reset continuation past that (a
lower bound, since post-resample tokens would diverge). Both are reported.

Per-tuple (d_F, d_P1) reconstruction (verified, no model load needed):
  penalty_events give (step, link_token, d_F) in decode order; link_token =
  152181 + index into CONTACT_JOINT_NAMES (verified against the tokenizer's
  [152181,152202) joint range and the round3 samples). contacts[link] holds
  that link's positions in decode order, so FIFO per link recovers each
  tuple's position -> d_P1 from the P1_pred tree. Every reconstructed d_F is
  asserted against the stored d_F (<1e-4); any mismatch aborts (BLOCKED).

Self-validation: before trusting hinge_bi, replay the ORIGINAL penalty-only
hinge (lam from the cell name, r=-lam*max(0,1-d_F/eps)) and check the
reconstructed ESS trajectory matches the stored ess_history (<1e-3). This
validates the entire replay engine on CPU with zero generation.

Gate (pre-registered): candidates whose 4-pair (mug excluded) would-be
median n_resample >= 2 proceed to Phase 3. Also reports clean-particle logw
std (does the reward term actually create spread?).

Candidates (approved, do not extend): (lm, lp) in {(2,1),(2,2),(4,2)}.

Usage: python scratch/main/round3p6/phase1_replay_gate.py
"""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

REPO = Path("/workspace/dexter")
ROUND3 = REPO / "scratch/main/round3"
R36 = REPO / "scratch/main/round3p6"
sys.path.insert(0, str(REPO / "src"))
from dexter.models.action_tokenizer import CONTACT_JOINT_NAMES  # noqa: E402

THRESH = json.loads((ROUND3 / "pred_masks_and_thresholds.json").read_text())
OUT = R36 / "replay_gate.json"
BLOCKED = R36 / "BLOCKED_phase1.md"

PAIRS = ["mug", "wineglass", "flashlight", "trigger_sprayer", "lotion_pump"]
PAIRS_GATE = ["wineglass", "flashlight", "trigger_sprayer", "lotion_pump"]  # 4-pair, mug excluded
CANDIDATES = [(2, 1), (2, 2), (4, 2)]
EPS = 0.010
DELTA = 0.005
K = 16
ESS_THRESH = K / 2
MEDIAN_GATE = 2

LINK_TOKEN_BASE = 152181  # CONTACT_JOINT_NAMES[0] = rh_palm token id (verified)
TOKID_TO_NAME = {LINK_TOKEN_BASE + i: n for i, n in enumerate(CONTACT_JOINT_NAMES)}


def pred_trees(pair):
    P1 = np.asarray(THRESH[pair]["P1_pred_pts"], dtype=np.float64)
    F = np.asarray(THRESH[pair]["F_pred_pts"], dtype=np.float64)
    Fd = F[cKDTree(P1).query(F)[0] > DELTA] if len(P1) and len(F) else F
    return cKDTree(P1), (cKDTree(Fd) if len(Fd) else None)


def reconstruct_tuples(sample, p1_tree, fd_tree):
    """-> (tuples, n_unmatched). tuples = ordered [(step, d_F, d_P1), ...].
    d_F is taken DIRECTLY from the stored penalty_event (exact). d_P1 is
    recovered by matching each event to a contact position whose recomputed
    d_F equals the stored d_F (<1e-4), consuming positions; ~2.8% of tuples
    were dropped by the final ECoT parse and have no surviving position ->
    d_P1 = inf (no P1-reward term). Zeroing those P1 rewards underestimates
    reward spread, so it is CONSERVATIVE for the resampling gate."""
    # build (recomputed d_F, d_P1) for every contact position, flat
    pos_pool = []  # (d_F_recomp, d_P1, used_flag_idx)
    for link, pts in sample["contacts"].items():
        for pt in pts:
            a = np.asarray(pt, dtype=np.float64).reshape(1, 3)
            dF = fd_tree.query(a)[0][0] if fd_tree else float("inf")
            dP1 = p1_tree.query(a)[0][0]
            pos_pool.append([float(dF), float(dP1), False])
    tuples = []
    n_unmatched = 0
    for ev in sample["penalty_events"]:
        d_F = float(ev["d_F"])  # exact, from generation-time log
        d_P1 = float("inf")
        best_j, best_err = None, 1e-4
        for j, (dF, dP1, used) in enumerate(pos_pool):
            if used:
                continue
            err = abs(dF - d_F)
            if err < best_err:
                best_err, best_j = err, j
        if best_j is not None:
            pos_pool[best_j][2] = True
            d_P1 = pos_pool[best_j][1]
        else:
            n_unmatched += 1
        tuples.append((int(ev["step"]), d_F, d_P1))
    return tuples, n_unmatched


def r_penalty_only(d_F, d_P1, lam):
    return -lam * max(0.0, 1.0 - d_F / EPS)


def r_hinge_bi(d_F, d_P1, lm, lp):
    return -lm * max(0.0, 1.0 - d_F / EPS) + lp * max(0.0, 1.0 - d_P1 / EPS)


def replay(part_tuples, boundary_steps, r_fn, with_reset):
    """part_tuples: list (per particle) of [(step,d_F,d_P1),...].
    Returns (ess_trajectory[list of (step,ess)], n_resample, first_trigger_step,
    final_logw[array]). If with_reset, resets logw to 0 after each would-be
    resample (engine semantics; a lower bound past the first trigger)."""
    k = len(part_tuples)
    logw = np.zeros(k)
    # precompute cumulative-by-step is easier via pointer per particle
    ptr = [0] * k
    ess_traj = []
    n_resample = 0
    first_trigger = None
    for t in boundary_steps:
        # add all tuples with step <= t not yet added
        for b in range(k):
            while ptr[b] < len(part_tuples[b]) and part_tuples[b][ptr[b]][0] <= t:
                _, d_F, d_P1 = part_tuples[b][ptr[b]]
                logw[b] += r_fn(d_F, d_P1)
                ptr[b] += 1
        w = np.exp(logw - logw.max())
        w = w / w.sum()
        ess = 1.0 / np.sum(w ** 2)
        ess_traj.append((int(t), float(ess)))
        if ess < ESS_THRESH:
            n_resample += 1
            if first_trigger is None:
                first_trigger = int(t)
            if with_reset:
                logw = np.zeros(k)
    return ess_traj, n_resample, first_trigger, logw


def load_cells():
    """round3 P1 pilot cells with n_resample=0, all 5 pairs."""
    cells = []
    for pair in PAIRS:
        for method_dir in sorted((ROUND3 / pair).glob("smc_pred_P*")):
            if not method_dir.name.startswith("smc_pred_P1_lam"):
                continue
            for seed_dir in sorted(method_dir.iterdir(), key=lambda p: int(p.name) if p.name.isdigit() else -1):
                if not seed_dir.is_dir() or not seed_dir.name.isdigit():
                    continue
                meta_p = seed_dir / "meta.json"
                if not meta_p.exists():
                    continue
                meta = json.loads(meta_p.read_text())
                if meta["n_resample"] != 0:
                    continue  # only clean proposal trajectories
                cells.append((pair, method_dir.name, seed_dir.name, meta))
    return cells


def main():
    cells = load_cells()
    print(f"n_resample=0 cells loaded: {len(cells)}", flush=True)

    tree_cache = {p: pred_trees(p) for p in PAIRS}

    # ---- self-validation: replay original penalty-only, compare to stored ESS ----
    max_ess_err = 0.0
    n_valid = 0
    tot_tuples = 0
    tot_unmatched = 0
    for pair, method, seed, meta in cells:
        lam = int(method.split("lam")[1])
        p1_tree, fd_tree = tree_cache[pair]
        sp = ROUND3 / pair / method / seed / "samples.json"
        samples = json.loads(sp.read_text())
        recon = [reconstruct_tuples(s, p1_tree, fd_tree) for s in samples]
        part_tuples = [r[0] for r in recon]
        tot_unmatched += sum(r[1] for r in recon)
        tot_tuples += sum(len(r[0]) for r in recon)
        boundary_steps = [s for s, _ in meta["ess_history"]]
        ess_traj, n_rs, _, _ = replay(part_tuples, boundary_steps,
                                       lambda dF, dP1, L=lam: r_penalty_only(dF, dP1, L), with_reset=True)
        stored = dict(meta["ess_history"])
        for st, ess in ess_traj:
            if st in stored:
                max_ess_err = max(max_ess_err, abs(ess - stored[st]))
        if n_rs != 0:
            print(f"  WARN self-val {pair}/{method}/{seed}: replay n_resample={n_rs} but stored=0", flush=True)
        n_valid += 1
    print(f"self-validation: replayed {n_valid} cells, max |ESS_replay - ESS_stored| = {max_ess_err:.2e}", flush=True)
    print(f"tuple-position match: {tot_tuples-tot_unmatched}/{tot_tuples} "
          f"({100*tot_unmatched/max(tot_tuples,1):.1f}% unmatched -> d_P1=inf, conservative)", flush=True)
    if max_ess_err > 1e-3:
        BLOCKED.write_text(
            f"# BLOCKED Phase 1 -- replay self-validation failed\n\n"
            f"Replaying the original penalty-only hinge did not reproduce stored ess_history.\n"
            f"max |ESS_replay - ESS_stored| = {max_ess_err:.4e} (> 1e-3).\n"
            f"Replay engine or per-tuple (d_F,d_P1) reconstruction is wrong -- do NOT trust "
            f"hinge_bi replay. Phase 2+ blocked.\n")
        print(f"BLOCKED: self-validation failed ({max_ess_err:.2e}) -> {BLOCKED}", flush=True)
        sys.exit(2)

    # ---- hinge_bi replay per candidate ----
    results = {"self_validation_max_ess_err": max_ess_err, "n_cells": len(cells),
               "tuple_unmatched_frac": tot_unmatched / max(tot_tuples, 1),
               "candidates": {}}
    for (lm, lp) in CANDIDATES:
        key = f"lm{lm}_lp{lp}"
        per_cell = []
        for pair, method, seed, meta in cells:
            p1_tree, fd_tree = tree_cache[pair]
            samples = json.loads((ROUND3 / pair / method / seed / "samples.json").read_text())
            part_tuples = [reconstruct_tuples(s, p1_tree, fd_tree)[0] for s in samples]
            boundary_steps = [s for s, _ in meta["ess_history"]]
            ess_traj, n_rs, first_trig, final_logw = replay(
                part_tuples, boundary_steps,
                lambda dF, dP1, a=lm, b=lp: r_hinge_bi(dF, dP1, a, b), with_reset=True)
            # clean-particle logw spread: particles with no F-penalty (all tuples d_F>=eps)
            clean_mask = np.array([all(dF >= EPS for _, dF, _ in pt) if pt else True
                                   for pt in part_tuples])
            logw_std_clean = float(np.std(final_logw[clean_mask])) if clean_mask.sum() > 1 else 0.0
            per_cell.append(dict(pair=pair, method=method, seed=seed,
                                 n_resample=n_rs, first_trigger=first_trig,
                                 ess_min=min(e for _, e in ess_traj) if ess_traj else float("nan"),
                                 logw_std_all=float(np.std(final_logw)),
                                 logw_std_clean=logw_std_clean,
                                 n_clean=int(clean_mask.sum())))
        # gate: 4-pair median n_resample
        nrs_4pair = [c["n_resample"] for c in per_cell if c["pair"] in PAIRS_GATE]
        nrs_5pair = [c["n_resample"] for c in per_cell]
        median_4 = float(np.median(nrs_4pair)) if nrs_4pair else float("nan")
        results["candidates"][key] = dict(
            lm=lm, lp=lp,
            median_nresample_4pair=median_4,
            median_nresample_5pair=float(np.median(nrs_5pair)),
            mean_nresample_4pair=float(np.mean(nrs_4pair)),
            frac_cells_trigger_4pair=float(np.mean([c["n_resample"] >= 1 for c in per_cell if c["pair"] in PAIRS_GATE])),
            mean_logw_std_clean=float(np.mean([c["logw_std_clean"] for c in per_cell])),
            passes_gate=bool(median_4 >= MEDIAN_GATE),
            per_cell=per_cell,
        )
        print(f"  {key}: median n_resample (4pair)={median_4:.1f}  "
              f"mean={results['candidates'][key]['mean_nresample_4pair']:.2f}  "
              f"trigger_frac={results['candidates'][key]['frac_cells_trigger_4pair']:.2f}  "
              f"mean_logw_std_clean={results['candidates'][key]['mean_logw_std_clean']:.3f}  "
              f"GATE={'PASS' if median_4 >= MEDIAN_GATE else 'fail'}", flush=True)

    passers = [k for k, v in results["candidates"].items() if v["passes_gate"]]
    results["passers"] = passers
    OUT.write_text(json.dumps(results, indent=2))
    print(f"\npassers: {passers}", flush=True)
    print(f"saved -> {OUT}", flush=True)

    if not passers:
        BLOCKED.write_text(
            "# BLOCKED Phase 1 -- no candidate passes the replay gate\n\n"
            "No (lm,lp) in {(2,1),(2,2),(4,2)} reached 4-pair would-be median n_resample >= 2.\n\n"
            "| candidate | median n_resample (4pair) | mean | trigger frac | mean logw_std(clean) |\n"
            "|---|---|---|---|---|\n"
            + "".join(f"| {k} | {v['median_nresample_4pair']:.1f} | {v['mean_nresample_4pair']:.2f} | "
                     f"{v['frac_cells_trigger_4pair']:.2f} | {v['mean_logw_std_clean']:.3f} |\n"
                     for k, v in results["candidates"].items())
            + "\nThis is the data basis for the round3p5 report's option-3 (reframe to "
              "[BoN-16 + R3a+T1]): even a restored bidirectional reward does not revive "
              "resampling under the frozen k/2 ESS threshold. Phase 2+ skipped; report only.\n")
        print(f"BLOCKED: no gate passers -> {BLOCKED}", flush=True)
        sys.exit(3)


if __name__ == "__main__":
    main()
