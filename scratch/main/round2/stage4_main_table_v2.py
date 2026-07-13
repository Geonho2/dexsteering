"""
Round 2 Stage 4 — main table v2.

Rows: GT (carried over from round1, same samples/tau_obj), Base(A), Base(C),
BoN-A, BoN-C, SMC(decompose-C) [from smc_pred/smc_oracle], SMC-C [from
smcC_pred, pred mask only -- no smcC_oracle was generated].
Each selection row (BoN-A/BoN-C/SMC(decompose-C)/SMC-C) x {pred, oracle} mask
variant x {R0, R1, R2} selection rule -> 3 full tables.

Unit of replication for bootstrap CI = seed (N=16): for Base(A)/Base(C), the
per-seed value is the mean over that seed's 16 samples; for
BoN/SMC(decompose-C)/SMC-C rows, the per-seed value is the single selected
particle's metric. 95% CI via percentile bootstrap (B=2000) over the 16
per-seed values, for every row.

Usage: CUDA_VISIBLE_DEVICES=<free gpu> python scratch/main/round2/stage4_main_table_v2.py
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent / "diag"))
sys.path.insert(0, str(Path(__file__).parent / "lib"))
from metrics_lib import PAIRS, compute_metrics, load_pair_geometry  # noqa: E402

REPO = Path("/workspace/dexter")
ROUND1 = REPO / "scratch/main"
ROUND2 = REPO / "scratch/main/round2"
sys.path.insert(0, str(REPO / "src"))

from dexter.models.probe.grounding_scorer import GroundingScorer  # noqa: E402

GT_SANITY = json.loads((ROUND1 / "phase1_2_gt_sanity.json").read_text())
ROUND1_MAIN_TABLE = json.loads((ROUND1 / "main_table.json").read_text())
ROUND1_ISAAC = json.loads((ROUND1 / "phase4_isaac_results.json").read_text())
ROUND2_ISAAC = json.loads((ROUND2 / "round2_isaac_results.json").read_text())

OUT_JSON = ROUND2 / "main_table_v2.json"
OUT_MD = ROUND2 / "round2_report.md"

SEEDS = list(range(16))
N_GATE_THRESH = 3
PRED_THRESH = 0.5
N_BOOT = 2000
RNG = np.random.default_rng(0)


def get_valid(pair, method, seed):
    """SimSuccess array for (pair, method, seed): round2 first, else round1
    (for gen_A/gen_C seeds 0-3, which are round1-reused symlinks)."""
    r2 = ROUND2_ISAAC.get(pair, {}).get(method, {}).get(str(seed))
    if r2:
        return r2["valid"]
    r1 = ROUND1_ISAAC.get(pair, {}).get(method, {}).get(str(seed))
    if r1:
        return r1["valid"]
    return None


def load_samples(pair, method, seed):
    sp = ROUND2 / pair / method / str(seed) / "samples.json"
    if not sp.exists():
        return None
    return json.loads(sp.read_text())


def select(metrics, dist_key, viol_key, rule):
    gate_ok = [i for i, m in enumerate(metrics) if m["n_gate"] >= N_GATE_THRESH]
    if not gate_ok:
        return max(range(len(metrics)), key=lambda i: metrics[i]["min_dF"]), True
    clean = [i for i in gate_ok if not metrics[i][viol_key]]
    if not clean:
        return max(gate_ok, key=lambda i: metrics[i]["min_dF"]), True
    if rule == "R0":
        best = max(clean, key=lambda i: metrics[i][dist_key])
    elif rule == "R1":
        best = max(clean, key=lambda i: (metrics[i]["n_gate"], metrics[i][dist_key]))
    elif rule == "R2":
        best = max(clean, key=lambda i: (metrics[i]["n_gate"], -metrics[i]["FCR"]))
    return best, False


def bootstrap_ci(values):
    values = np.array([v for v in values if v is not None], dtype=np.float64)
    if len(values) == 0:
        return float("nan"), float("nan"), float("nan")
    means = np.array([RNG.choice(values, size=len(values), replace=True).mean() for _ in range(N_BOOT)])
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(values.mean()), float(lo), float(hi)


def per_seed_pool_metrics(pair, method, geom, tau_obj, min_dF_key="min_dF"):
    """Returns {seed: (metrics_list, sim_list)} for a pool method (16 samples/seed)."""
    out = {}
    for seed in SEEDS:
        samples = load_samples(pair, method, seed)
        if samples is None:
            continue
        actions = np.array([s["action"] for s in samples], dtype=np.float32)[:, :28]
        m = compute_metrics(actions, geom, tau_obj)
        sim = get_valid(pair, method, seed)
        if sim is None:
            continue
        out[seed] = (m, sim)
    return out


def base_row(pool_metrics):
    """Base(A)/Base(C): per-seed mean over the 16 in-seed samples, then
    bootstrap over the 16 seed-means."""
    per_seed_csr, per_seed_sim, per_seed_avoid, per_seed_fcr = [], [], [], []
    for seed, (m, sim) in pool_metrics.items():
        csr = [bool(mm["avoid"] and s) for mm, s in zip(m, sim)]
        per_seed_csr.append(np.mean(csr))
        per_seed_sim.append(np.mean(sim))
        per_seed_avoid.append(np.mean([mm["avoid"] for mm in m]))
        per_seed_fcr.append(np.mean([mm["FCR"] for mm in m]))
    return dict(
        CSR=bootstrap_ci(per_seed_csr), SimSuccess=bootstrap_ci(per_seed_sim),
        AvoidRate=bootstrap_ci(per_seed_avoid), FCR=bootstrap_ci(per_seed_fcr),
        n_seeds=len(per_seed_csr),
    )


def selection_row(pool_metrics, dist_key, viol_key, rule):
    per_seed_csr, per_seed_sim, per_seed_avoid, per_seed_fcr, no_clean = [], [], [], [], []
    for seed, (m, sim) in pool_metrics.items():
        idx, nc = select(m, dist_key, viol_key, rule)
        per_seed_csr.append(bool(m[idx]["avoid"] and sim[idx]))
        per_seed_sim.append(bool(sim[idx]))
        per_seed_avoid.append(m[idx]["avoid"])
        per_seed_fcr.append(m[idx]["FCR"])
        no_clean.append(nc)
    return dict(
        CSR=bootstrap_ci(per_seed_csr), SimSuccess=bootstrap_ci(per_seed_sim),
        AvoidRate=bootstrap_ci(per_seed_avoid), FCR=bootstrap_ci(per_seed_fcr),
        no_clean_rate=float(np.mean(no_clean)) if no_clean else float("nan"),
        n_seeds=len(per_seed_csr),
    )


def fmt_ci(t):
    mean, lo, hi = t
    if np.isnan(mean):
        return "—"
    return f"{mean:.3f} [{lo:.3f},{hi:.3f}]"


def main():
    scorer = GroundingScorer(str(REPO / "checkpoints/grounding_probe_v0"), device="cuda")
    all_results = {}

    for pair, info in PAIRS.items():
        print(f"\n=== {pair} ===", flush=True)
        tau_obj = GT_SANITY[pair]["tau_obj_mm"] / 1000.0
        geom = load_pair_geometry(pair)

        canon_table = scorer.canonical_table
        avoid_canon = canon_table.get(info["avoid"], {}).get("canonical", info["avoid"])
        scorer.prepare(geom["part_pts"])
        f_prob = scorer.score(geom["part_pts"], avoid_canon).cpu().numpy()
        F_pred_pts = geom["part_pts"][f_prob >= PRED_THRESH]
        from scipy.spatial import cKDTree
        F_delta_pred = F_pred_pts[geom["P1_tree"].query(F_pred_pts)[0] > 0.005] if len(F_pred_pts) else F_pred_pts
        Fd_pred_tree = cKDTree(F_delta_pred) if len(F_delta_pred) else None

        # augment each pool's metrics with a pred-mask min_dF/violation for pred-variant selection
        def compute_metrics_with_pred(actions):
            m = compute_metrics(actions, geom, tau_obj)
            if Fd_pred_tree is None:
                for mm in m:
                    mm["min_dF_pred"], mm["violation_pred"] = float("inf"), False
                return m
            fk = None
            from metrics_lib import fk_all, per_link_min
            fk = fk_all(actions)
            min_dF_pred = np.stack(list(per_link_min(fk, Fd_pred_tree).values())).min(axis=0)
            for i, mm in enumerate(m):
                mm["min_dF_pred"] = float(min_dF_pred[i])
                mm["violation_pred"] = bool(min_dF_pred[i] < tau_obj)
            return m

        def pool_with_pred(method):
            out = {}
            for seed in SEEDS:
                samples = load_samples(pair, method, seed)
                if samples is None:
                    continue
                actions = np.array([s["action"] for s in samples], dtype=np.float32)[:, :28]
                m = compute_metrics_with_pred(actions)
                sim = get_valid(pair, method, seed)
                if sim is None:
                    continue
                out[seed] = (m, sim)
            return out

        gen_A_pool = pool_with_pred("gen_A")
        gen_C_pool = pool_with_pred("gen_C")
        smc_pred_pool = pool_with_pred("smc_pred")
        smc_oracle_pool = pool_with_pred("smc_oracle")
        smcC_pred_pool = pool_with_pred("smcC_pred")

        pair_out = {"GT": ROUND1_MAIN_TABLE[pair]["rows"]["GT"]}
        pair_out["Base(A)"] = base_row(gen_A_pool)
        pair_out["Base(C)"] = base_row(gen_C_pool)

        for rule in ["R0", "R1", "R2"]:
            pair_out[f"BoN-A(pred)_{rule}"] = selection_row(gen_A_pool, "min_dF_pred", "violation_pred", rule)
            pair_out[f"BoN-A(oracle)_{rule}"] = selection_row(gen_A_pool, "min_dF", "violation", rule)
            pair_out[f"BoN-C(pred)_{rule}"] = selection_row(gen_C_pool, "min_dF_pred", "violation_pred", rule)
            pair_out[f"BoN-C(oracle)_{rule}"] = selection_row(gen_C_pool, "min_dF", "violation", rule)
            pair_out[f"SMC(decompose-C)(pred)_{rule}"] = selection_row(smc_pred_pool, "min_dF_pred", "violation_pred", rule)
            pair_out[f"SMC(decompose-C)(oracle)_{rule}"] = selection_row(smc_oracle_pool, "min_dF", "violation", rule)
            pair_out[f"SMC-C(pred)_{rule}"] = selection_row(smcC_pred_pool, "min_dF_pred", "violation_pred", rule)

        all_results[pair] = pair_out
        print(f"  R0 CSR: BoN-A(pred)={fmt_ci(pair_out['BoN-A(pred)_R0']['CSR'])}  "
              f"BoN-C(pred)={fmt_ci(pair_out['BoN-C(pred)_R0']['CSR'])}  "
              f"SMC(decompose-C)(pred)={fmt_ci(pair_out['SMC(decompose-C)(pred)_R0']['CSR'])}  "
              f"SMC-C(pred)={fmt_ci(pair_out['SMC-C(pred)_R0']['CSR'])}", flush=True)

    def json_default(o):
        if isinstance(o, tuple):
            return list(o)
        raise TypeError

    OUT_JSON.write_text(json.dumps(all_results, indent=2, default=json_default))
    print(f"\nsaved -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
