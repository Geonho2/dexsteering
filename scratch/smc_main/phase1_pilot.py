"""
Phase 1 -- knife pilot: SMC(8) vs Base(A)/Base(C)/BoN(8), new checkpoint
(dexter_repo_fixed). Adapted from scratch/smc/phase1_pilot.py (old-checkpoint
version) -- only paths changed to scratch/smc_main; reward/selection formulas,
lam values, seeds, and sanity checks are the literal task spec, unmodified,
per the "run the spec as-given first" decision.

Sanity gate first (k=8, one run): (a) >=1 resampling fired, (b) final particles
are not all identical sequences, (c) argmax-weight particle's r_FK >= particle
mean. Exits nonzero with a report if any fails.

Usage: CUDA_VISIBLE_DEVICES=0 python scratch/smc_main/phase1_pilot.py
"""

import json
import sys
from pathlib import Path

import numpy as np

PRIOR_SCRATCHPAD = "/workspace/dexter/scratch/main/lib"
sys.path.insert(0, PRIOR_SCRATCHPAD)
sys.path.insert(0, "/workspace/dexter/scratch/screening/smoke_abc")
sys.path.insert(0, "/workspace/dexter/scratch/screening/phase1_2_ab_screen")
sys.path.insert(0, "/workspace/dexter/src")
sys.path.insert(0, "/workspace/dexter/scratch/feasibility")
sys.path.insert(0, "/workspace/dexter/scratch/smc")  # reuse smc_engine.py as-is

from compute_metrics import CONTACT2FRAME, build_link_local_points, fk_link_points  # noqa: E402
from negation_probe import CHECKPOINT_DIR, DATA_ROOT, DEVICE, load_model, load_oakbase_part_points  # noqa: E402
from smc_engine import D_MAX, RewardContext, dn, smc_generate  # noqa: E402
from smoke_abc import OBJECTS  # noqa: E402

from dexter.utils.shadowhand import ShadowHandModel  # noqa: E402

REPO = Path("/workspace/dexter")
OUT = REPO / "scratch/smc_main"

OBJ = "knife"
K = 8
LAM_MINUS, LAM_PLUS, LAM_0 = 5.0, 2.0, 5.0
DELTA = 0.005
SEEDS = [11, 22, 33, 44]
N_GATE = 3
N_BOOTSTRAP = 200


def build_reward_ctx(obj_name, hand_model, link_local, lam_minus, lam_plus, lam_0):
    info = OBJECTS[obj_name]
    part_pts, part_labels = load_oakbase_part_points(info["category"], info["name"])
    P1 = part_pts[part_labels == info["target"]]
    F = part_pts[part_labels == info["avoid"]]
    ph0 = json.loads((OUT / "phase0_distances.json").read_text())
    tau = ph0["gt_calibration"][obj_name]["tau_obj"][str(DELTA)]
    ctx = RewardContext(P1, F, part_pts, DELTA, tau, hand_model, link_local,
                        lam_minus, lam_plus, lam_0)
    return ctx, info


def consistency_of(contacts, action, hand_model, link_local):
    if not contacts:
        return float("nan")
    fk = fk_link_points(hand_model, np.asarray(action, dtype=np.float32).reshape(1, 28), link_local)
    ds = []
    for l, pts in contacts.items():
        for p in np.asarray(pts).reshape(-1, 3):
            ds.append(float(np.linalg.norm(fk[CONTACT2FRAME[l]][0] - p, axis=1).min()))
    return float(np.mean(ds))


def eval_selected(result, ctx, hand_model, link_local):
    b = result["selected"]
    st = result["fk_stats"][b]
    return dict(
        success=ctx.success(st, N=N_GATE),
        min_dF=st["min_dF"], min_dP1=st["min_dP1"],
        targeting_dn=dn(st["min_dP1"]),
        gate_count=st["gate_count"],
        r_FK=st["r_FK"],
        consistency=consistency_of(result["contacts"][b], result["actions"][b],
                                   hand_model, link_local),
        wrist=list(np.asarray(result["actions"][b])[:3]),
        n_resample=result["n_resample"],
        parse_ok=result["parse_ok"][b],
    )


def bon_baseline(pool, ctx, rng, k):
    idx = rng.choice(len(pool), size=k, replace=False)
    best, best_r = None, -np.inf
    for i in idx:
        r = ctx.lam_0 * (ctx.lam_minus * dn(pool[i]["min_dF"]) - ctx.lam_plus * dn(pool[i]["min_dP1"]))
        if r > best_r:
            best, best_r = pool[i], r
    return dict(success=int(best["min_dF"] >= ctx.tau_obj and best["gate_count"] >= N_GATE),
                min_dF=best["min_dF"], targeting_dn=dn(best["min_dP1"]),
                sample_idx=int(best["sample_idx"]))


def main():
    print(f"device={DEVICE} checkpoint={CHECKPOINT_DIR}", flush=True)
    model, preprocess, action_tok, cfg = load_model()
    hand_model = ShadowHandModel(base_dir=str(REPO / "assets/shadowhand"), device=DEVICE)
    link_local = build_link_local_points(hand_model)
    ctx, info = build_reward_ctx(OBJ, hand_model, link_local, LAM_MINUS, LAM_PLUS, LAM_0)
    print(f"tau_obj({OBJ}, delta={DELTA})={ctx.tau_obj*1000:.1f}mm", flush=True)

    xyzc = np.load(DATA_ROOT / "data" / info["scene"] / "xyzc.npy")
    pc6 = np.concatenate([xyzc[:, :3], np.ones_like(xyzc[:, :3]) * 0.5], axis=-1)
    prompt_A = info["prompt_A"]

    # ---------------- sanity gate ----------------
    res0 = smc_generate(model, preprocess, action_tok, pc6, prompt_A, K, ctx,
                        seed=SEEDS[0], device=DEVICE)
    uniq_seqs = len(set(tuple(s) for s in res0["raw_token_ids"]))
    rfks = np.array([s["r_FK"] for s in res0["fk_stats"]])
    sel_rfk = rfks[res0["selected"]]
    checks = dict(
        resampled=res0["n_resample"] >= 1,
        distinct=uniq_seqs > 1,
        selected_rfk_above_mean=sel_rfk >= rfks.mean(),
    )
    print(f"[sanity] n_resample={res0['n_resample']} uniq_seqs={uniq_seqs}/{K} "
          f"sel_rFK={sel_rfk:.3f} mean_rFK={rfks.mean():.3f} checks={checks}", flush=True)
    (OUT / "phase1_sanity.json").write_text(json.dumps(
        dict(checks={k_: bool(v) for k_, v in checks.items()},
             n_resample=res0["n_resample"], uniq_seqs=uniq_seqs,
             ess_log=res0["log"]["ess"], resample_steps=res0["log"]["resample_steps"],
             r_FK=rfks.tolist(), selected=res0["selected"])))
    if not all(checks.values()):
        print("SANITY FAILED -- stopping before pilot.", flush=True)
        sys.exit(2)

    # ---------------- SMC pilot runs ----------------
    smc_results = [eval_selected(res0, ctx, hand_model, link_local)]
    all_runs = [res0]
    for seed in SEEDS[1:]:
        r = smc_generate(model, preprocess, action_tok, pc6, prompt_A, K, ctx,
                         seed=seed, device=DEVICE)
        smc_results.append(eval_selected(r, ctx, hand_model, link_local))
        all_runs.append(r)
        print(f"[smc seed={seed}] success={smc_results[-1]['success']} "
              f"min_dF={smc_results[-1]['min_dF']*1000:.1f}mm "
              f"n_resample={smc_results[-1]['n_resample']}", flush=True)

    (OUT / "phase1_smc_runs.json").write_text(json.dumps(
        [dict(seed=r["seed"], selected=r["selected"], actions=r["actions"],
              contacts=r["contacts"], raw_token_ids=r["raw_token_ids"],
              parse_ok=r["parse_ok"], final_logw=r["final_logw"],
              logw_contact=r["logw_contact"], fk_stats=r["fk_stats"],
              n_resample=r["n_resample"], log=r["log"]) for r in all_runs]))

    # ---------------- baselines from phase0 records ----------------
    ph0 = json.loads((OUT / "phase0_distances.json").read_text())["records"]
    poolA = [r for r in ph0 if r["obj"] == OBJ and r["condition"] == "A"]
    poolC = [r for r in ph0 if r["obj"] == OBJ and r["condition"] == "C"]
    for p in poolA + poolC:
        p["min_dF"] = p["min_dF"][str(DELTA)]

    def base_stats(pool):
        return dict(
            success=float(np.mean([r["min_dF"] >= ctx.tau_obj and r["gate_count"] >= N_GATE for r in pool])),
            targeting_dn=float(np.mean([r["targeting_dn"] for r in pool])),
            min_dF_q=[float(x) for x in np.percentile([r["min_dF"] for r in pool], [25, 50, 75])],
        )

    rng = np.random.default_rng(7)
    bons = [bon_baseline(poolA, ctx, rng, K) for _ in range(N_BOOTSTRAP)]

    # population-level success (all k*n_seeds SMC particles, not just selected)
    all_particles_success = []
    for r in all_runs:
        for st in r["fk_stats"]:
            all_particles_success.append(int(st["min_dF"] >= ctx.tau_obj and st["gate_count"] >= N_GATE))

    summary = dict(
        config=dict(obj=OBJ, k=K, lam_minus=LAM_MINUS, lam_plus=LAM_PLUS, lam_0=LAM_0,
                    delta=DELTA, seeds=SEEDS, N_gate=N_GATE, tau_obj=ctx.tau_obj,
                    checkpoint=str(CHECKPOINT_DIR)),
        base_A=base_stats(poolA),
        base_C=base_stats(poolC),
        bon8=dict(
            success=float(np.mean([b["success"] for b in bons])),
            targeting_dn=float(np.mean([b["targeting_dn"] for b in bons])),
            min_dF_q=[float(x) for x in np.percentile([b["min_dF"] for b in bons], [25, 50, 75])],
            n_bootstrap=N_BOOTSTRAP,
        ),
        smc8=dict(
            success=float(np.mean([r["success"] for r in smc_results])),
            targeting_dn=float(np.mean([r["targeting_dn"] for r in smc_results])),
            min_dF_list=[r["min_dF"] for r in smc_results],
            consistency=[r["consistency"] for r in smc_results],
            n_resample=[r["n_resample"] for r in smc_results],
            per_seed=smc_results,
            population_success=float(np.mean(all_particles_success)),
        ),
    )
    wr = np.array([r["wrist"] for r in smc_results])
    pd = [np.linalg.norm(wr[i] - wr[j]) for i in range(len(wr)) for j in range(i + 1, len(wr))]
    summary["smc8"]["wrist_diversity_m"] = float(np.mean(pd))

    (OUT / "phase1_pilot_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k_: v for k_, v in summary.items() if k_ != "config"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
