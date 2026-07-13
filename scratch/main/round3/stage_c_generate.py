"""Round 3 Stage C -- potential reparameterization pilot.

Candidates (all GT-free: s_phi/pred geometry only, via
scratch/main/round3/pred_masks_and_thresholds.json precomputed by
stage_b0_pred_masks.py):
  P0 (control): current binary/dn-based reward, eps=10mm -- NOT regenerated
                here, round2's smc_pred pool is reused as-is.
  P1 (continuous hinge): r_j = -lam*max(0, 1-d(p_j,F_delta_infer)/eps),
                eps=10mm fixed, G_j=exp(r_j).
  P2 (geometry-adaptive eps): same as P1, eps = tau_free (Stage B's T2
                formula, pred-mask geometric quantile, precomputed per pair).
  P3 (contact-set checkpoint): P2 + one extra potential G_mid=exp(-lam_mid*v)
                fired the instant the contact-tuple list closes, lam_mid=2.0
                fixed (not swept).

Grid: 5 pairs x lam in {1,2} x {P1,P2,P3} x smc_pred (proposal=grip_prompt
from prompt_decompose, matching round2's smc_pred convention) x seed 0..7,
k=16. The FK-final reward term (lam_0*r_FK) is kept exactly as round1/round2
defined it (lam_minus=5.0/lam_plus=2.0/lam_0=5.0, unchanged), evaluated
against the same pred trees as the token-level potential -- P1/P2/P3 only
replace the *token-level* r_tok formula (see smc_engine.py's reward_mode
docstring); this is a deliberate, explicitly-flagged design choice since the
spec doesn't say what to do with the FK-final term, documented in
round3_report.md rather than silently invented.

Resumable: per-cell DONE marker + progress.json heartbeat, same pattern as
round2/phase_r2_generate.py.

Usage:
  CUDA_VISIBLE_DEVICES=0 python scratch/main/round3/stage_c_generate.py --smoke
  CUDA_VISIBLE_DEVICES=0 nohup python scratch/main/round3/stage_c_generate.py --full &
"""

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

REPO = Path("/workspace/dexter")
ROUND1 = REPO / "scratch/main"
ROUND2 = REPO / "scratch/main/round2"
ROUND3 = REPO / "scratch/main/round3"
sys.path.insert(0, str(ROUND1 / "lib"))
sys.path.insert(0, str(ROUND2 / "lib"))
sys.path.insert(0, str(REPO / "scratch/feasibility"))
sys.path.insert(0, str(REPO / "scratch/smc"))
sys.path.insert(0, str(REPO / "src"))

from compute_metrics import build_link_local_points, fk_link_points  # noqa: E402
from negation_probe import DATA_ROOT, DEVICE, build_batch, load_model  # noqa: E402
from prompt_decompose import decompose  # noqa: E402
from smc_engine import RewardContext, smc_generate  # noqa: E402

from dexter.utils.shadowhand import ShadowHandModel  # noqa: E402

K = 16
TEMPERATURE, TOP_K = 4.0, 50
MAX_NEW_TOKENS = 256
SEEDS = list(range(8))
LAMBDAS = [1.0, 2.0]
VARIANTS = ["P1", "P2", "P3"]
LAM_MINUS, LAM_PLUS, LAM_0 = 5.0, 2.0, 5.0  # frozen FK-final-term constants (round1/round2, unchanged)
LAM_MID = 2.0
EPS_P1 = 0.010

PROGRESS_PATH = ROUND3 / "progress_stage_c.json"
THRESH = json.loads((ROUND3 / "pred_masks_and_thresholds.json").read_text())
CATEGORY_VOCAB = json.loads((REPO / "assets/grounding/category_part_vocab.json").read_text())

PAIRS = {
    "mug": dict(scene="S10001", category="mug", name="mug_s001", obj_display="mug",
                target="mug_handle", avoid="mug_body",
                prompt_C="To use a mug, grip the handle with three fingers to lift it efficiently. Avoid touching the body."),
    "wineglass": dict(scene="C14001", category="wineglass", name="contactpose_wineglass", obj_display="wineglass",
                       target="wineglass_stem", avoid="wineglass_bowl",
                       prompt_C="To grasp a wineglass, use three fingers to hold the stem securely. Avoid touching the bowl."),
    "flashlight": dict(scene="C23001", category="flashlight", name="contactpose_flashlight", obj_display="flashlight",
                        target="flashlight_handle", avoid="bulb_and_reflector",
                        prompt_C="To use a flashlight, grip the handle with four fingers for a secure hold. Avoid touching the bulb and reflector."),
    "trigger_sprayer": dict(scene="s01103", category="trigger_sprayer", name="trigger_sprayer_s103", obj_display="trigger sprayer",
                             target="bottle_body", avoid="trigger",
                             prompt_C="To use a trigger sprayer, grip the bottle body with four fingers for a secure hold. Avoid touching the trigger."),
    "lotion_pump": dict(scene="s02101", category="lotion_bottle", name="lotion_pump_s101", obj_display="lotion pump",
                         target="bottle_body", avoid="pump_head",
                         prompt_C="To use a lotion pump, grip the bottle body with four fingers for a secure hold. Avoid touching the pump head."),
}


def load_progress():
    if PROGRESS_PATH.exists():
        return json.loads(PROGRESS_PATH.read_text())
    return dict(started=time.time(), cells_done=[], cells_failed={}, last_update=None, throughput=[])


def save_progress(progress):
    progress["last_update"] = time.time()
    PROGRESS_PATH.write_text(json.dumps(progress, indent=2))


def cell_dir(pair, method, seed):
    return ROUND3 / pair / method / str(seed)


def marker_path(pair, method, seed):
    return cell_dir(pair, method, seed) / "DONE"


def cell_done(pair, method, seed):
    return marker_path(pair, method, seed).exists()


def save_samples(pair, method, seed, records, extra_meta=None):
    out_dir = cell_dir(pair, method, seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "samples.json").write_text(json.dumps(records))
    if extra_meta:
        (out_dir / "meta.json").write_text(json.dumps(extra_meta, indent=2))
    marker_path(pair, method, seed).write_text(str(time.time()))


def run_smc_cell(model, preprocess, action_tok, pc6, prompt, ctx, seed):
    result = smc_generate(model, preprocess, action_tok, pc6, prompt, K, ctx,
                           seed=seed, temperature=TEMPERATURE, top_k=TOP_K,
                           max_new_tokens=MAX_NEW_TOKENS, device=DEVICE, use_smc=True)
    records = [
        dict(sample_idx=i, seed=seed, action=result["actions"][i],
             contacts=result["contacts"][i], parse_ok=result["parse_ok"][i],
             penalty_events=result["log"]["penalty_events"][i])
        for i in range(K)
    ]
    diag = dict(
        selected=result["selected"], n_resample=result["n_resample"],
        ess_history=result["log"]["ess"], resample_steps=result["log"]["resample_steps"],
        n_unique_ancestors=result["log"]["n_unique_ancestors"],
        final_ancestor=result["log"]["final_ancestor"],
        final_logw=result["final_logw"], prompt=prompt,
    )
    return records, diag


def build_contexts(pair, info, hand_model, link_local):
    tau_obj_placeholder = THRESH[pair]["tau_free_T2_pred"]  # unused by hinge r_tok/mid_checkpoint;
                                                              # kept GT-free rather than referencing GT_SANITY
    P1_pred = np.asarray(THRESH[pair]["P1_pred_pts"], dtype=np.float64)
    F_pred = np.asarray(THRESH[pair]["F_pred_pts"], dtype=np.float64)
    all_pts = np.concatenate([P1_pred, F_pred], axis=0)  # obj_tree only used by fk_stats' gate_count
                                                           # (unused downstream here) and success() (unused)
    eps_p2p3 = THRESH[pair]["tau_free_T2_pred"]

    ctxs = {}
    for lam in LAMBDAS:
        ctxs[("P1", lam)] = RewardContext(
            P1_pred, F_pred, all_pts, 0.005, tau_obj_placeholder, hand_model, link_local,
            LAM_MINUS, LAM_PLUS, LAM_0, reward_mode="hinge", eps=EPS_P1, lam_hinge=lam,
        )
        ctxs[("P2", lam)] = RewardContext(
            P1_pred, F_pred, all_pts, 0.005, tau_obj_placeholder, hand_model, link_local,
            LAM_MINUS, LAM_PLUS, LAM_0, reward_mode="hinge", eps=eps_p2p3, lam_hinge=lam,
        )
        ctxs[("P3", lam)] = RewardContext(
            P1_pred, F_pred, all_pts, 0.005, tau_obj_placeholder, hand_model, link_local,
            LAM_MINUS, LAM_PLUS, LAM_0, reward_mode="hinge", eps=eps_p2p3, lam_hinge=lam,
            use_mid_checkpoint=True, lam_mid=LAM_MID,
        )
    return ctxs


def run_pair(pair, info, model, preprocess, action_tok, hand_model, link_local, seeds, progress):
    print(f"\n=== {pair} ===", flush=True)
    dec = decompose(pair, info["obj_display"], info["prompt_C"], info["target"], info["avoid"],
                     CATEGORY_VOCAB[info["category"]])
    print(f"  decompose: parse_ok={dec.parse_ok} fallback={dec.used_fallback} grip_prompt={dec.grip_prompt!r}",
          flush=True)
    cell_dir(pair, "smc_pred_P1_lam1", 0).parent.parent.mkdir(parents=True, exist_ok=True)
    (ROUND3 / pair / "decompose.json").write_text(json.dumps(dec.__dict__, indent=2))

    ctxs = build_contexts(pair, info, hand_model, link_local)

    xyzc = np.load(DATA_ROOT / "data" / info["scene"] / "xyzc.npy")
    pc6 = np.concatenate([xyzc[:, :3], np.ones_like(xyzc[:, :3]) * 0.5], axis=-1)

    for variant in VARIANTS:
        for lam in LAMBDAS:
            method = f"smc_pred_{variant}_lam{int(lam)}"
            ctx = ctxs[(variant, lam)]
            for seed in seeds:
                if cell_done(pair, method, seed):
                    continue
                try:
                    t0 = time.time()
                    recs, diag = run_smc_cell(model, preprocess, action_tok, pc6, dec.grip_prompt, ctx, seed)
                    save_samples(pair, method, seed, recs, extra_meta=diag)
                    dt = time.time() - t0
                    progress["throughput"].append(dt)
                    print(f"  [{method} seed{seed}] ok n_resample={diag['n_resample']} "
                          f"n_unique_anc={diag['n_unique_ancestors']} ({dt:.1f}s)", flush=True)
                except Exception as e:
                    print(f"  [{method} seed{seed}] FAILED: {e}", flush=True)
                    traceback.print_exc()
                    progress["cells_failed"][f"{pair}/{method}/{seed}"] = str(e)
                progress["cells_done"].append(f"{pair}/{method}/{seed}")
                save_progress(progress)
                torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="1 pair (mug), 1 seed, all 3 variants x 2 lam")
    ap.add_argument("--full", action="store_true")
    args = ap.parse_args()

    ROUND3.mkdir(parents=True, exist_ok=True)
    progress = load_progress()

    model, preprocess, action_tok, cfg = load_model()
    hand_model = ShadowHandModel(base_dir=str(REPO / "assets/shadowhand"), device=DEVICE)
    link_local = build_link_local_points(hand_model)

    if args.smoke:
        print("=== SMOKE TEST: mug, seed=0 only ===", flush=True)
        run_pair("mug", PAIRS["mug"], model, preprocess, action_tok, hand_model, link_local, [0], progress)
        print("\n=== SMOKE TEST DONE ===", flush=True)
        return

    t_start = time.time()
    pair_names = list(PAIRS.keys())
    for i, pair in enumerate(pair_names):
        run_pair(pair, PAIRS[pair], model, preprocess, action_tok, hand_model, link_local, SEEDS, progress)
        elapsed = time.time() - t_start
        done_pairs = i + 1
        avg_per_pair = elapsed / done_pairs
        eta = avg_per_pair * (len(pair_names) - done_pairs)
        print(f"\n[ETA] {done_pairs}/{len(pair_names)} pairs done, elapsed={elapsed/60:.1f}min, "
              f"est. remaining={eta/60:.1f}min", flush=True)

    print("\n=== ALL PAIRS DONE ===", flush=True)


if __name__ == "__main__":
    main()
