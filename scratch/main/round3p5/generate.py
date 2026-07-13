"""Round 3.5 Phase 2 -- P1 hinge potential, global-lambda upward sweep.

Approved change (user-approved, see round3p5 spec): extend the single-global-
lambda candidate set for P1 (continuous hinge, eps=10mm FIXED,
r_j = -lam*max(0, 1-d/eps), G_j = exp(r_j)) to {4, 8, 16}. Everything else
frozen: definitions, eval metrics, generation constants (T=4.0, top_k=50,
k=16), selection rule (R3a) and threshold (T1=10mm), eps=10mm, proposal =
round3's decompose grip_prompt. P2/P3 out of scope.

Grid: 5 pairs x P1 x lam in {4,8,16} x seeds 0-7, k=16 = 120 cells.
Cell layout matches round3: {pair}/smc_pred_P1_lam{L}/{seed}/
  (samples.json, meta.json, DONE).
Diagnostic logs (required for Phase 4 D1/D3): per-step ESS history,
n_resample, n_unique_ancestors, penalty_events, final_ancestor (lineage).

Idempotent: cells with DONE are skipped. Failed cells are retried once, then
recorded in FAILED_{pair}_{method}_{seed}.md and the pipeline continues.

Usage:
  CUDA_VISIBLE_DEVICES=<gpu> python scratch/main/round3p5/generate.py --smoke
      (wineglass x lam=8 x seed 0 only; exits 3 if n_resample=0)
  CUDA_VISIBLE_DEVICES=<gpu> python scratch/main/round3p5/generate.py --smoke --lam 16
      (fallback smoke at lam=16)
  CUDA_VISIBLE_DEVICES=<gpu> python scratch/main/round3p5/generate.py --full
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
R35 = REPO / "scratch/main/round3p5"
sys.path.insert(0, str(ROUND1 / "lib"))
sys.path.insert(0, str(ROUND2 / "lib"))
sys.path.insert(0, str(REPO / "scratch/feasibility"))
sys.path.insert(0, str(REPO / "scratch/smc"))
sys.path.insert(0, str(REPO / "src"))

from compute_metrics import build_link_local_points  # noqa: E402
from negation_probe import DATA_ROOT, DEVICE, load_model  # noqa: E402
from prompt_decompose import decompose  # noqa: E402
from smc_engine import RewardContext, smc_generate  # noqa: E402

from dexter.utils.shadowhand import ShadowHandModel  # noqa: E402

K = 16
TEMPERATURE, TOP_K = 4.0, 50
MAX_NEW_TOKENS = 256
SEEDS = list(range(8))
LAMBDAS = [4, 8, 16]  # approved sweep; DO NOT extend beyond this set
EPS_P1 = 0.010
LAM_MINUS, LAM_PLUS, LAM_0 = 5.0, 2.0, 5.0  # frozen FK-final-term constants

THRESH = json.loads((ROUND3 / "pred_masks_and_thresholds.json").read_text())
CATEGORY_VOCAB = json.loads((REPO / "assets/grounding/category_part_vocab.json").read_text())
PROGRESS_MD = R35 / "progress.md"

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


def log_progress(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}\n"
    with open(PROGRESS_MD, "a") as f:
        f.write(line)
    print(line, end="", flush=True)


def cell_dir(pair, method, seed):
    return R35 / pair / method / str(seed)


def cell_done(pair, method, seed):
    return (cell_dir(pair, method, seed) / "DONE").exists()


def save_samples(pair, method, seed, records, extra_meta):
    out_dir = cell_dir(pair, method, seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "samples.json").write_text(json.dumps(records))
    (out_dir / "meta.json").write_text(json.dumps(extra_meta, indent=2))
    (out_dir / "DONE").write_text(str(time.time()))


def build_ctx(pair, lam, hand_model, link_local):
    P1_pred = np.asarray(THRESH[pair]["P1_pred_pts"], dtype=np.float64)
    F_pred = np.asarray(THRESH[pair]["F_pred_pts"], dtype=np.float64)
    all_pts = np.concatenate([P1_pred, F_pred], axis=0)
    tau_placeholder = THRESH[pair]["tau_free_T2_pred"]  # unused by hinge r_tok
    return RewardContext(P1_pred, F_pred, all_pts, 0.005, tau_placeholder, hand_model, link_local,
                          LAM_MINUS, LAM_PLUS, LAM_0, reward_mode="hinge", eps=EPS_P1, lam_hinge=float(lam))


def run_cell(model, preprocess, action_tok, pc6, prompt, ctx, pair, method, seed):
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
        final_logw=result["final_logw"], logw_contact=result["logw_contact"],
        prompt=prompt,
    )
    save_samples(pair, method, seed, records, diag)
    return diag


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--lam", type=int, default=8, help="smoke lambda (8 default, 16 fallback)")
    ap.add_argument("--full", action="store_true")
    args = ap.parse_args()

    R35.mkdir(parents=True, exist_ok=True)
    model, preprocess, action_tok, cfg = load_model()
    hand_model = ShadowHandModel(base_dir=str(REPO / "assets/shadowhand"), device=DEVICE)
    link_local = build_link_local_points(hand_model)

    dec_cache = {}

    def get_prompt(pair):
        if pair not in dec_cache:
            info = PAIRS[pair]
            dec = decompose(pair, info["obj_display"], info["prompt_C"], info["target"], info["avoid"],
                             CATEGORY_VOCAB[info["category"]])
            (R35 / pair).mkdir(parents=True, exist_ok=True)
            (R35 / pair / "decompose.json").write_text(json.dumps(dec.__dict__, indent=2))
            dec_cache[pair] = dec.grip_prompt
        return dec_cache[pair]

    def get_pc6(pair):
        xyzc = np.load(DATA_ROOT / "data" / PAIRS[pair]["scene"] / "xyzc.npy")
        return np.concatenate([xyzc[:, :3], np.ones_like(xyzc[:, :3]) * 0.5], axis=-1)

    if args.smoke:
        pair, lam, seed = "wineglass", args.lam, 0
        method = f"smc_pred_P1_lam{lam}"
        log_progress(f"SMOKE start: {pair}/{method}/seed{seed}")
        ctx = build_ctx(pair, lam, hand_model, link_local)
        diag = run_cell(model, preprocess, action_tok, get_pc6(pair), get_prompt(pair), ctx, pair, method, seed)
        n_ess = len(diag["ess_history"])
        log_progress(f"SMOKE done: n_resample={diag['n_resample']} ess_steps={n_ess} "
                     f"ess_min={min(e[1] for e in diag['ess_history']):.2f} "
                     f"n_unique_anc={diag['n_unique_ancestors']}")
        if n_ess == 0:
            log_progress("SMOKE FAIL: no ESS history recorded")
            sys.exit(4)
        if diag["n_resample"] == 0:
            log_progress(f"SMOKE: n_resample=0 at lam={lam}")
            sys.exit(3)
        log_progress("SMOKE PASS")
        return

    # ---- full grid ----
    t_start = time.time()
    for pair in PAIRS:
        prompt = get_prompt(pair)
        pc6 = get_pc6(pair)
        for lam in LAMBDAS:
            method = f"smc_pred_P1_lam{lam}"
            ctx = build_ctx(pair, lam, hand_model, link_local)
            for seed in SEEDS:
                if cell_done(pair, method, seed):
                    continue
                for attempt in [1, 2]:
                    try:
                        t0 = time.time()
                        diag = run_cell(model, preprocess, action_tok, pc6, prompt, ctx, pair, method, seed)
                        log_progress(f"{pair}/{method}/seed{seed} ok n_resample={diag['n_resample']} "
                                     f"n_unique_anc={diag['n_unique_ancestors']} ({time.time()-t0:.1f}s)")
                        break
                    except Exception as e:
                        traceback.print_exc()
                        if attempt == 2:
                            fail_md = R35 / f"FAILED_{pair}_{method}_{seed}.md"
                            fail_md.write_text(f"# FAILED {pair}/{method}/{seed}\n\n```\n{traceback.format_exc()}\n```\n")
                            log_progress(f"{pair}/{method}/seed{seed} FAILED after retry: {e}")
                        else:
                            log_progress(f"{pair}/{method}/seed{seed} attempt1 failed, retrying: {e}")
                        torch.cuda.empty_cache()
                torch.cuda.empty_cache()
    log_progress(f"PHASE2 GENERATION COMPLETE ({(time.time()-t_start)/60:.1f} min)")


if __name__ == "__main__":
    main()
