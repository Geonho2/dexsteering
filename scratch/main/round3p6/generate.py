"""Round 3.6 Phase 2/3 -- bidirectional hinge potential generation.

reward_mode="hinge_bi" (added to scratch/smc/smc_engine.py, legacy/hinge
paths byte-unchanged):
  r_j = -lm*max(0, 1 - d(p,F_delta_pred)/eps) + lp*max(0, 1 - d(p,P1_pred)/eps)
  eps=10mm shared, both terms pred-geometry (GT-free). hinge_lm/hinge_lp are
  SEPARATE from the FK-final term's lam_minus/lam_plus (frozen 5.0/2.0, round3).

Grid (Phase 3): passers from Phase 1 replay gate x 5 pairs x smc_pred
(proposal = round3 decompose grip_prompt) x seeds 0-7, k=16.
Cell path: {pair}/smc_pred_hingebi_lm{lm}_lp{lp}/{seed}/.
D6 extends the winner to seeds 8-15 (--seeds-hi).

Everything else frozen: T=4.0, top_k=50, k=16, ESS threshold k/2, selection
R3a+T1, eval GT+tau_obj.

Usage:
  CUDA_VISIBLE_DEVICES=<gpu> python scratch/main/round3p6/generate.py --smoke --lm 2 --lp 2
  CUDA_VISIBLE_DEVICES=<gpu> python scratch/main/round3p6/generate.py --candidates lm2_lp2,lm4_lp2 --seeds 0-7
  CUDA_VISIBLE_DEVICES=<gpu> python scratch/main/round3p6/generate.py --candidates lm2_lp2 --seeds 8-15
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
R36 = REPO / "scratch/main/round3p6"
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
EPS = 0.010
LAM_MINUS_FK, LAM_PLUS_FK, LAM_0 = 5.0, 2.0, 5.0  # frozen FK-final-term constants

THRESH = json.loads((ROUND3 / "pred_masks_and_thresholds.json").read_text())
CATEGORY_VOCAB = json.loads((REPO / "assets/grounding/category_part_vocab.json").read_text())
PROGRESS_MD = R36 / "progress.md"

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
    with open(PROGRESS_MD, "a") as f:
        f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}\n")
    print(msg, flush=True)


def cell_dir(pair, method, seed):
    return R36 / pair / method / str(seed)


def cell_done(pair, method, seed):
    return (cell_dir(pair, method, seed) / "DONE").exists()


def save_samples(pair, method, seed, records, diag):
    out = cell_dir(pair, method, seed)
    out.mkdir(parents=True, exist_ok=True)
    (out / "samples.json").write_text(json.dumps(records))
    (out / "meta.json").write_text(json.dumps(diag, indent=2))
    (out / "DONE").write_text(str(time.time()))


def build_ctx(pair, lm, lp, hand_model, link_local):
    P1_pred = np.asarray(THRESH[pair]["P1_pred_pts"], dtype=np.float64)
    F_pred = np.asarray(THRESH[pair]["F_pred_pts"], dtype=np.float64)
    all_pts = np.concatenate([P1_pred, F_pred], axis=0)
    tau_placeholder = THRESH[pair]["tau_free_T2_pred"]  # unused by hinge_bi r_tok
    return RewardContext(P1_pred, F_pred, all_pts, 0.005, tau_placeholder, hand_model, link_local,
                          LAM_MINUS_FK, LAM_PLUS_FK, LAM_0, reward_mode="hinge_bi", eps=EPS,
                          hinge_lm=float(lm), hinge_lp=float(lp))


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
        final_logw=result["final_logw"], logw_contact=result["logw_contact"], prompt=prompt,
    )
    save_samples(pair, method, seed, records, diag)
    return diag


def parse_seeds(spec):
    if "-" in spec:
        a, b = spec.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(x) for x in spec.split(",")]


def get_grip_prompt(pair):
    info = PAIRS[pair]
    dec = decompose(pair, info["obj_display"], info["prompt_C"], info["target"], info["avoid"],
                     CATEGORY_VOCAB[info["category"]])
    (R36 / pair).mkdir(parents=True, exist_ok=True)
    (R36 / pair / "decompose.json").write_text(json.dumps(dec.__dict__, indent=2))
    return dec.grip_prompt


def get_pc6(pair):
    xyzc = np.load(DATA_ROOT / "data" / PAIRS[pair]["scene"] / "xyzc.npy")
    return np.concatenate([xyzc[:, :3], np.ones_like(xyzc[:, :3]) * 0.5], axis=-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--lm", type=int, default=2)
    ap.add_argument("--lp", type=int, default=2)
    ap.add_argument("--candidates", type=str, default="lm2_lp2,lm4_lp2")
    ap.add_argument("--seeds", type=str, default="0-7")
    args = ap.parse_args()

    R36.mkdir(parents=True, exist_ok=True)
    model, preprocess, action_tok, cfg = load_model()
    hand_model = ShadowHandModel(base_dir=str(REPO / "assets/shadowhand"), device=DEVICE)
    link_local = build_link_local_points(hand_model)

    if args.smoke:
        pair, lm, lp, seed = "wineglass", args.lm, args.lp, 0
        method = f"smc_pred_hingebi_lm{lm}_lp{lp}"
        log_progress(f"SMOKE start {pair}/{method}/seed{seed}")
        ctx = build_ctx(pair, lm, lp, hand_model, link_local)
        diag = run_cell(model, preprocess, action_tok, get_pc6(pair), get_grip_prompt(pair),
                        ctx, pair, method, seed)
        log_progress(f"SMOKE done: n_resample={diag['n_resample']} "
                     f"resample_steps={diag['resample_steps']} "
                     f"ess_steps={len(diag['ess_history'])} n_unique_anc={diag['n_unique_ancestors']}")
        if len(diag["ess_history"]) == 0:
            log_progress("SMOKE FAIL: no ess_history recorded")
            sys.exit(4)
        if diag["n_resample"] < 1:
            log_progress("SMOKE: n_resample=0 (bidirectional reward still did not revive resampling)")
            sys.exit(3)
        log_progress(f"SMOKE PASS: resampling revived (n_resample={diag['n_resample']})")
        return

    candidates = [(int(c.split("_")[0][2:]), int(c.split("_")[1][2:])) for c in args.candidates.split(",")]
    seeds = parse_seeds(args.seeds)
    t0 = time.time()
    for (lm, lp) in candidates:
        method = f"smc_pred_hingebi_lm{lm}_lp{lp}"
        for pair in PAIRS:
            prompt = get_grip_prompt(pair)
            pc6 = get_pc6(pair)
            ctx = build_ctx(pair, lm, lp, hand_model, link_local)
            for seed in seeds:
                if cell_done(pair, method, seed):
                    continue
                for attempt in [1, 2]:
                    try:
                        tc = time.time()
                        diag = run_cell(model, preprocess, action_tok, pc6, prompt, ctx, pair, method, seed)
                        log_progress(f"{pair}/{method}/seed{seed} ok n_resample={diag['n_resample']} "
                                     f"n_unique_anc={diag['n_unique_ancestors']} ({time.time()-tc:.1f}s)")
                        break
                    except Exception as e:
                        traceback.print_exc()
                        if attempt == 2:
                            (R36 / f"FAILED_{pair}_{method}_{seed}.md").write_text(
                                f"# FAILED {pair}/{method}/{seed}\n\n```\n{traceback.format_exc()}\n```\n")
                            log_progress(f"{pair}/{method}/seed{seed} FAILED after retry: {e}")
                        else:
                            log_progress(f"{pair}/{method}/seed{seed} attempt1 failed, retrying: {e}")
                        torch.cuda.empty_cache()
                torch.cuda.empty_cache()
    log_progress(f"GENERATION COMPLETE ({(time.time()-t0)/60:.1f} min) candidates={candidates} seeds={seeds}")


if __name__ == "__main__":
    main()
