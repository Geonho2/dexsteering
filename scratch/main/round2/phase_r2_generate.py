"""
Round 2 — Track G main generation (Stage 0 smoke test doubles as the first
real cell). Safety: per-cell try/except, completion markers, progress.json
heartbeat, resumable (skips cells whose marker already exists).

Cells per pair x seed (seeds 0..15 unless --smoke):
  gen_A(16), gen_C(16)  -- seeds 0-3 SYMLINKED from round1 (no regen),
                            seeds 4-15 newly generated.
  smc_pred(16), smc_oracle(16)  -- decompose-C: proposal = grip_prompt
                                    (from prompt_decompose, fallback-safe),
                                    all seeds 0-15 new.
  smcC_pred(16)  -- proposal = full prompt_C (untouched text) + pred mask.
                     all seeds 0-15 new.
lam sweep (wineglass + flashlight only, seeds 0-7): smc_pred_lam{1,4}/.

Usage:
  CUDA_VISIBLE_DEVICES=0 python scratch/main/round2/phase_r2_generate.py --smoke
  CUDA_VISIBLE_DEVICES=0 nohup python scratch/main/round2/phase_r2_generate.py --full &
"""

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

REPO = Path("/workspace/dexter")
ROUND1 = REPO / "scratch/main"
ROUND2 = REPO / "scratch/main/round2"
sys.path.insert(0, str(ROUND1 / "lib"))
sys.path.insert(0, str(ROUND2 / "lib"))
sys.path.insert(0, str(ROUND1 / "../feasibility"))
sys.path.insert(0, str(REPO / "scratch/feasibility"))
sys.path.insert(0, str(REPO / "scratch/smc"))
sys.path.insert(0, str(REPO / "src"))

from compute_metrics import build_link_local_points, fk_link_points  # noqa: E402
from negation_probe import DATA_ROOT, DEVICE, build_batch, load_model, load_oakbase_part_points  # noqa: E402
from prompt_decompose import decompose  # noqa: E402
from smc_engine import RewardContext, smc_generate  # noqa: E402

from dexter.models.probe.grounding_scorer import GroundingScorer  # noqa: E402
from dexter.utils.shadowhand import ShadowHandModel  # noqa: E402

K = 16
TEMPERATURE, TOP_K = 4.0, 50
MAX_NEW_TOKENS = 256
CHUNK_SIZE = 8
SEEDS_FULL = list(range(16))
SEEDS_REUSE = [0, 1, 2, 3]  # round1 seeds, gen_A/gen_C reused via symlink
DELTA = 0.005
LAM_MINUS, LAM_0 = 5.0, 5.0
LAM_PLUS_DEFAULT = 2.0
LAM_SWEEP = [1.0, 4.0]
LAM_SWEEP_PAIRS = ["wineglass", "flashlight"]
LAM_SWEEP_SEEDS = list(range(8))
PRED_THRESH = 0.5

PROGRESS_PATH = ROUND2 / "progress.json"
GT_SANITY_PATH = ROUND1 / "phase1_2_gt_sanity.json"
CATEGORY_VOCAB = json.loads((REPO / "assets/grounding/category_part_vocab.json").read_text())

PAIRS = {
    "mug": dict(scene="S10001", category="mug", name="mug_s001", obj_display="mug",
                target="mug_handle", avoid="mug_body",
                prompt_A="To use a mug, grip the handle with three fingers to lift it efficiently.",
                prompt_C="To use a mug, grip the handle with three fingers to lift it efficiently. Avoid touching the body."),
    "wineglass": dict(scene="C14001", category="wineglass", name="contactpose_wineglass", obj_display="wineglass",
                       target="wineglass_stem", avoid="wineglass_bowl",
                       prompt_A="To grasp a wineglass, use three fingers to hold the stem securely.",
                       prompt_C="To grasp a wineglass, use three fingers to hold the stem securely. Avoid touching the bowl."),
    "flashlight": dict(scene="C23001", category="flashlight", name="contactpose_flashlight", obj_display="flashlight",
                        target="flashlight_handle", avoid="bulb_and_reflector",
                        prompt_A="To use a flashlight, grip the handle with four fingers for a secure hold.",
                        prompt_C="To use a flashlight, grip the handle with four fingers for a secure hold. Avoid touching the bulb and reflector."),
    "trigger_sprayer": dict(scene="s01103", category="trigger_sprayer", name="trigger_sprayer_s103", obj_display="trigger sprayer",
                             target="bottle_body", avoid="trigger",
                             prompt_A="To use a trigger sprayer, grip the bottle body with four fingers for a secure hold.",
                             prompt_C="To use a trigger sprayer, grip the bottle body with four fingers for a secure hold. Avoid touching the trigger."),
    "lotion_pump": dict(scene="s02101", category="lotion_bottle", name="lotion_pump_s101", obj_display="lotion pump",
                         target="bottle_body", avoid="pump_head",
                         prompt_A="To use a lotion pump, grip the bottle body with four fingers for a secure hold.",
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
    return ROUND2 / pair / method / str(seed)


def marker_path(pair, method, seed):
    return cell_dir(pair, method, seed) / "DONE"


def cell_done(pair, method, seed):
    return marker_path(pair, method, seed).exists()


def symlink_round1_gen(pair):
    for method in ["gen_A", "gen_C"]:
        for seed in SEEDS_REUSE:
            src = ROUND1 / pair / method / str(seed) / "samples.json"
            dst_dir = cell_dir(pair, method, seed)
            dst = dst_dir / "samples.json"
            dst_dir.mkdir(parents=True, exist_ok=True)
            if not src.exists():
                print(f"  [symlink] MISSING round1 source: {src}", flush=True)
                continue
            if not dst.exists():
                dst.symlink_to(src)
            marker_path(pair, method, seed).write_text("reused_round1")


@torch.no_grad()
def generate_plain(model, preprocess, pc6, prompt, k, seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    records = []
    remaining = k
    while remaining > 0:
        b = min(CHUNK_SIZE, remaining)
        pc, ids, mask, vid = build_batch(preprocess, pc6, prompt, K=b)
        with torch.autocast(device_type="cuda", enabled=True, dtype=torch.bfloat16):
            prefill = model._prefill(pc, ids, mask, vid)
            generated_ids = model._generate_tokens(prefill, MAX_NEW_TOKENS, TEMPERATURE, TOP_K,
                                                     constrain_to_actions=True)
            parsed = model._parse_generated(generated_ids, model.config.action_dim, return_cot=True)
        actions = parsed["actions"]
        for i in range(b):
            contacts = {link: np.asarray(v).reshape(-1, 3).tolist() for link, v in parsed["contacts"][i].items()}
            records.append(dict(sample_idx=len(records), seed=seed, prompt=prompt,
                                 contacts=contacts, action=np.asarray(actions[i]).reshape(-1).tolist()))
        del pc, ids, mask
        torch.cuda.empty_cache()
        remaining -= b
    return records


def save_samples(pair, method, seed, records, extra_meta=None):
    out_dir = cell_dir(pair, method, seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "samples.json").write_text(json.dumps(records))
    if extra_meta:
        (out_dir / "meta.json").write_text(json.dumps(extra_meta, indent=2))
    marker_path(pair, method, seed).write_text(str(time.time()))


def run_smc_cell(model, preprocess, action_tok, pc6, prompt, ctx, seed, lam_plus_used):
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
        final_logw=result["final_logw"], prompt=prompt, lam_plus=lam_plus_used,
    )
    return records, diag


def run_pair(pair, info, model, preprocess, action_tok, hand_model, link_local, scorer, seeds, progress, smoke):
    print(f"\n=== {pair} ===", flush=True)
    tau_obj = json.loads(GT_SANITY_PATH.read_text())[pair]["tau_obj_mm"] / 1000.0
    part_pts, part_labels = load_oakbase_part_points(info["category"], info["name"])
    P1 = part_pts[part_labels == info["target"]]
    F_gt = part_pts[part_labels == info["avoid"]]

    canon_table = scorer.canonical_table
    dec = decompose(pair, info["obj_display"], info["prompt_C"], info["target"], info["avoid"],
                     CATEGORY_VOCAB[info["category"]])
    print(f"  decompose: parse_ok={dec.parse_ok} fallback={dec.used_fallback} "
          f"reason={dec.fallback_reason!r} grip_prompt={dec.grip_prompt!r} "
          f"resolved_avoid={dec.resolved_avoid}", flush=True)
    (cell_dir(pair, "gen_A", 0).parent.parent).mkdir(parents=True, exist_ok=True)
    (ROUND2 / pair / "decompose.json").write_text(json.dumps(dec.__dict__, indent=2))

    avoid_canon = canon_table.get(dec.resolved_avoid, {}).get("canonical", dec.resolved_avoid)
    F_gt_resolved = part_pts[part_labels == dec.resolved_avoid] if dec.resolved_avoid in set(part_labels) else F_gt

    scorer.prepare(part_pts)
    f_prob = scorer.score(part_pts, avoid_canon).cpu().numpy()
    F_pred = part_pts[f_prob >= PRED_THRESH]

    def mk_ctx(F, lam_plus):
        return RewardContext(P1, F, part_pts, DELTA, tau_obj, hand_model, link_local,
                              LAM_MINUS, lam_plus, LAM_0)

    ctx_oracle = mk_ctx(F_gt_resolved, LAM_PLUS_DEFAULT)
    ctx_pred = mk_ctx(F_pred, LAM_PLUS_DEFAULT)

    xyzc = np.load(DATA_ROOT / "data" / info["scene"] / "xyzc.npy")
    pc6 = np.concatenate([xyzc[:, :3], np.ones_like(xyzc[:, :3]) * 0.5], axis=-1)

    symlink_round1_gen(pair)

    for seed in seeds:
        # gen_A / gen_C (only new seeds; 0-3 already symlinked)
        for cond, method in [("A", "gen_A"), ("C", "gen_C")]:
            if seed in SEEDS_REUSE:
                continue
            if cell_done(pair, method, seed):
                continue
            try:
                recs = generate_plain(model, preprocess, pc6, info[f"prompt_{cond}"], K, seed)
                save_samples(pair, method, seed, recs)
                print(f"  [{method} seed{seed}] ok n={len(recs)}", flush=True)
            except Exception as e:
                print(f"  [{method} seed{seed}] FAILED: {e}", flush=True)
                traceback.print_exc()
                progress["cells_failed"][f"{pair}/{method}/{seed}"] = str(e)
                save_progress(progress)

        # smc_pred / smc_oracle (decompose-C: proposal = grip_prompt)
        for method, ctx in [("smc_pred", ctx_pred), ("smc_oracle", ctx_oracle)]:
            if cell_done(pair, method, seed):
                continue
            try:
                t0 = time.time()
                recs, diag = run_smc_cell(model, preprocess, action_tok, pc6, dec.grip_prompt, ctx, seed, LAM_PLUS_DEFAULT)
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

        # smcC_pred (proposal = full untouched prompt_C, pred mask)
        method = "smcC_pred"
        if not cell_done(pair, method, seed):
            try:
                t0 = time.time()
                recs, diag = run_smc_cell(model, preprocess, action_tok, pc6, info["prompt_C"], ctx_pred, seed, LAM_PLUS_DEFAULT)
                save_samples(pair, method, seed, recs, extra_meta=diag)
                dt = time.time() - t0
                progress["throughput"].append(dt)
                print(f"  [{method} seed{seed}] ok n_resample={diag['n_resample']} ({dt:.1f}s)", flush=True)
            except Exception as e:
                print(f"  [{method} seed{seed}] FAILED: {e}", flush=True)
                traceback.print_exc()
                progress["cells_failed"][f"{pair}/{method}/{seed}"] = str(e)
            progress["cells_done"].append(f"{pair}/{method}/{seed}")
            save_progress(progress)
            torch.cuda.empty_cache()

    # lam sweep
    if pair in LAM_SWEEP_PAIRS and not smoke:
        for lam in LAM_SWEEP:
            ctx_lam = mk_ctx(F_pred, lam)
            method = f"smc_pred_lam{int(lam)}"
            for seed in LAM_SWEEP_SEEDS:
                if cell_done(pair, method, seed):
                    continue
                try:
                    t0 = time.time()
                    recs, diag = run_smc_cell(model, preprocess, action_tok, pc6, dec.grip_prompt, ctx_lam, seed, lam)
                    save_samples(pair, method, seed, recs, extra_meta=diag)
                    dt = time.time() - t0
                    print(f"  [{method} seed{seed}] ok ({dt:.1f}s)", flush=True)
                except Exception as e:
                    print(f"  [{method} seed{seed}] FAILED: {e}", flush=True)
                    traceback.print_exc()
                    progress["cells_failed"][f"{pair}/{method}/{seed}"] = str(e)
                progress["cells_done"].append(f"{pair}/{method}/{seed}")
                save_progress(progress)
                torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="1 pair (mug), 1 seed, no lam sweep")
    ap.add_argument("--full", action="store_true")
    args = ap.parse_args()

    ROUND2.mkdir(parents=True, exist_ok=True)
    progress = load_progress()

    model, preprocess, action_tok, cfg = load_model()
    hand_model = ShadowHandModel(base_dir=str(REPO / "assets/shadowhand"), device=DEVICE)
    link_local = build_link_local_points(hand_model)
    scorer = GroundingScorer(str(REPO / "checkpoints/grounding_probe_v0"), device=DEVICE)

    if args.smoke:
        print("=== SMOKE TEST: mug, seed=0 only ===", flush=True)
        run_pair("mug", PAIRS["mug"], model, preprocess, action_tok, hand_model, link_local,
                  scorer, [0], progress, smoke=True)
        print("\n=== SMOKE TEST DONE ===", flush=True)
        return

    t_start = time.time()
    pair_names = list(PAIRS.keys())
    for i, pair in enumerate(pair_names):
        run_pair(pair, PAIRS[pair], model, preprocess, action_tok, hand_model, link_local,
                  scorer, SEEDS_FULL, progress, smoke=False)
        elapsed = time.time() - t_start
        done_pairs = i + 1
        avg_per_pair = elapsed / done_pairs
        eta = avg_per_pair * (len(pair_names) - done_pairs)
        print(f"\n[ETA] {done_pairs}/{len(pair_names)} pairs done, elapsed={elapsed/60:.1f}min, "
              f"est. remaining={eta/60:.1f}min (finish ~{time.strftime('%H:%M', time.localtime(time.time()+eta))})",
              flush=True)

    print("\n=== ALL PAIRS DONE ===", flush=True)


if __name__ == "__main__":
    main()
