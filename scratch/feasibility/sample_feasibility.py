"""
Phase B — feasibility resampling for SMC go/no-go.

(3 objects: knife/mug/wineglass) x (prompt A positive-only / C +negation) x K=32
stochastic samples with the validated settings (T=4.0, top_k=50, ECoT dummy
contact trick, chunk_size=8). Unlike the prior smoke runs, this saves EVERYTHING
per sample (raw token ids, decoded contacts, 28-dim action vector, seed,
prompt) so the samples double as the BoN baseline for the later SMC experiments.

Raw token access: sample_actions() consumes generated_ids internally, so we call
the same internals directly (_prefill -> _generate_tokens -> _parse_generated).

Usage (run from repo root, project venv):
    CUDA_VISIBLE_DEVICES=2 python scratch/feasibility/sample_feasibility.py --objects knife mug
    CUDA_VISIBLE_DEVICES=3 python scratch/feasibility/sample_feasibility.py --objects wineglass
"""

import argparse
import json
import sys
import zlib
from pathlib import Path

import numpy as np
import torch

PRIOR_SCRATCHPAD = "/workspace/dexter/scratch/main/lib"
sys.path.insert(0, PRIOR_SCRATCHPAD)
from negation_probe import DATA_ROOT, DEVICE, build_batch, load_model  # noqa: E402

sys.path.insert(0, "/workspace/dexter/scratch/screening/smoke_abc")
sys.path.insert(0, "/workspace/dexter/scratch/screening/phase1_2_ab_screen")
from smoke_abc import OBJECTS  # noqa: E402

OUT_DIR = Path("/workspace/dexter/scratch/feasibility/samples")
OUT_DIR.mkdir(parents=True, exist_ok=True)

K = 32
TEMPERATURE, TOP_K = 4.0, 50
MAX_NEW_TOKENS = 256
CHUNK_SIZE = 8
SEED_BASE = 20260702


@torch.no_grad()
def generate_with_tokens(model, pc, ids, mask, vision_token_id):
    """sample_actions() equivalent that also returns the raw generated ids."""
    with torch.autocast(device_type="cuda", enabled=(DEVICE == "cuda"), dtype=torch.bfloat16):
        prefill = model._prefill(pc, ids, mask, vision_token_id)
        generated_ids = model._generate_tokens(
            prefill, MAX_NEW_TOKENS, TEMPERATURE, TOP_K, constrain_to_actions=True
        )
        parsed = model._parse_generated(
            generated_ids, model.config.action_dim, return_cot=True
        )
    return generated_ids.cpu().numpy(), parsed


def run_object(model, preprocess, obj_name, info):
    xyzc = np.load(DATA_ROOT / "data" / info["scene"] / "xyzc.npy")
    pc6 = np.concatenate([xyzc[:, :3], np.ones_like(xyzc[:, :3]) * 0.5], axis=-1)

    for cond in ["A", "C"]:
        prompt = info[f"prompt_{cond}"]
        records = []
        remaining, chunk_idx = K, 0
        while remaining > 0:
            b = min(CHUNK_SIZE, remaining)
            # deterministic across processes (python str hash() is salted)
            seed = SEED_BASE + zlib.crc32(f"{obj_name}/{cond}/{chunk_idx}".encode()) % 100000
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            pc, ids, mask, vid = build_batch(preprocess, pc6, prompt, K=b)
            token_ids, parsed = generate_with_tokens(model, pc, ids, mask, vid)
            actions = parsed["actions"]  # [b, action_dim]
            for i in range(b):
                contacts = {
                    link: np.asarray(v).reshape(-1, 3).tolist()
                    for link, v in parsed["contacts"][i].items()
                }
                records.append(
                    dict(
                        obj=obj_name,
                        scene=info["scene"],
                        condition=cond,
                        prompt=prompt,
                        sample_idx=len(records),
                        seed_chunk=seed,
                        idx_in_chunk=i,
                        temperature=TEMPERATURE,
                        top_k=TOP_K,
                        max_new_tokens=MAX_NEW_TOKENS,
                        raw_token_ids=token_ids[i].tolist(),
                        contacts=contacts,
                        action=np.asarray(actions[i]).reshape(-1).tolist(),
                    )
                )
            del pc, ids, mask
            torch.cuda.empty_cache()
            remaining -= b
            chunk_idx += 1

        out_path = OUT_DIR / f"{obj_name}_{cond}.json"
        out_path.write_text(json.dumps(records))
        n_zero = sum(1 for r in records if not r["contacts"])
        acts = np.array([r["action"] for r in records])
        uniq = len(set(tuple(np.round(a, 3)) for a in acts))
        print(
            f"[{obj_name} {cond}] saved {len(records)} samples -> {out_path} "
            f"(zero-contact {n_zero}/{K}, unique action rows {uniq}/{K}, "
            f"action_dim={acts.shape[1]})",
            flush=True,
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--objects", nargs="+", required=True, choices=list(OBJECTS.keys()))
    args = ap.parse_args()

    print(f"device={DEVICE}, objects={args.objects}", flush=True)
    model, preprocess, action_tok, cfg = load_model()
    print("model loaded", flush=True)

    for obj_name in args.objects:
        run_object(model, preprocess, obj_name, OBJECTS[obj_name])
    print("done", flush=True)
