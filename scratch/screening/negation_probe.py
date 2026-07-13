"""
Reconstructed model-loading / generation helpers for the OakBase negation-probe
experiments (docs/documents/oakbase-negation-steering.md,
docs/documents/base-negation-probe.md).

The original version of this module lived only in a prior session's scratchpad
(never committed) and was lost when that session ended. scratch/screening/*.py
scripts hardcode this exact path via `sys.path.insert(0, PRIOR_SCRATCHPAD)` +
`from negation_probe import ...`, so this file is placed back at that same path
rather than editing every dependent script.

CHECKPOINT_DIR now defaults to checkpoints/dexter_repo_fixed (retrained with the
corrected contact-token <-> grasp pairing), replacing the original
checkpoints/dexter_repo/final.
"""

import sys
from pathlib import Path

import numpy as np
import safetensors.torch
import torch
from omegaconf import OmegaConf

REPO = Path("/workspace/dexter")
DATA_ROOT = Path("/root/data/dexgys_final")
OAKBASE_ROOT = Path("/root/data/OakInk/OakBase")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

import os

CHECKPOINT_DIR = Path(
    os.environ.get("DEXTER_CHECKPOINT", str(REPO / "checkpoints" / "dexter_repo_fixed"))
)

sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from dexter.data.transforms import build_preprocess_and_postprocess_transforms  # noqa: E402
from dexter.data.oakbase_grounding import (  # noqa: E402
    load_oakbase_part_points as _load_oakbase_part_points_src,
)
from train import get_model_cls, get_model_config  # noqa: E402


# Compatibility wrapper for scripts written before oakbase_root became a
# required arg of the src/ version (scratch/smc/*, scratch/feasibility/*) —
# defaults to this module's OAKBASE_ROOT.
def load_oakbase_part_points(category, name, oakbase_root=OAKBASE_ROOT):
    return _load_oakbase_part_points_src(category, name, oakbase_root)


def load_model(checkpoint_dir: str | Path = CHECKPOINT_DIR):
    """Load a Dexter checkpoint + eval preprocess/postprocess transforms.

    Mirrors scripts/test.py's loading path (model_cls/model_config from
    checkpoint's own config.yaml -> instantiate -> build eval transforms ->
    load safetensors weights -> tie weights -> eval().to(device)).

    Returns: (model, preprocess_transforms, action_tokenizer, training_cfg)
    """
    checkpoint_dir = Path(checkpoint_dir)

    config_path = checkpoint_dir / "config.yaml"
    if not config_path.exists():
        config_path = checkpoint_dir.parent / "config.yaml"
    assert config_path.exists(), f"No config.yaml found near {checkpoint_dir}"
    training_cfg = OmegaConf.load(config_path)

    data_config = training_cfg.data
    data_config.split = "test"
    data_config.eval_transforms.tokenize.contact_position_dropout = 0.0

    model_cls = get_model_cls(training_cfg)
    model_config = get_model_config(training_cfg)
    model = model_cls(model_config)

    preprocess_transforms, postprocess_transforms, base_tokenizer, action_tokenizer = (
        build_preprocess_and_postprocess_transforms(
            training_cfg.model, data_config, split="test", model=model
        )
    )

    checkpoint_file = checkpoint_dir / "model.safetensors"
    assert checkpoint_file.exists(), f"Checkpoint file not found at {checkpoint_file}"
    safetensors.torch.load_model(model, checkpoint_file, strict=False)

    if hasattr(model, "vlm") and hasattr(model.vlm, "tie_weights"):
        model.vlm.tie_weights()

    model.postprocess_transforms = postprocess_transforms
    model.base_tokenizer = base_tokenizer
    model.action_tokenizer = action_tokenizer
    model.eval()
    model.to(DEVICE)

    return model, preprocess_transforms, action_tokenizer, training_cfg


def _build_raw_item(pc6: np.ndarray, prompt: str):
    """Raw (pre-transform) sample matching DexGYSDataset.__getitem__'s dict shape.

    `contact` must be a non-empty dict to trigger the ECoT meta-prompt template
    (TokenizePromptQwen3 checks presence, not content) — see "방법론적 발견 #1"
    in docs/documents/base-negation-probe.md. steer_link_num is not set anywhere
    in this pipeline, so this dummy contact is never injected into the prompt
    text itself, only used as the template-selection switch.
    """
    return {
        "pointcloud": pc6.astype(np.float32),
        "actions": np.zeros((1, 28), dtype=np.float32),
        "prompt": prompt,
        "mask": np.zeros((pc6.shape[0],), dtype=np.float32),
        "scene_name": "probe",
        "class_name": "probe",
        "contact": {"rh_palm": [[0.0, 0.0, 0.0]]},
    }


def _collate_repeated(preprocess, pc6: np.ndarray, prompt: str, b: int):
    items = [preprocess(dict(_build_raw_item(pc6, prompt))) for _ in range(b)]
    pointcloud = torch.stack([it["pointcloud"] for it in items]).float().to(DEVICE)
    tokenized_prompt = torch.stack([it["tokenized_prompt"] for it in items]).long().to(DEVICE)
    tokenized_prompt_mask = (
        torch.stack([it["tokenized_prompt_mask"] for it in items]).long().to(DEVICE)
    )
    vision_token_id = items[0]["vision_token_id"]
    return pointcloud, tokenized_prompt, tokenized_prompt_mask, vision_token_id


# Alias kept for scripts written against an earlier name of this helper
# (scratch/smc/*, scratch/feasibility/sample_feasibility.py) — same behavior
# and return order (pc, ids, mask, vid), just called with K= as a keyword.
def build_batch(preprocess, pc6, prompt, K):
    return _collate_repeated(preprocess, pc6, prompt, K)


@torch.no_grad()
def generate_chunked(
    model,
    preprocess,
    pc6: np.ndarray,
    prompt: str,
    K: int,
    temperature: float,
    top_k: int | None,
    max_new_tokens: int = 256,
    chunk_size: int = 8,
):
    """Sample K grasps for (pc6, prompt), chunked to bound peak memory.

    Returns {"actions": [K, action_dim] float array, "contacts": [K dicts]}
    where each contacts[i] maps joint_name -> [n_i, 3] decoded contact
    positions (already in model_frame / xyzc.npy coordinates, per
    docs/documents/oakbase-negation-steering.md).
    """
    all_actions, all_contacts = [], []
    remaining = K
    while remaining > 0:
        b = min(chunk_size, remaining)
        pointcloud, input_ids, attention_mask, vision_token_id = _collate_repeated(
            preprocess, pc6, prompt, b
        )
        with torch.autocast(device_type="cuda" if DEVICE == "cuda" else "cpu", dtype=torch.bfloat16):
            out = model.sample_actions(
                pointclouds=pointcloud,
                input_ids=input_ids,
                attention_mask=attention_mask,
                vision_token_id=vision_token_id,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                constrain_to_actions=True,
                return_cot=True,
            )
        all_actions.append(out["actions"])
        all_contacts.extend(out["contacts"])
        remaining -= b

    return {"actions": np.concatenate(all_actions, axis=0), "contacts": all_contacts}
