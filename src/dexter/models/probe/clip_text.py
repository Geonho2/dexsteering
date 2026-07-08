"""Frozen CLIP text encoder + template augmentation for the s_phi grounding
probe's text side e_CLIP(y).

Per docs/documents/partfield-probe-recon.md Task C4: transformers.CLIPModel is
already usable with no new dependency (transformers is a core project
dependency; CLIPModel/CLIPTokenizer work out of the box).
"""

import re
from pathlib import Path

import torch
import torch.nn.functional as F

CLIP_MODEL_ID = "openai/clip-vit-base-patch32"

# 4 training-time paraphrase templates (part/category slots), per training spec.
TEMPLATES = [
    "the {part} of a {category}",
    "{part}",
    "{category} {part}",
    "grasp near the {part}",
]

_DISPLAY_RE = re.compile(r"^the (.+) of a (.+)$")


def parse_display(display: str) -> tuple[str, str]:
    """canonical table's display string ("the blade of a knife") -> (part_phrase,
    category_phrase) = ("blade", "knife"), for templating. Every entry in
    assets/grounding/part_name_canonical.json was authored in this exact
    pattern (verified at import time by precompute_text_embeddings)."""
    m = _DISPLAY_RE.match(display)
    if not m:
        raise ValueError(f"display string does not match 'the X of a Y' pattern: {display!r}")
    return m.group(1), m.group(2)


def render_templates(display: str) -> list[str]:
    part, category = parse_display(display)
    return [t.format(part=part, category=category) for t in TEMPLATES]


def load_clip_text_encoder(device: str = "cuda"):
    from transformers import CLIPModel, CLIPTokenizer

    model = CLIPModel.from_pretrained(CLIP_MODEL_ID).to(device).eval()
    tokenizer = CLIPTokenizer.from_pretrained(CLIP_MODEL_ID)
    for p in model.parameters():
        p.requires_grad = False
    return model, tokenizer


@torch.no_grad()
def encode_texts(model, tokenizer, texts: list[str], device: str) -> torch.Tensor:
    """Arbitrary text strings -> L2-normalized [len(texts), 512] CLIP text embeddings.
    Public (unlike the template-restricted precompute_text_embeddings) for
    ad hoc queries: paraphrase-robustness eval, a future instruction parser, etc.
    """
    inputs = tokenizer(texts, padding=True, truncation=True, return_tensors="pt").to(device)
    text_features = model.get_text_features(**inputs)
    return F.normalize(text_features, dim=-1)


def precompute_text_embeddings(
    canonical_table_path: str | Path, model, tokenizer, device: str = "cuda"
) -> dict[tuple[str, int], torch.Tensor]:
    """{(canonical_part_name, template_idx): L2-normalized [512] embedding} for
    every unique canonical name (66, after typo-merge dedup) x len(TEMPLATES)
    templates. Cheap (~264 short strings through CLIP) — recomputed at the
    start of every train/eval run rather than persisted to disk."""
    import json

    table = json.loads(Path(canonical_table_path).read_text())
    canon_to_display = {v["canonical"]: v["display"] for v in table.values()}

    flat_texts, flat_keys = [], []
    for canon, display in canon_to_display.items():
        texts = render_templates(display)
        for t_idx, text in enumerate(texts):
            flat_texts.append(text)
            flat_keys.append((canon, t_idx))

    embs = encode_texts(model, tokenizer, flat_texts, device)
    return {key: embs[i] for i, key in enumerate(flat_keys)}


def mean_embedding_per_name(text_emb_cache: dict[tuple[str, int], torch.Tensor]) -> dict[str, torch.Tensor]:
    """Average the per-template embeddings into one canonical-name -> embedding
    map (renormalized), for eval-time queries that don't need template
    augmentation (e.g. the primary/default embedding of a part name)."""
    by_name: dict[str, list[torch.Tensor]] = {}
    for (name, _t_idx), emb in text_emb_cache.items():
        by_name.setdefault(name, []).append(emb)
    return {name: F.normalize(torch.stack(embs).mean(dim=0), dim=0) for name, embs in by_name.items()}
