"""Inference-time s_phi interface for SMC steering.

s_phi(p, y | PC) = sigmoid(<g_phi(f(p)), e_CLIP(y)> / tau)

Unlike training/eval (which score the fixed 10k xyzc points already present in
the grounding cache), SMC steering needs to score arbitrary decoded contact
positions that are NOT among the object's cached points. PartField's triplane
is exactly built for this: run the frozen encoder once per object to get the
triplane (`part_planes`), keep it resident, then bilinearly sample it at any
number of arbitrary query points via `sample_triplane_feat` — no re-running
the point-cloud encoder per query.

See docs/documents/grounding-scorer-interface.md for the verification that this
live path is numerically consistent with the cached-feature path used during
training/eval.
"""

import json
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from dexter.data.oakbase_grounding import compute_object_affine, load_canonical_table
from dexter.models.dexter.configuration_dexter import EncoderConfig
from dexter.models.encoders.partfield import PartField
from dexter.models.encoders.partfield_modules.PVCNN.encoder_pc import sample_triplane_feat
from dexter.models.probe.clip_text import load_clip_text_encoder
from dexter.models.probe.grounding_mlp import GroundingMLP

CATEGORY_PART_VOCAB_PATH = Path("assets/grounding/category_part_vocab.json")


class GroundingScorer:
    """Stateful, single-object-at-a-time s_phi scorer.

    Usage:
        scorer = GroundingScorer("checkpoints/grounding_probe_v0", device="cuda")
        scorer.prepare(xyzc[:, :3])                      # once per object
        p_blade = scorer.score(contact_points, "knife_blade")   # per SMC step
    """

    def __init__(
        self,
        checkpoint_dir: str | Path,
        device: str = "cuda",
        checkpoint_name: str = "model_best.pt",
        category_part_vocab_path: str | Path = CATEGORY_PART_VOCAB_PATH,
    ):
        checkpoint_dir = Path(checkpoint_dir)
        self.device = device

        cfg = OmegaConf.load(checkpoint_dir / "config.yaml")
        self.cfg = cfg

        self.canonical_table = load_canonical_table(cfg.canonical_table_path)
        self.category_part_vocab: dict[str, list] = json.loads(Path(category_part_vocab_path).read_text())

        # g_phi
        self.model = GroundingMLP(
            in_dim=cfg.model.in_dim,
            hidden_dim=cfg.model.hidden_dim,
            out_dim=cfg.model.out_dim,
            init_tau=cfg.model.init_tau,
            min_tau=cfg.model.min_tau,
            max_tau=cfg.model.max_tau,
        ).to(device)
        state = torch.load(checkpoint_dir / checkpoint_name, map_location=device)
        self.model.load_state_dict(state)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad = False
        # trained tau only — tau_calib exists in calibration.json (if eval was
        # run) but is NOT used here per spec; recorded for reference only.
        self.tau = self.model.tau.detach()
        calib_path = checkpoint_dir / "calibration.json"
        self.tau_calib = json.loads(calib_path.read_text())["tau_calib"] if calib_path.exists() else None

        # frozen PartField (same construction as scripts/build_grounding_cache.py)
        encoder_cfg = EncoderConfig(
            type="partfield",
            variant="base",
            normalize_point_cloud=True,
            downsample_patch_embeddings=True,
            freeze=True,
        )
        self.partfield = PartField.from_pretrained(encoder_cfg).to(device).eval()
        for p in self.partfield.parameters():
            p.requires_grad = False

        # frozen CLIP text encoder -> one embedding per canonical part name,
        # using the canonical "display" string itself (== TEMPLATES[0] rendered).
        clip_model, clip_tok = load_clip_text_encoder(device)
        canon_to_display = {v["canonical"]: v["display"] for v in self.canonical_table.values()}
        names = sorted(canon_to_display)
        with torch.no_grad():
            from dexter.models.probe.clip_text import encode_texts

            embs = encode_texts(clip_model, clip_tok, [canon_to_display[n] for n in names], device)
        self.text_embeddings = {n: embs[i] for i, n in enumerate(names)}
        del clip_model, clip_tok
        torch.cuda.empty_cache()

        # per-object state, set by prepare()
        self._part_planes = None
        self._affine_center = None
        self._affine_scale = None

    def part_vocab(self, category: str) -> list:
        """Canonical part names valid for `category` (closed set for a parser)."""
        if category not in self.category_part_vocab:
            raise ValueError(
                f"Unknown category {category!r}. Known categories: {sorted(self.category_part_vocab)}"
            )
        return list(self.category_part_vocab[category])

    @torch.no_grad()
    def prepare(self, pointcloud: np.ndarray) -> None:
        """pointcloud: (N, 3) raw xyzc/model-frame coordinates (e.g. the
        object's 10000 xyzc points). Computes the per-object affine (same
        definition as dexter.data.oakbase_grounding.compute_object_affine used
        when building the training cache), builds the PartField triplane once,
        and keeps it resident for subsequent score() calls."""
        pointcloud = np.asarray(pointcloud, dtype=np.float64)
        assert pointcloud.ndim == 2 and pointcloud.shape[1] == 3, pointcloud.shape

        center, scale = compute_object_affine(pointcloud)
        self._affine_center = center
        self._affine_scale = scale

        xyz_norm = (pointcloud - center) * scale
        xyz_t = torch.from_numpy(xyz_norm).float().unsqueeze(0).to(self.device)  # [1, N, 3]

        # Replicates PartField.encode_pc's preprocessing exactly (up to, but not
        # including, the final sample_triplane_feat(part_planes, xyz) call —
        # we keep part_planes resident instead of sampling it at these same
        # points, so later score() calls can query arbitrary points).
        if self.partfield.pvcnn.unet_encoder.conv_final.weight.dtype == torch.bfloat16:
            xyz_t = xyz_t.to(dtype=torch.bfloat16)
        pc_feat = self.partfield.pvcnn(xyz_t, xyz_t, normalize_point_cloud=self.partfield.cfg.normalize_point_cloud)
        planes = self.partfield.triplane_transformer(pc_feat, return_tokens=False)
        _, part_planes = torch.split(planes, [64, planes.shape[2] - 64], dim=2)
        self._part_planes = part_planes

    @torch.no_grad()
    def score(self, points, part_name: str) -> torch.Tensor:
        """points: (M, 3) raw model-frame coordinates (same frame as decoded
        contact positions / xyzc — see docs/documents/oakbase-negation-steering.md).
        part_name: a canonical part name (one of the 66 in
        assets/grounding/part_name_canonical.json's `canonical` values).
        Returns (M,) float32 tensor of s_phi probabilities. A single call
        handles arbitrarily large M (e.g. particle x contact-count batches)."""
        if self._part_planes is None:
            raise RuntimeError("prepare() must be called before score()")
        if part_name not in self.text_embeddings:
            raise ValueError(
                f"part_name {part_name!r} is not a canonical part name. "
                f"Known canonical names: {sorted(self.text_embeddings)}"
            )

        if isinstance(points, torch.Tensor):
            points_np = points.detach().cpu().numpy().astype(np.float64)
        else:
            points_np = np.asarray(points, dtype=np.float64)
        assert points_np.ndim == 2 and points_np.shape[1] == 3, points_np.shape

        points_norm = (points_np - self._affine_center) * self._affine_scale
        points_t = torch.from_numpy(points_norm).float().unsqueeze(0).to(self.device)  # [1, M, 3]
        if self._part_planes.dtype == torch.bfloat16:
            points_t = points_t.to(dtype=torch.bfloat16)

        feat = sample_triplane_feat(self._part_planes, points_t)  # [1, M, 448]
        feat = feat.squeeze(0).float()  # [M, 448]

        g = self.model(feat)  # [M, 512], L2-normalized
        text_emb = self.text_embeddings[part_name].to(g.dtype)
        logits = (g * text_emb).sum(-1) / self.tau
        return torch.sigmoid(logits)
