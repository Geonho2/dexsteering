"""OakBase part-segmentation join, k-NN labeling, and PartField feature caching
for the s_phi grounding probe.

Background / prior art:
  - docs/documents/oakbase-negation-steering.md — join path (obj_id ->
    object_id.json/virtual_object_id.json -> name -> OakBase/{category}/{name})
    and the identity coordinate-frame result (OakBase part_*.ply === xyzc.npy
    === decode_token_ids_to_position()).
  - docs/documents/dataset analysis.md §4 — cate_id -> OakBase category name
    mapping and the ~98.2% join coverage measurement.
  - docs/documents/partfield-probe-recon.md — PartField integration recon that
    motivates this module.
  - scratch/screening/phase1_2_ab_screen/ab_screen.py — the k-NN majority-vote
    labeling logic this module ports into src/ (that scratch version discarded
    the agreement ratio; this version keeps it for the go/no-go boundary
    analysis).

This module only builds the label/feature *cache*; it does not train anything.
"""

import json
from collections import Counter
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import trimesh
from scipy.spatial import cKDTree
from torch.utils.data import Dataset

from dexter.utils.logger import RankedLogger

log = RankedLogger(__name__, rank_zero_only=False)

# DexGYSNet cate_id -> OakBase category name, where they differ (spelling/
# singular-plural/synonym). Everything not listed here is assumed identical.
# Source: docs/documents/dataset analysis.md §3.
CATE_ID_TO_OAKBASE_CATEGORY = {
    "cameras": "camera",
    "fryingpan": "frying_pan",
    "gamecontroller": "game_controller",
    "lotion_pump": "lotion_bottle",
    "squeezable": "squeeze_tube",
    "scissors": "scissor",
    "pen": "marker",
}

# OakBase's 29 categories (docs/documents/oakbase-negation-steering.md).
OAKBASE_CATEGORIES = frozenset(
    {
        "binoculars", "bottle", "bowl", "camera", "can", "cup", "cylinder_bottle",
        "eyeglasses", "flashlight", "frying_pan", "game_controller", "hammer",
        "headphones", "knife", "lightbulb", "lotion_bottle", "marker", "mouse",
        "mug", "pincer", "power_drill", "scissor", "screwdriver", "squeeze_tube",
        "teapot", "toothbrush", "trigger_sprayer", "wineglass", "wrench",
    }
)

KNN_VOTE_K = 5
NORM_MARGIN = 0.9  # scale so the object bbox fills [-0.9, 0.9], per design decision


# ---------------------------------------------------------------------------
# (a) join logic
# ---------------------------------------------------------------------------


def oakbase_category_for(cate_id: str) -> Optional[str]:
    """Map a DexGYSNet cate_id to its OakBase category name, or None if OakBase
    has no matching category at all (e.g. apple/banana/donut/phone/stapler)."""
    candidate = CATE_ID_TO_OAKBASE_CATEGORY.get(cate_id, cate_id)
    return candidate if candidate in OAKBASE_CATEGORIES else None


def load_object_id_maps(data_root: str | Path) -> tuple[dict, dict]:
    """Load metaV2/object_id.json (real, 101 entries) and virtual_object_id.json
    (ShapeNet-derived virtual, 1700 entries)."""
    meta_dir = Path(data_root) / "meshes" / "metaV2"
    real = json.loads((meta_dir / "object_id.json").read_text())
    virtual = json.loads((meta_dir / "virtual_object_id.json").read_text())
    return real, virtual


def resolve_oakbase_instance(
    obj_id: str,
    cate_id: str,
    oakbase_root: str | Path,
    object_id_maps: tuple[dict, dict],
) -> Optional[tuple[str, str]]:
    """obj_id, cate_id -> (oakbase_category, oakbase_instance_name), or None if
    the join fails: category not in OakBase's 29, obj_id missing from both
    metaV2 maps, or the instance folder has no part_*.ply files.

    See docs/documents/oakbase-negation-steering.md ("join 경로") and
    docs/documents/dataset analysis.md §4 (coverage ~98.2%, failure breakdown).
    """
    category = oakbase_category_for(cate_id)
    if category is None:
        return None

    real, virtual = object_id_maps
    entry = real.get(obj_id) or virtual.get(obj_id)
    if entry is None:
        return None
    name = entry.get("name")
    if not name:
        return None

    inst_dir = Path(oakbase_root) / category / name
    if not inst_dir.exists() or not any(inst_dir.glob("part_*.ply")):
        return None
    return category, name


# ---------------------------------------------------------------------------
# (b) per-point labeler (k-NN majority vote + agreement)
# ---------------------------------------------------------------------------


def load_oakbase_part_points(
    category: str, name: str, oakbase_root: str | Path
) -> tuple[np.ndarray, np.ndarray]:
    """Return (points [P,3] float64, labels [P] str) across all part_*.ply of one
    OakBase instance. Ported from
    scratch/screening/phase1_2_ab_screen/ab_screen.py:load_oakbase_part_points.
    """
    obj_dir = Path(oakbase_root) / category / name
    part_files = sorted(obj_dir.glob("part_*.ply"))
    all_pts, all_labels = [], []
    for pf in part_files:
        meta = json.loads(pf.with_suffix(".json").read_text())
        pts = np.asarray(trimesh.load(str(pf), process=False).vertices, dtype=np.float64)
        all_pts.append(pts)
        all_labels.extend([meta["name"]] * len(pts))
    return np.concatenate(all_pts, axis=0), np.array(all_labels, dtype=object)


def label_points_knn_with_agreement(
    query_points: np.ndarray,
    part_points: np.ndarray,
    part_labels: np.ndarray,
    k: int = KNN_VOTE_K,
) -> tuple[np.ndarray, np.ndarray]:
    """k-NN majority-vote label + agreement fraction (winning votes / k) per
    query point. Same voting logic as
    ab_screen.build_xyzc_label_index_knn/label_points_knn, generalized to
    return the agreement ratio that scratch version discarded (needed for the
    go/no-go boundary analysis: agreement < 1.0 marks near-boundary points).
    """
    if len(query_points) == 0:
        return np.array([], dtype=object), np.array([], dtype=np.float32)
    tree = cKDTree(part_points)
    _, idx = tree.query(query_points, k=k)
    idx = np.asarray(idx).reshape(len(query_points), k)
    neighbor_labels = part_labels[idx]  # [N, k]
    labels = np.empty(len(query_points), dtype=object)
    agreement = np.empty(len(query_points), dtype=np.float32)
    for i in range(len(query_points)):
        winner, n_votes = Counter(neighbor_labels[i].tolist()).most_common(1)[0]
        labels[i] = winner
        agreement[i] = n_votes / k
    return labels, agreement


# ---------------------------------------------------------------------------
# per-object coordinate normalization (design decision, see task doc)
# ---------------------------------------------------------------------------


def compute_object_affine(xyz: np.ndarray, margin: float = NORM_MARGIN) -> tuple[np.ndarray, float]:
    """center = bbox center, scale = margin / max_abs_extent, so that
    xyz_norm = (xyz - center) * scale approximately fills [-margin, margin] —
    PartField's internal fixed affine assumes inputs already fill [-1, 1]
    (docs/documents/partfield-probe-recon.md, Task A2/A5), so this maximizes
    triplane grid utilization relative to the raw (unnormalized) frame.
    """
    bbox_min = xyz.min(axis=0)
    bbox_max = xyz.max(axis=0)
    center = (bbox_min + bbox_max) / 2.0
    max_abs_extent = np.max(np.abs(xyz - center))
    scale = margin / max_abs_extent
    return center.astype(np.float64), float(scale)


# ---------------------------------------------------------------------------
# (c) GroundingFeatureCacheBuilder
# ---------------------------------------------------------------------------


class GroundingFeatureCacheBuilder:
    """Builds one .npz cache file per join-able (obj_id) scene:
    {features_norm, features_raw, labels, agreement, part_vocab, affine,
    category, name, cate_id}. Requires a loaded (frozen) PartField model.
    """

    def __init__(
        self,
        partfield_model: torch.nn.Module,
        data_root: str | Path,
        oakbase_root: str | Path,
        device: str = "cuda",
    ):
        self.model = partfield_model.eval()
        self.data_root = Path(data_root)
        self.oakbase_root = Path(oakbase_root)
        self.device = device

    @torch.no_grad()
    def _partfield_point_features(self, xyz: np.ndarray) -> np.ndarray:
        """xyz [N,3] -> per-point PartField features [N,448] (fp16 numpy).
        See docs/documents/partfield-probe-recon.md Task A1/A4:
        PartField.forward(pc, return_point_features=True) queries the triplane
        at the same points used to build it, so no separate
        sample_triplane_feat call is needed.
        """
        pc = torch.from_numpy(xyz).float().unsqueeze(0).to(self.device)  # [1, N, 3]
        _, point_feat = self.model(pc, return_point_features=True)
        return point_feat[0].to(torch.float16).cpu().numpy()

    def build_for_object(
        self, obj_id: str, cate_id: str, object_id_maps: tuple[dict, dict]
    ) -> Optional[dict]:
        """Returns a dict ready for np.savez, or None (+ log) if the join or
        data loading fails. Raises nothing on ordinary join-miss cases."""
        scene_dir = self.data_root / "data" / obj_id
        xyzc_path = scene_dir / "xyzc.npy"
        if not xyzc_path.exists():
            log.warning(f"[{obj_id}] skip: no xyzc.npy at {xyzc_path}")
            return None

        resolved = resolve_oakbase_instance(obj_id, cate_id, self.oakbase_root, object_id_maps)
        if resolved is None:
            return None
        category, name = resolved

        xyz = np.load(xyzc_path)[:, :3].astype(np.float64)

        part_points, part_labels = load_oakbase_part_points(category, name, self.oakbase_root)
        labels, agreement = label_points_knn_with_agreement(xyz, part_points, part_labels)
        part_vocab = sorted(set(part_labels.tolist()))

        center, scale = compute_object_affine(xyz)
        xyz_norm = (xyz - center) * scale

        features_raw = self._partfield_point_features(xyz.astype(np.float32))
        features_norm = self._partfield_point_features(xyz_norm.astype(np.float32))

        return {
            "features_norm": features_norm,
            "features_raw": features_raw,
            "labels": labels.astype(object),
            "agreement": agreement,
            "part_vocab": np.array(part_vocab, dtype=object),
            "affine_center": center,
            "affine_scale": np.float64(scale),
            "category": category,
            "name": name,
            "cate_id": cate_id,
            "obj_id": obj_id,
        }

    def save(self, cache_dir: str | Path, obj_id: str, record: dict) -> Path:
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        out_path = cache_dir / f"{obj_id}.npz"
        np.savez_compressed(out_path, **record)
        return out_path


# ---------------------------------------------------------------------------
# split assignment
# ---------------------------------------------------------------------------


def assign_splits(train_json_path: str | Path, test_json_path: str | Path) -> tuple[dict, list]:
    """Return ({obj_id: split, ...}, overlap_obj_ids). obj_ids appearing in both
    train.json and test.json are assigned to "test" (per task instructions) and
    also returned in overlap_obj_ids for logging."""
    train_entries = json.loads(Path(train_json_path).read_text())
    test_entries = json.loads(Path(test_json_path).read_text())

    train_id_to_cate = {e["obj_id"]: e["cate_id"] for e in train_entries}
    test_id_to_cate = {e["obj_id"]: e["cate_id"] for e in test_entries}

    train_ids = set(train_id_to_cate)
    test_ids = set(test_id_to_cate)
    overlap = sorted(train_ids & test_ids)

    split_of = {obj_id: "train" for obj_id in train_ids}
    split_of.update({obj_id: "test" for obj_id in test_ids})  # test wins on overlap

    cate_of = dict(train_id_to_cate)
    cate_of.update(test_id_to_cate)

    return {obj_id: (split_of[obj_id], cate_of[obj_id]) for obj_id in split_of}, overlap


# ---------------------------------------------------------------------------
# (d) GroundingDataset — reads the cache
# ---------------------------------------------------------------------------


class GroundingDataset(Dataset):
    """One item per cached object. Reads {cache_dir}/manifest.json (written by
    scripts/build_grounding_cache.py) to select obj_ids for `split`, then loads
    each object's .npz lazily in __getitem__.

    Item: {obj_id, category, name, cate_id, part_vocab (list[str]),
    features_norm [N,448] float32, features_raw [N,448] float32,
    labels [N] str, agreement [N] float32}.
    """

    def __init__(self, cache_dir: str | Path, split: str = "train"):
        self.cache_dir = Path(cache_dir)
        manifest = json.loads((self.cache_dir / "manifest.json").read_text())
        self.obj_ids = [
            obj_id
            for obj_id, info in manifest["objects"].items()
            if info["status"] == "ok" and info["split"] == split
        ]
        self.manifest = manifest["objects"]

    def __len__(self):
        return len(self.obj_ids)

    def __getitem__(self, index: int) -> dict:
        obj_id = self.obj_ids[index]
        npz = np.load(self.cache_dir / f"{obj_id}.npz", allow_pickle=True)
        info = self.manifest[obj_id]
        return {
            "obj_id": obj_id,
            "category": info["category"],
            "name": info["name"],
            "cate_id": info["cate_id"],
            "part_vocab": list(npz["part_vocab"]),
            "features_norm": npz["features_norm"].astype(np.float32),
            "features_raw": npz["features_raw"].astype(np.float32),
            "labels": np.asarray(npz["labels"], dtype=object),
            "agreement": npz["agreement"].astype(np.float32),
        }
