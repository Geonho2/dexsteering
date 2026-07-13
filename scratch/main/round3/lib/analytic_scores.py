"""Round 3 Stage A — analytic stability scores computed post-hoc over already
stored particles (round1+round2 pools). No regeneration.

Q1 (force-closure) and max penetration depth both reuse existing, already
validated machinery instead of reimplementing SDF/contact logic:
  - Q1: same construction as benchmark/dexgys/q1.py::cal_q1 (ported from
    Grasp-as-You-Say), but batched over particles and using
    dexter.utils.object_model.ObjectModel (DexGYS decomposed.obj mesh, same
    object files/scale already used by the Isaac Gym eval pipeline) in place
    of q1.py's OakInk-specific KaolinModel. Q1 config (lambda_torque/m/mu/
    thres_contact) is DEFAULT_Q1_CFG, unchanged (frozen per instructions).
  - Penetration depth: dexter.utils.shadowhand.ShadowHandModel.__call__(
    hand_pose, object_pc=...)["distances"] -- the exact call
    benchmark/dexgys/success_rate.py::compute_penetration_energy() already
    uses for the Isaac batch eval's E_pen (there summed; here maxed instead,
    since the task asks for max penetration depth not an aggregate energy).
"""

import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path("/workspace/dexter")
sys.path.insert(0, str(REPO / "src"))

from dexter.utils.object_model import ObjectModel  # noqa: E402
from dexter.utils.shadowhand import ShadowHandModel, axis_angle_to_matrix  # noqa: E402

DATA_ROOT = "/root/data/dexgys_final"
OBJECT_CODES = {
    "mug": "S10001",
    "wineglass": "C14001",
    "flashlight": "C23001",
    "trigger_sprayer": "s01103",
    "lotion_pump": "s02101",
}

# DEFAULT_Q1_CFG from benchmark/dexgys/q1.py -- unchanged, frozen.
Q1_CFG = dict(lambda_torque=10, m=8, mu=1, thres_contact=0.01, thres_pen=0.005)
PEN_NUM_SAMPLES = 2000
CHUNK = 64

_hand_model = None
_object_models = {}  # object_code -> ObjectModel(num_samples=0), for Q1 contact SDF
_pen_surface_pts = {}  # object_code -> (1, PEN_NUM_SAMPLES, 3) tensor, for pen depth


def get_hand_model(device="cuda:0"):
    global _hand_model
    if _hand_model is None:
        _hand_model = ShadowHandModel(base_dir=str(REPO / "assets/shadowhand"), device=device)
    return _hand_model


def get_object_model(pair, device="cuda:0"):
    code = OBJECT_CODES[pair]
    if code not in _object_models:
        om = ObjectModel(data_root_path=DATA_ROOT, num_samples=0, device=device)
        om.batch_size_each = 1
        om.initialize(code)
        _object_models[code] = om
    return _object_models[code]


def get_pen_surface_points(pair, device="cuda:0"):
    code = OBJECT_CODES[pair]
    if code not in _pen_surface_pts:
        om = ObjectModel(data_root_path=DATA_ROOT, num_samples=PEN_NUM_SAMPLES, device=device)
        om.batch_size_each = 1
        om.initialize(code)
        _pen_surface_pts[code] = om.surface_points_tensor  # (1, PEN_NUM_SAMPLES, 3)
    return _pen_surface_pts[code]


@torch.no_grad()
def compute_pen_batch(actions, pair, device="cuda:0", chunk=CHUNK):
    """actions: [N,28] np.float32 -> max penetration depth [N] (meters, >=0)."""
    hand_model = get_hand_model(device)
    surf = get_pen_surface_points(pair, device)
    out = []
    for st in range(0, len(actions), chunk):
        a = torch.from_numpy(actions[st : st + chunk]).float().to(device)
        b = len(a)
        pc = surf.expand(b, -1, -1)
        dist = hand_model(a, object_pc=pc)["distances"].clamp(min=0)
        out.append(dist.max(dim=-1)[0].cpu().numpy())
    return np.concatenate(out)


def _cal_q1_from_contacts(contact_points, contact_normals, cfg):
    """Verbatim port of the wrench-space / ConvexHull tail of
    benchmark/dexgys/q1.py::cal_q1, operating on plain numpy contact lists."""
    if len(contact_points) == 0:
        contact_points = [np.array([0, 0, 0], dtype=np.float32)]
        contact_normals = [np.array([1, 0, 0], dtype=np.float32)]
    contact_points_object = np.stack(contact_points).astype(np.float64)
    contact_normals = np.stack(contact_normals).astype(np.float64)
    n_contact = len(contact_points_object)

    if np.isnan(contact_points_object).any() or np.isnan(contact_normals).any():
        return 0.0

    u1 = np.stack(
        [-contact_normals[:, 1], contact_normals[:, 0], np.zeros([n_contact])], axis=1
    )
    u2 = np.stack([np.ones([n_contact]), np.zeros([n_contact]), np.zeros([n_contact])], axis=1)
    u = np.where(np.linalg.norm(u1, axis=1, keepdims=True) > 1e-8, u1, u2)
    u = u / np.linalg.norm(u, axis=1, keepdims=True)
    v = np.cross(u, contact_normals)
    theta = np.linspace(0, 2 * np.pi, cfg["m"], endpoint=False).reshape(cfg["m"], 1, 1)
    contact_forces = (
        contact_normals + cfg["mu"] * (np.cos(theta) * u + np.sin(theta) * v)
    ).reshape(-1, 3)

    origin = np.array([0, 0, 0], dtype=np.float64)
    wrenches = np.concatenate(
        [
            np.concatenate(
                [
                    contact_forces,
                    cfg["lambda_torque"]
                    * np.cross(np.tile(contact_points_object - origin, (cfg["m"], 1)), contact_forces),
                ],
                axis=1,
            ),
            np.array([[0, 0, 0, 0, 0, 0]], dtype=np.float64),
        ],
        axis=0,
    )
    try:
        import scipy.spatial

        wrench_space = scipy.spatial.ConvexHull(wrenches)
    except Exception:
        return 0.0
    q1 = 1.0
    for equation in wrench_space.equations:
        q1 = min(q1, abs(equation[6]) / np.linalg.norm(equation[:6]))
    return float(q1)


@torch.no_grad()
def compute_q1_batch(actions, pair, device="cuda:0", chunk=CHUNK, cfg=Q1_CFG):
    """actions: [N,28] np.float32 -> Q1 force-closure score [N] in [0,1]."""
    hand_model = get_hand_model(device)
    om = get_object_model(pair, device)
    N = len(actions)
    q1_out = np.zeros(N, dtype=np.float32)
    for st in range(0, N, chunk):
        a = torch.from_numpy(actions[st : st + chunk]).float().to(device)
        B = len(a)
        t = a[:, 0:3]
        R = axis_angle_to_matrix(a[:, 3:6])
        current_status = hand_model.chain.forward_kinematics(a[:, 6:])
        om.batch_size_each = B
        contacts = [[] for _ in range(B)]
        normals = [[] for _ in range(B)]
        for link_name, mesh in hand_model.mesh.items():
            surf_pts = mesh["surface_points"]
            if len(surf_pts) == 0:
                continue
            world = current_status[link_name].transform_points(surf_pts).expand(B, -1, -1)
            world = world @ R.transpose(1, 2) + t.unsqueeze(1)
            dist, nrm, closest = om.cal_distance(world, with_closest_points=True)
            nearest_idx = dist.argmax(dim=1)
            arangeB = torch.arange(B, device=device)
            val = dist[arangeB, nearest_idx]
            keep = (-val) < cfg["thres_contact"]
            cp = closest[arangeB, nearest_idx].cpu().numpy()
            cn = nrm[arangeB, nearest_idx].cpu().numpy()
            keep_np = keep.cpu().numpy()
            for b in range(B):
                if keep_np[b]:
                    contacts[b].append(cp[b])
                    normals[b].append(cn[b])
        for b in range(B):
            q1_out[st + b] = _cal_q1_from_contacts(contacts[b], normals[b], cfg)
    return q1_out
