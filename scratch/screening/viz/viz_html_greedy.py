"""
Same as viz_html.py but with greedy (T=0) decoding so each condition produces
exactly one deterministic grasp. Slider has 3 steps (A / B / C).

Purpose: visually check whether condition C produces a qualitatively worse
grasp than A/B when using the model's single most-likely output.
"""

import sys
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import torch

PRIOR_SCRATCHPAD = "/workspace/dexter/scratch/main/lib"
sys.path.insert(0, PRIOR_SCRATCHPAD)
from negation_probe import DATA_ROOT, DEVICE, REPO, generate_chunked, load_model  # noqa: E402

sys.path.insert(0, str(Path("/workspace/dexter/scratch/screening")))
from ab_screen import build_xyzc_label_index_knn, contacts_to_points, label_points_knn  # noqa: E402
from smoke_abc import OBJECTS  # noqa: E402

from dexter.utils.shadowhand import ShadowHandModel  # noqa: E402

OUT_DIR = REPO / "scratch/screening"
TEMPERATURE = 0.0   # greedy — model.sample_actions will use do_sample=False
TOP_K = None
COND_COLOR = {"A": "#2ca02c", "B": "#ff7f0e", "C": "#9467bd"}  # green / orange / purple


def build_object_trace(xyz, xyzc_labels, target, avoid, max_points=4000):
    if len(xyz) > max_points:
        idx = np.random.RandomState(0).choice(len(xyz), max_points, replace=False)
        xyz, xyzc_labels = xyz[idx], xyzc_labels[idx]
    colors = np.where(xyzc_labels == target, "#1f77b4",
              np.where(xyzc_labels == avoid, "#d62728", "#bbbbbb"))
    return go.Scatter3d(
        x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2],
        mode="markers",
        marker=dict(size=2, color=colors, opacity=0.5),
        name="object (blue=target, red=avoid, gray=other)",
        hoverinfo="skip",
        showlegend=True,
    )


def build_contact_trace(pts, labels, cond, target, avoid, visible):
    if len(pts) == 0:
        pts_x, pts_y, pts_z, colors = [], [], [], []
    else:
        colors = np.where(labels == target, "#1f77b4",
                  np.where(labels == avoid, "#d62728", "#444444")).tolist()
        pts_x, pts_y, pts_z = pts[:, 0].tolist(), pts[:, 1].tolist(), pts[:, 2].tolist()
    return go.Scatter3d(
        x=pts_x, y=pts_y, z=pts_z,
        mode="markers",
        marker=dict(size=8, color=colors, symbol="diamond",
                    line=dict(width=1, color=COND_COLOR[cond])),
        name=f"contacts ({cond})",
        visible=visible,
        showlegend=False,
    )


def build_hand_mesh_trace(hand_model, action_vec, cond, visible):
    action_tensor = torch.from_numpy(action_vec[:28]).float().unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        hand = hand_model(action_tensor, None, with_meshes=True)
    verts = hand["vertices"][0].cpu().numpy()
    faces = hand["faces"].cpu().numpy()
    return go.Mesh3d(
        x=verts[:, 0], y=verts[:, 1], z=verts[:, 2],
        i=faces[:, 0], j=faces[:, 1], k=faces[:, 2],
        color=COND_COLOR[cond], opacity=0.5,
        name=f"hand ({cond})",
        visible=visible,
        showlegend=False,
        hoverinfo="skip",
    )


def run_object(model, preprocess, hand_model, obj_name, info):
    xyzc = np.load(DATA_ROOT / "data" / info["scene"] / "xyzc.npy")
    pc6 = np.concatenate([xyzc[:, :3], np.ones_like(xyzc[:, :3]) * 0.5], axis=-1)
    xyz, xyzc_labels, xyz_tree = build_xyzc_label_index_knn(
        info["scene"], info["category"], info["name"]
    )

    object_trace = build_object_trace(xyz, xyzc_labels, info["target"], info["avoid"])
    traces = [object_trace]  # index 0, always visible
    steps = []

    for cond in ["A", "B", "C"]:
        prompt = info[f"prompt_{cond}"]
        # K=1 — greedy is deterministic, one sample is enough
        out = generate_chunked(
            model, preprocess, pc6, prompt, K=1,
            temperature=TEMPERATURE, top_k=TOP_K,
            max_new_tokens=256, chunk_size=1,
        )
        pts = contacts_to_points(out["contacts"][0])
        labels = label_points_knn(pts, xyz_tree, xyzc_labels) if len(pts) else np.array([])

        is_first = (cond == "A")
        mesh_idx = len(traces)
        traces.append(build_hand_mesh_trace(hand_model, out["actions"][0], cond, is_first))
        contact_idx = len(traces)
        traces.append(build_contact_trace(pts, labels, cond, info["target"], info["avoid"], is_first))

        n_traces = None  # filled after loop
        steps.append(dict(
            cond=cond,
            mesh_idx=mesh_idx,
            contact_idx=contact_idx,
            n_pts=len(pts),
        ))
        print(f"  {cond}: {len(pts)} contact pts")

    n_traces = len(traces)
    slider_steps = []
    for s in steps:
        visible = [True] + [False] * (n_traces - 1)
        visible[s["mesh_idx"]] = True
        visible[s["contact_idx"]] = True
        slider_steps.append(dict(
            method="update",
            label=f"{s['cond']} ({s['n_pts']} contacts)",
            args=[{"visible": visible}],
        ))

    fig = go.Figure(data=traces)
    fig.update_layout(
        title=(
            f"{obj_name} — GREEDY (T=0) — target(blue)={info['target']} / avoid(red)={info['avoid']}<br>"
            f"<sub>green=A neutral, orange=B part-swap, purple=C avoidance. "
            f"diamond color = which part that contact landed on.</sub>"
        ),
        scene=dict(aspectmode="data"),
        height=850,
        sliders=[dict(
            active=0,
            currentvalue=dict(prefix="condition: "),
            steps=slider_steps,
        )],
    )
    out_path = OUT_DIR / f"viz_{obj_name}_greedy.html"
    fig.write_html(str(out_path), include_plotlyjs="cdn")
    print(f"  saved {out_path}")


if __name__ == "__main__":
    print(f"device={DEVICE}")
    model, preprocess, action_tok, cfg = load_model()
    hand_model = ShadowHandModel(base_dir=str(REPO / "assets/shadowhand"), device=DEVICE)
    print("model loaded")

    for obj_name, info in OBJECTS.items():
        print(f"\n=== {obj_name} ===")
        run_object(model, preprocess, hand_model, obj_name, info)

    print("\ndone")
