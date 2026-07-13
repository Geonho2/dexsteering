"""
Visualize real DextER inference on knife S20001 using actual DexGYS queries,
greedy decoding (T=0) — matches paper eval.

Run from repo root:
    CUDA_VISIBLE_DEVICES=2 python scratch/screening/viz_knife_greedy.py
"""

import json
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

from dexter.utils.shadowhand import ShadowHandModel  # noqa: E402

OUT_DIR = REPO / "scratch/screening"
SCENE = "S20001"
CATEGORY = "knife"
NAME = "knife_s001"

PART_BLADE  = "knife_blade"
PART_HANDLE = "knife_handle"
COLOR_BLADE  = "#d62728"   # red
COLOR_HANDLE = "#4878cf"   # blue
COLOR_OTHER  = "#bbbbbb"

TEMPERATURE, TOP_K = 0.0, None  # greedy decoding — matches paper eval


def load_queries():
    q_path = DATA_ROOT / "data" / SCENE / "queries.json"
    return json.loads(q_path.read_text())[0]["queries"]   # all 6


def build_object_trace(xyz, xyzc_labels, max_points=5000):
    if len(xyz) > max_points:
        idx = np.random.RandomState(0).choice(len(xyz), max_points, replace=False)
        xyz, xyzc_labels = xyz[idx], xyzc_labels[idx]
    colors = np.where(
        xyzc_labels == PART_BLADE, COLOR_BLADE,
        np.where(xyzc_labels == PART_HANDLE, COLOR_HANDLE, COLOR_OTHER)
    )
    return go.Scatter3d(
        x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2],
        mode="markers",
        marker=dict(size=2.5, color=colors, opacity=0.6),
        name=f"object  <span style='color:{COLOR_BLADE}'>■</span> blade  "
             f"<span style='color:{COLOR_HANDLE}'>■</span> handle",
        hoverinfo="skip",
        showlegend=True,
    )


def build_hand_trace(hand_model, action_vec, visible):
    action_tensor = torch.from_numpy(action_vec[:28]).float().unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        hand = hand_model(action_tensor, None, with_meshes=True)
    verts = hand["vertices"][0].cpu().numpy()
    faces = hand["faces"].cpu().numpy()
    return go.Mesh3d(
        x=verts[:, 0], y=verts[:, 1], z=verts[:, 2],
        i=faces[:, 0], j=faces[:, 1], k=faces[:, 2],
        color="#ffcc66", opacity=0.65,
        name="hand",
        visible=visible,
        showlegend=False,
        hoverinfo="skip",
        lighting=dict(ambient=0.5, diffuse=0.8, specular=0.2),
        lightposition=dict(x=100, y=200, z=150),
    )


def build_contact_trace(pts, labels, visible):
    if len(pts) == 0:
        return go.Scatter3d(x=[], y=[], z=[], mode="markers",
                            visible=visible, showlegend=False)
    colors = np.where(
        labels == PART_BLADE, COLOR_BLADE,
        np.where(labels == PART_HANDLE, COLOR_HANDLE, COLOR_OTHER)
    )
    return go.Scatter3d(
        x=pts[:, 0], y=pts[:, 1], z=pts[:, 2],
        mode="markers",
        marker=dict(size=9, color=colors, symbol="diamond",
                    line=dict(width=1.5, color="#333333")),
        name="contacts",
        visible=visible,
        showlegend=False,
        hoverinfo="skip",
    )


def wrap_query(text, width=70):
    words = text.split()
    lines, cur, cur_len = [], [], 0
    for w in words:
        if cur_len + len(w) + 1 > width and cur:
            lines.append(" ".join(cur))
            cur, cur_len = [], 0
        cur.append(w)
        cur_len += len(w) + 1
    if cur:
        lines.append(" ".join(cur))
    return "<br>".join(lines)


def main():
    print(f"device={DEVICE}")
    model, preprocess, action_tok, cfg = load_model()
    hand_model = ShadowHandModel(base_dir=str(REPO / "assets/shadowhand"), device=DEVICE)
    print("model loaded")

    queries = load_queries()
    print(f"loaded {len(queries)} queries for {SCENE}/{NAME}")

    xyzc = np.load(DATA_ROOT / "data" / SCENE / "xyzc.npy")
    pc6 = np.concatenate([xyzc[:, :3], np.ones_like(xyzc[:, :3]) * 0.5], axis=-1)
    xyz, xyzc_labels, xyz_tree = build_xyzc_label_index_knn(SCENE, CATEGORY, NAME)

    object_trace = build_object_trace(xyz, xyzc_labels)
    traces = [object_trace]
    slider_steps = []

    for qi, query in enumerate(queries):
        print(f"  Q{qi+1}/{len(queries)}: {query[:65]}...")
        out = generate_chunked(
            model, preprocess, pc6, query,
            K=1, temperature=TEMPERATURE, top_k=TOP_K,
            max_new_tokens=256, chunk_size=1,
        )
        action_vec = out["actions"][0]
        pts = contacts_to_points(out["contacts"][0])
        labels = label_points_knn(pts, xyz_tree, xyzc_labels) if len(pts) else np.array([], dtype=object)

        is_first = (qi == 0)
        hand_idx = len(traces)
        traces.append(build_hand_trace(hand_model, action_vec, is_first))
        contact_idx = len(traces)
        traces.append(build_contact_trace(pts, labels, is_first))

        n_blade  = int((labels == PART_BLADE).sum())  if len(labels) else 0
        n_handle = int((labels == PART_HANDLE).sum()) if len(labels) else 0
        slider_steps.append((hand_idx, contact_idx, qi, query, n_blade, n_handle, len(pts)))

    n_traces = len(traces)
    plotly_steps = []
    for hand_idx, contact_idx, qi, query, n_blade, n_handle, n_pts in slider_steps:
        visible = [True] + [False] * (n_traces - 1)
        visible[hand_idx] = True
        visible[contact_idx] = True
        new_title = (
            f"<b>knife S20001 — DextER inference (greedy, T=0)</b><br>"
            f"<span style='font-size:15px; color:#444'>"
            f"Q{qi+1} (queries.json idx {qi}) → "
            f"{n_pts} contacts  "
            f"[blade={n_blade}, handle={n_handle}]"
            f"</span><br>"
            f"<span style='font-size:13px; color:#1a6bb5; font-style:italic'>"
            f"\"{wrap_query(query, 80)}\""
            f"</span>"
        )
        plotly_steps.append(dict(
            method="update",
            label=f"Q{qi+1}",
            args=[{"visible": visible}, {"title.text": new_title}],
        ))

    qi0 = slider_steps[0]
    init_title = (
        f"<b>knife S20001 — DextER inference (greedy, T=0)</b><br>"
        f"<span style='font-size:15px; color:#444'>"
        f"Q1 (queries.json idx 0) → "
        f"{qi0[6]} contacts  "
        f"[blade={qi0[4]}, handle={qi0[5]}]"
        f"</span><br>"
        f"<span style='font-size:13px; color:#1a6bb5; font-style:italic'>"
        f"\"{wrap_query(qi0[3], 80)}\""
        f"</span>"
    )

    fig = go.Figure(data=traces)
    fig.update_layout(
        title=dict(text=init_title, x=0.5, xanchor="center", font=dict(size=14)),
        scene=dict(
            aspectmode="data",
            xaxis=dict(showticklabels=False, title=""),
            yaxis=dict(showticklabels=False, title=""),
            zaxis=dict(showticklabels=False, title=""),
        ),
        height=820,
        margin=dict(t=180, b=60),
        legend=dict(x=0.01, y=0.99, bgcolor="rgba(255,255,255,0.85)",
                    bordercolor="#ccc", borderwidth=1, font=dict(size=12)),
        sliders=[dict(
            active=0,
            currentvalue=dict(prefix="grasp: ", font=dict(size=13)),
            pad=dict(t=10, b=10),
            steps=plotly_steps,
        )],
        annotations=[dict(
            x=0.5, y=-0.08, xref="paper", yref="paper",
            text=(
                f"<span style='font-size:11px; color:#888'>"
                f"Object: {CATEGORY} / {NAME} | Scene: {SCENE} | "
                f"Checkpoint: checkpoints/dexter_repo/final | greedy decoding (T=0, paper eval) | "
                f"OakBase part colors: "
                f"<b style='color:{COLOR_BLADE}'>■ blade</b>  "
                f"<b style='color:{COLOR_HANDLE}'>■ handle</b>"
                f"</span>"
            ),
            showarrow=False,
        )],
    )

    out_path = OUT_DIR / "viz_knife_greedy.html"
    fig.write_html(str(out_path), include_plotlyjs="cdn")
    print(f"\nsaved → {out_path}")


if __name__ == "__main__":
    main()
