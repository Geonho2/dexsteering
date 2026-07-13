"""
Visualize real DextER inference on mug S10001 using actual DexGYS queries
(no negation/modification). Shows 8 diverse queries side by side as an HTML
slide deck, with language guidance visible per slide.

Object colored by OakBase part segmentation (mug_body vs mug_handle).
Each slide: one language guidance + one inferred grasp (hand mesh + contacts).

Run from repo root:
    CUDA_VISIBLE_DEVICES=2 python scratch/screening/viz_mug_queries.py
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
SCENE = "S10001"
CATEGORY = "mug"
NAME = "mug_s001"
OAKBASE_ROOT = Path("/root/data/OakInk/OakBase")

# Parts for mug_s001
PART_BODY = "mug_body"
PART_HANDLE = "mug_handle"
COLOR_BODY = "#4878cf"    # blue
COLOR_HANDLE = "#d65f5f"  # salmon/red
COLOR_OTHER = "#bbbbbb"   # gray

TEMPERATURE, TOP_K = 0.0, None  # greedy decoding — matches paper eval (sample_actions default)

# 8 queries selected from S10001/queries.json: diverse mix of body / handle / mixed
SELECTED_QUERY_INDICES = [0, 1, 3, 4, 5, 9, 12, 14]


def load_queries():
    q_path = DATA_ROOT / "data" / SCENE / "queries.json"
    all_queries = json.loads(q_path.read_text())[0]["queries"]
    return [all_queries[i] for i in SELECTED_QUERY_INDICES]


def build_object_trace(xyz, xyzc_labels, max_points=5000):
    if len(xyz) > max_points:
        rng = np.random.RandomState(0)
        idx = rng.choice(len(xyz), max_points, replace=False)
        xyz, xyzc_labels = xyz[idx], xyzc_labels[idx]
    colors = np.where(
        xyzc_labels == PART_HANDLE, COLOR_HANDLE,
        np.where(xyzc_labels == PART_BODY, COLOR_BODY, COLOR_OTHER)
    )
    return go.Scatter3d(
        x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2],
        mode="markers",
        marker=dict(size=2.5, color=colors, opacity=0.6),
        name=f"object  <span style='color:{COLOR_BODY}'>■</span> body  "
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
        return go.Scatter3d(
            x=[], y=[], z=[],
            mode="markers",
            visible=visible,
            showlegend=False,
        )
    colors = np.where(
        labels == PART_HANDLE, COLOR_HANDLE,
        np.where(labels == PART_BODY, COLOR_BODY, COLOR_OTHER)
    )
    return go.Scatter3d(
        x=pts[:, 0], y=pts[:, 1], z=pts[:, 2],
        mode="markers",
        marker=dict(
            size=9,
            color=colors,
            symbol="diamond",
            line=dict(width=1.5, color="#333333"),
        ),
        name="contacts",
        visible=visible,
        showlegend=False,
        hoverinfo="skip",
    )


def wrap_query(text, width=70):
    """Wrap long query text with <br> for HTML display."""
    words = text.split()
    lines, cur = [], []
    cur_len = 0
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
    traces = [object_trace]      # index 0, always visible
    slider_steps = []
    title_texts = []

    for qi, query in enumerate(queries):
        print(f"  Q{qi+1}/{len(queries)}: {query[:60]}...")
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

        n_body = int((labels == PART_BODY).sum()) if len(labels) else 0
        n_handle = int((labels == PART_HANDLE).sum()) if len(labels) else 0
        orig_idx = SELECTED_QUERY_INDICES[qi]
        slider_steps.append((hand_idx, contact_idx, orig_idx, query, n_body, n_handle, len(pts)))
        title_texts.append(query)

    # Build slider
    n_traces = len(traces)
    plotly_steps = []
    for hand_idx, contact_idx, orig_idx, query, n_body, n_handle, n_pts in slider_steps:
        visible = [True] + [False] * (n_traces - 1)
        visible[hand_idx] = True
        visible[contact_idx] = True

        label = f"Q{SELECTED_QUERY_INDICES.index(orig_idx)+1} (idx {orig_idx})"
        short = query[:40] + "..." if len(query) > 40 else query
        new_title = (
            f"<b>mug S10001 — DextER inference (unmodified queries)</b><br>"
            f"<span style='font-size:15px; color:#444'>"
            f"Q{SELECTED_QUERY_INDICES.index(orig_idx)+1} "
            f"(queries.json idx {orig_idx}) → "
            f"{n_pts} contacts  "
            f"[body={n_body}, handle={n_handle}]"
            f"</span><br>"
            f"<span style='font-size:13px; color:#1a6bb5; font-style:italic'>"
            f"\"{wrap_query(query, 80)}\""
            f"</span>"
        )
        plotly_steps.append(dict(
            method="update",
            label=label,
            args=[
                {"visible": visible},
                {"title.text": new_title},
            ],
        ))

    # Initial title (first query)
    qi0_data = slider_steps[0]
    init_title = (
        f"<b>mug S10001 — DextER inference (unmodified queries)</b><br>"
        f"<span style='font-size:15px; color:#444'>"
        f"Q1 (queries.json idx {qi0_data[2]}) → "
        f"{qi0_data[6]} contacts  "
        f"[body={qi0_data[4]}, handle={qi0_data[5]}]"
        f"</span><br>"
        f"<span style='font-size:13px; color:#1a6bb5; font-style:italic'>"
        f"\"{wrap_query(qi0_data[3], 80)}\""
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
        legend=dict(
            x=0.01, y=0.99, bgcolor="rgba(255,255,255,0.85)",
            bordercolor="#ccc", borderwidth=1, font=dict(size=12),
        ),
        sliders=[dict(
            active=0,
            currentvalue=dict(prefix="grasp: ", font=dict(size=13)),
            pad=dict(t=10, b=10),
            steps=plotly_steps,
        )],
        annotations=[
            dict(
                x=0.5, y=-0.08, xref="paper", yref="paper",
                text=(
                    "<span style='font-size:11px; color:#888'>"
                    f"Object: {CATEGORY} / {NAME} | "
                    f"Scene: {SCENE} | "
                    f"Checkpoint: checkpoints/dexter_repo/final | "
                    f"greedy decoding (T=0, paper eval) | "
                    f"OakBase part colors: "
                    f"<b style='color:{COLOR_BODY}'>■ body</b>  "
                    f"<b style='color:{COLOR_HANDLE}'>■ handle</b>"
                    f"</span>"
                ),
                showarrow=False,
            )
        ],
    )

    out_path = OUT_DIR / "viz_mug_greedy.html"
    fig.write_html(str(out_path), include_plotlyjs="cdn")
    print(f"\nsaved → {out_path}")


if __name__ == "__main__":
    main()
