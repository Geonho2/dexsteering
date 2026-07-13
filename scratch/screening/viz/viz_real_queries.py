"""
Visualize DextER greedy inference (T=0) on actual DexGYS language guidance
(queries.json) for 9 scenes: mug × 3, knife × 3, wineglass × 3.

Each scene → one HTML file with a slider over selected queries.
Object colored by OakBase part segmentation.

Run from repo root:
    CUDA_VISIBLE_DEVICES=0 python scratch/screening/viz_real_queries.py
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

OAKBASE_ROOT = Path("/root/data/OakInk/OakBase")
OUT_DIR = REPO / "scratch/screening"
TEMPERATURE, TOP_K = 0.0, None   # greedy — matches paper eval

# ── per-category part color scheme ──────────────────────────────────────────
PART_COLORS = {
    "mug":       {"mug_body":        "#4878cf",   # blue
                  "mug_handle":      "#e07b54"},  # orange
    "knife":     {"knife_blade":     "#d62728",   # red
                  "knife_handle":    "#4878cf"},  # blue
    "wineglass": {"wineglass_bowl":  "#4878cf",   # blue
                  "wineglass_stem":  "#e07b54",   # orange
                  "wineglass_base":  "#bbbbbb"},  # gray
}
DEFAULT_COLOR = "#cccccc"

# ── 9 scene configurations ───────────────────────────────────────────────────
# query_indices: which rows of queries.json to use (None = all)
SCENES = [
    # MUG
    dict(scene="S10001", category="mug", name="mug_s001",
         query_indices=[0, 3, 6, 9, 12, 14]),
    dict(scene="S10005", category="mug", name="mug_s005",
         query_indices=[0, 1, 4, 7, 13, 15]),
    dict(scene="S10009", category="mug", name="mug_s009",
         query_indices=[0, 1, 4, 6, 9, 14]),
    # KNIFE
    dict(scene="S20001", category="knife", name="knife_s001",
         query_indices=None),           # all 6
    dict(scene="S20005", category="knife", name="knife_s005",
         query_indices=[0, 2, 3, 4, 5, 6]),
    dict(scene="a20503", category="knife", name="knife_cutter4",
         query_indices=[0, 1, 2, 3, 5, 7]),
    # WINEGLASS
    dict(scene="o14102", category="wineglass", name="wineglass_2",
         query_indices=[0, 1, 2, 3, 5, 7]),
    dict(scene="o14104", category="wineglass", name="wineglass_4",
         query_indices=[0, 2, 5, 7, 9, 11]),
    dict(scene="o14107", category="wineglass", name="wineglass_7",
         query_indices=[0, 2, 3, 6, 9, 10]),
]


def load_scene_queries(scene_id, indices):
    p = DATA_ROOT / "data" / scene_id / "queries.json"
    all_q = json.loads(p.read_text())[0]["queries"]
    if indices is None:
        return list(enumerate(all_q))
    return [(i, all_q[i]) for i in indices]


def part_color(label, category):
    return PART_COLORS.get(category, {}).get(label, DEFAULT_COLOR)


def build_object_trace(xyz, xyzc_labels, category, max_points=5000):
    if len(xyz) > max_points:
        idx = np.random.RandomState(0).choice(len(xyz), max_points, replace=False)
        xyz, xyzc_labels = xyz[idx], xyzc_labels[idx]
    colors = np.array([part_color(l, category) for l in xyzc_labels])
    color_map = PART_COLORS.get(category, {})
    legend_parts = "  ".join(
        f"<span style='color:{c}'>■</span> {p.split('_', 1)[-1]}"
        for p, c in color_map.items()
    )
    return go.Scatter3d(
        x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2],
        mode="markers",
        marker=dict(size=2.5, color=colors, opacity=0.6),
        name=f"object  {legend_parts}",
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
        visible=visible, showlegend=False, hoverinfo="skip",
        lighting=dict(ambient=0.5, diffuse=0.8, specular=0.2),
        lightposition=dict(x=100, y=200, z=150),
    )


def build_contact_trace(pts, labels, category, visible):
    if len(pts) == 0:
        return go.Scatter3d(x=[], y=[], z=[], mode="markers",
                            visible=visible, showlegend=False)
    colors = np.array([part_color(l, category) for l in labels])
    return go.Scatter3d(
        x=pts[:, 0], y=pts[:, 1], z=pts[:, 2],
        mode="markers",
        marker=dict(size=9, color=colors, symbol="diamond",
                    line=dict(width=1.5, color="#333333")),
        visible=visible, showlegend=False, hoverinfo="skip",
    )


def wrap_query(text, width=72):
    words = text.split()
    lines, cur, cur_len = [], [], 0
    for w in words:
        if cur_len + len(w) + 1 > width and cur:
            lines.append(" ".join(cur))
            cur, cur_len = [], 0
        cur.append(w); cur_len += len(w) + 1
    if cur: lines.append(" ".join(cur))
    return "<br>".join(lines)


def part_breakdown(labels, category):
    color_map = PART_COLORS.get(category, {})
    parts = list(color_map.keys())
    counts = {p: int((labels == p).sum()) for p in parts}
    return "  ".join(f"{p.split('_',1)[-1]}={counts[p]}" for p in parts if p in counts)


def run_scene(model, preprocess, hand_model, cfg):
    scene_id = cfg["scene"]
    category = cfg["category"]
    name     = cfg["name"]

    query_list = load_scene_queries(scene_id, cfg["query_indices"])
    print(f"  {scene_id}/{name}  {len(query_list)} queries")

    xyzc = np.load(DATA_ROOT / "data" / scene_id / "xyzc.npy")
    pc6  = np.concatenate([xyzc[:, :3], np.ones_like(xyzc[:, :3]) * 0.5], axis=-1)
    xyz, xyzc_labels, xyz_tree = build_xyzc_label_index_knn(scene_id, category, name)

    object_trace = build_object_trace(xyz, xyzc_labels, category)
    traces       = [object_trace]   # idx 0, always visible
    slider_data  = []

    for qi, (orig_idx, query) in enumerate(query_list):
        print(f"    Q{qi+1} (idx {orig_idx}): {query[:55]}...", flush=True)
        out = generate_chunked(
            model, preprocess, pc6, query,
            K=1, temperature=TEMPERATURE, top_k=TOP_K,
            max_new_tokens=256, chunk_size=1,
        )
        action_vec = out["actions"][0]
        pts   = contacts_to_points(out["contacts"][0])
        labels = label_points_knn(pts, xyz_tree, xyzc_labels) if len(pts) else np.array([], dtype=object)

        is_first = (qi == 0)
        hand_idx    = len(traces)
        traces.append(build_hand_trace(hand_model, action_vec, is_first))
        contact_idx = len(traces)
        traces.append(build_contact_trace(pts, labels, category, is_first))

        slider_data.append(dict(
            hand_idx=hand_idx, contact_idx=contact_idx,
            orig_idx=orig_idx, query=query,
            n_pts=len(pts), breakdown=part_breakdown(labels, category),
        ))

    # build slider
    n_traces = len(traces)
    plotly_steps = []
    for qi, sd in enumerate(slider_data):
        visible = [True] + [False] * (n_traces - 1)
        visible[sd["hand_idx"]]    = True
        visible[sd["contact_idx"]] = True

        new_title = (
            f"<b>{category} {name} ({scene_id}) — DextER greedy (T=0)</b><br>"
            f"<span style='font-size:14px; color:#444'>"
            f"Q{qi+1} (queries.json idx {sd['orig_idx']})  "
            f"→  {sd['n_pts']} contact tokens  [{sd['breakdown']}]</span><br>"
            f"<span style='font-size:13px; color:#1a6bb5; font-style:italic'>"
            f"\"{wrap_query(sd['query'], 80)}\""
            f"</span>"
        )
        plotly_steps.append(dict(
            method="update",
            label=f"Q{qi+1}",
            args=[{"visible": visible}, {"title.text": new_title}],
        ))

    sd0 = slider_data[0]
    init_title = (
        f"<b>{category} {name} ({scene_id}) — DextER greedy (T=0)</b><br>"
        f"<span style='font-size:14px; color:#444'>"
        f"Q1 (queries.json idx {sd0['orig_idx']})  "
        f"→  {sd0['n_pts']} contact tokens  [{sd0['breakdown']}]</span><br>"
        f"<span style='font-size:13px; color:#1a6bb5; font-style:italic'>"
        f"\"{wrap_query(sd0['query'], 80)}\""
        f"</span>"
    )

    color_map = PART_COLORS.get(category, {})
    legend_note = "  ".join(
        f"<b style='color:{c}'>■ {p.split('_',1)[-1]}</b>"
        for p, c in color_map.items()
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
        margin=dict(t=190, b=60),
        legend=dict(x=0.01, y=0.99, bgcolor="rgba(255,255,255,0.85)",
                    bordercolor="#ccc", borderwidth=1, font=dict(size=12)),
        sliders=[dict(
            active=0,
            currentvalue=dict(prefix="grasp: ", font=dict(size=13)),
            pad=dict(t=10, b=10),
            steps=plotly_steps,
        )],
        annotations=[dict(
            x=0.5, y=-0.08, xref="paper", yref="paper", showarrow=False,
            text=(
                f"<span style='font-size:11px; color:#888'>"
                f"Checkpoint: checkpoints/dexter_repo/final | greedy (T=0) | "
                f"OakBase parts: {legend_note}"
                f"</span>"
            ),
        )],
    )

    out_path = OUT_DIR / f"viz_real_{category}_{scene_id}.html"
    fig.write_html(str(out_path), include_plotlyjs="cdn")
    print(f"    → saved {out_path.name}")
    return out_path


def main():
    print(f"device={DEVICE}")
    model, preprocess, _, _ = load_model()
    hand_model = ShadowHandModel(base_dir=str(REPO / "assets/shadowhand"), device=DEVICE)
    print("model loaded\n")

    saved = []
    for cfg in SCENES:
        path = run_scene(model, preprocess, hand_model, cfg)
        saved.append(path)
        print()

    print("done. files:")
    for p in saved:
        print(f"  {p}")


if __name__ == "__main__":
    main()
