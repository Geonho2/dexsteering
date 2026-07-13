"""Builds a self-contained (base64-embedded) HTML viewer for the Phase 4-3
per-pair visualizations, with metric context pulled from main_table.json.
Pure post-processing over already-generated outputs; no GPU/model needed.
"""

import base64
import json
from pathlib import Path

REPO = Path("/workspace/dexter")
VIZ = REPO / "scratch/main/viz"
MAIN_TABLE = json.loads((REPO / "scratch/main/main_table.json").read_text())
OUT = Path("/tmp/claude-0/-workspace-dexter/5964cc61-7963-4009-97d1-aee82f5f9c5a/scratchpad/dexter_viz.html")
OUT.parent.mkdir(parents=True, exist_ok=True)

PAIR_ORDER = ["wineglass", "flashlight", "trigger_sprayer", "lotion_pump", "mug"]
PAIR_LABEL = {
    "wineglass": "wineglass · stem / bowl", "flashlight": "flashlight · handle / bulb+reflector",
    "trigger_sprayer": "trigger_sprayer · bottle body / trigger",
    "lotion_pump": "lotion_pump · bottle body / pump head", "mug": "mug · handle / body",
}


def data_uri(p: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(p.read_bytes()).decode("ascii")


def fmt(v):
    if v is None:
        return "—"
    if isinstance(v, float):
        if v != v:  # NaN
            return "—"
        return f"{v:.3f}"
    return str(v)


def metric_row(pair, method):
    r = MAIN_TABLE[pair]["rows"].get(method)
    if not r:
        return f'<tr><td>{method}</td><td colspan="4">—</td></tr>'
    return (f"<tr><td>{method}</td><td>{fmt(r.get('CSR'))}</td><td>{fmt(r.get('SimSuccess'))}</td>"
            f"<td>{fmt(r.get('AvoidRate'))}</td><td>{fmt(r.get('FCR'))}</td></tr>")


sections = []
for pair in PAIR_ORDER:
    info = MAIN_TABLE[pair]
    hard_case = info["hard_case"]
    tau = info["tau_obj_mm"]
    badge = '<span class="badge badge--hard">hard-case</span>' if hard_case else '<span class="badge">main table</span>'

    panels = []
    for suffix, label in [("GT", "GT"), ("BaseC_fail", "Base(C) — 대표 실패"), ("SMCA_pred_success", "SMC(decompose-C, pred) — 대표 성공")]:
        png = VIZ / f"{pair}_{suffix}.png"
        panels.append(f'''
        <figure class="panel">
          <img src="{data_uri(png)}" alt="{pair} {label}" loading="lazy">
          <figcaption>{label}</figcaption>
        </figure>''')

    rows = "".join(metric_row(pair, m) for m in
                   ["GT", "Base(A)", "Base(C)", "BoN-A(pred)", "BoN-C(pred)", "SMC(decompose-C, pred)"])

    sections.append(f'''
    <section class="pair" id="{pair}">
      <div class="pair__head">
        <h2>{PAIR_LABEL[pair]}</h2>
        <div class="pair__meta">{badge}<span class="tau">τ<sub>obj</sub> = {tau:.2f} mm</span></div>
      </div>
      <div class="panels">{"".join(panels)}</div>
      <table class="metrics">
        <thead><tr><th>method</th><th>CSR</th><th>SimSuccess</th><th>AvoidRate</th><th>FCR</th></tr></thead>
        <tbody>{rows}</tbody>
      </table>
    </section>''')

nav_links = "".join(f'<a href="#{p}">{p}</a>' for p in PAIR_ORDER)

html = f'''<!doctype html>
<html lang="ko"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>DextER · Phase 4-3 grasp visualizations</title>
<style>
:root {{
  --bg: #0a0c10; --surface: #12151b; --surface-2: #171b22; --border: #262c36;
  --text: #e7eaef; --text-muted: #8b93a3; --accent: #5b8cff; --accent-soft: #5b8cff26;
  --danger: #ef6a63; --mono: ui-monospace, "SF Mono", "Cascadia Code", "Roboto Mono", monospace;
  --sans: -apple-system, "Segoe UI", ui-sans-serif, "Pretendard", "Noto Sans KR", sans-serif;
}}
:root[data-theme="light"] {{
  --bg: #f5f6f8; --surface: #ffffff; --surface-2: #eef0f3; --border: #dde1e7;
  --text: #14171c; --text-muted: #5b6270; --accent: #2f5fd8; --accent-soft: #2f5fd81a;
  --danger: #c73f38;
}}
@media (prefers-color-scheme: light) {{
  :root:not([data-theme="dark"]) {{
    --bg: #f5f6f8; --surface: #ffffff; --surface-2: #eef0f3; --border: #dde1e7;
    --text: #14171c; --text-muted: #5b6270; --accent: #2f5fd8; --accent-soft: #2f5fd81a;
    --danger: #c73f38;
  }}
}}
* {{ box-sizing: border-box; }}
body {{
  margin: 0; background: var(--bg); color: var(--text); font-family: var(--sans);
  line-height: 1.5; -webkit-font-smoothing: antialiased;
}}
header {{
  padding: 2.5rem clamp(1rem, 4vw, 3rem) 1.5rem; border-bottom: 1px solid var(--border);
  position: sticky; top: 0; background: color-mix(in srgb, var(--bg) 92%, transparent);
  backdrop-filter: blur(10px); z-index: 10;
}}
h1 {{ margin: 0 0 0.35rem; font-size: 1.35rem; font-weight: 650; text-wrap: balance; letter-spacing: -0.01em; }}
.subtitle {{ margin: 0; color: var(--text-muted); font-size: 0.9rem; max-width: 62ch; }}
.legend {{
  display: flex; gap: 1.25rem; margin-top: 1rem; font-size: 0.8rem; color: var(--text-muted);
  flex-wrap: wrap;
}}
.legend span {{ display: inline-flex; align-items: center; gap: 0.4rem; }}
.dot {{ width: 9px; height: 9px; border-radius: 50%; display: inline-block; }}
.dot--p1 {{ background: #4f8cff; }} .dot--f {{ background: #e6534c; }} .dot--hand {{ background: #9aa1ac; }}
nav {{ display: flex; gap: 0.25rem; margin-top: 1.1rem; flex-wrap: wrap; }}
nav a {{
  color: var(--text-muted); text-decoration: none; font-size: 0.82rem; padding: 0.3rem 0.65rem;
  border-radius: 999px; border: 1px solid var(--border); font-family: var(--mono);
}}
nav a:hover {{ color: var(--text); border-color: var(--accent); }}
main {{ padding: 1.5rem clamp(1rem, 4vw, 3rem) 4rem; display: flex; flex-direction: column; gap: 2.5rem; max-width: 1180px; margin: 0 auto; }}
.pair {{ scroll-margin-top: 9rem; }}
.pair__head {{ display: flex; align-items: baseline; justify-content: space-between; gap: 1rem; flex-wrap: wrap; margin-bottom: 0.9rem; }}
.pair__head h2 {{ margin: 0; font-size: 1.05rem; font-weight: 620; text-transform: none; }}
.pair__meta {{ display: flex; align-items: center; gap: 0.6rem; }}
.tau {{ font-family: var(--mono); font-size: 0.78rem; color: var(--text-muted); }}
.badge {{
  font-family: var(--mono); font-size: 0.7rem; text-transform: uppercase; letter-spacing: 0.04em;
  padding: 0.2rem 0.5rem; border-radius: 4px; background: var(--accent-soft); color: var(--accent);
  border: 1px solid color-mix(in srgb, var(--accent) 35%, transparent);
}}
.badge--hard {{ background: color-mix(in srgb, var(--danger) 14%, transparent); color: var(--danger);
  border-color: color-mix(in srgb, var(--danger) 40%, transparent); }}
.panels {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 0.85rem; }}
.panel {{ margin: 0; background: var(--surface); border: 1px solid var(--border); border-radius: 10px; overflow: hidden; }}
.panel img {{ display: block; width: 100%; height: auto; background: #fff; }}
.panel figcaption {{ padding: 0.55rem 0.75rem; font-size: 0.78rem; color: var(--text-muted); font-family: var(--mono); }}
.metrics {{
  margin-top: 0.85rem; border-collapse: collapse; width: 100%; font-size: 0.82rem;
  background: var(--surface); border: 1px solid var(--border); border-radius: 10px; overflow: hidden;
}}
.metrics th, .metrics td {{ padding: 0.5rem 0.8rem; text-align: right; border-bottom: 1px solid var(--border); font-variant-numeric: tabular-nums; font-family: var(--mono); }}
.metrics th:first-child, .metrics td:first-child {{ text-align: left; color: var(--text-muted); font-family: var(--sans); }}
.metrics thead th {{ color: var(--text-muted); font-weight: 500; font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.03em; background: var(--surface-2); }}
.metrics tbody tr:last-child td {{ border-bottom: none; }}
.metrics tbody tr:hover {{ background: var(--surface-2); }}
footer {{ padding: 2rem clamp(1rem, 4vw, 3rem) 3rem; color: var(--text-muted); font-size: 0.78rem; max-width: 1180px; margin: 0 auto; }}
</style>
</head>
<body>
<header>
  <h1>DextER — grasp steering visualizations</h1>
  <p class="subtitle">쌍별 {{GT, Base(C) 대표 실패, SMC(decompose-C, pred) 대표 성공}} FK 재구성. 각 이미지는 2개 시야각(좌: view A, 우: view B). SMC는 prompt C(negative compositional guidance)를 &lt;grip 지시, avoid part&gt;로 분해한 뒤 steering — Base(C)와 "prompt C를 처리하는 두 방식"으로 비교됩니다(분해는 이상적 케이스 가정, 분해 단계 자체는 미검증 — 자세한 내용은 main_report.md 참조).</p>
  <div class="legend">
    <span><i class="dot dot--p1"></i>P1 (target part)</span>
    <span><i class="dot dot--f"></i>F_delta (avoid region, GT)</span>
    <span><i class="dot dot--hand"></i>hand FK link points</span>
  </div>
  <nav>{nav_links}</nav>
</header>
<main>
{"".join(sections)}
</main>
<footer>
  scratch/main/phase4_3_viz.py 산출물 기반, 지표는 main_table.json에서 그대로 인용. mug는 τ_obj &lt; 2mm(sub-FK-resolution)로 main table에서 hard-case로 분리됨.
</footer>
</body></html>'''

OUT.write_text(html)
print(f"wrote {OUT} ({len(html)/1024:.0f} KB)")
