"""Generates round2_report.md tables programmatically from the Stage 4 JSON
outputs (main_table_v2.json, headroom_v2.json, diagnostics_v2.json) to avoid
manual transcription errors across the large row count (5 pairs x 24 rows)."""

import json
from pathlib import Path

ROUND2 = Path("/workspace/dexter/scratch/main/round2")
MAIN = json.loads((ROUND2 / "main_table_v2.json").read_text())
HEADROOM = json.loads((ROUND2 / "headroom_v2.json").read_text())
DIAG = json.loads((ROUND2 / "diagnostics_v2.json").read_text())

PAIRS = ["wineglass", "flashlight", "trigger_sprayer", "lotion_pump", "mug"]
HARD_CASE = {"mug"}
RULES = ["R0", "R1", "R2"]
SEL_ROWS = ["BoN-A", "BoN-C", "SMC(decompose-C)", "SMC-C"]


def fmt_ci(v):
    if v is None:
        return "—"
    mean, lo, hi = v
    if mean != mean:  # nan
        return "—"
    return f"{mean:.3f} [{lo:.3f},{hi:.3f}]"


def fmt_plain(v):
    if v is None or v != v:
        return "—"
    return f"{v:.3f}"


def gt_row_md(pair):
    gt = MAIN[pair]["GT"]
    return (f"| GT (n={gt['n']}) | {fmt_plain(gt['CSR'])} | {fmt_plain(gt['SimSuccess'])} | "
            f"{fmt_plain(gt['AvoidRate'])} | {fmt_plain(gt['FCR'])} |")


def base_row_md(pair, name):
    r = MAIN[pair][name]
    return (f"| {name} | {fmt_ci(r['CSR'])} | {fmt_ci(r['SimSuccess'])} | "
            f"{fmt_ci(r['AvoidRate'])} | {fmt_ci(r['FCR'])} |")


def sel_row_md(pair, base_name, variant, rule):
    key = f"{base_name}({variant})_{rule}"
    r = MAIN[pair].get(key)
    if r is None:
        return f"| {base_name}({variant}) | — | — | — | — |"
    nc = r.get("no_clean_rate")
    label = f"{base_name}({variant})"
    return (f"| {label} | {fmt_ci(r['CSR'])} | {fmt_ci(r['SimSuccess'])} | "
            f"{fmt_ci(r['AvoidRate'])} | {fmt_ci(r['FCR'])} | {fmt_plain(nc)} |")


def pair_table(pair, rule):
    lines = []
    lines.append(f"#### {pair} ({rule}) — tau_obj n/a here, see round1 report")
    lines.append("")
    lines.append("| method | CSR | SimSuccess | AvoidRate | FCR | no_clean_rate |")
    lines.append("|---|---|---|---|---|---|")
    gt = MAIN[pair]["GT"]
    lines.append(f"| GT (n={gt['n']}) | {fmt_plain(gt['CSR'])} | {fmt_plain(gt['SimSuccess'])} | "
                  f"{fmt_plain(gt['AvoidRate'])} | {fmt_plain(gt['FCR'])} | — |")
    ba, bc = MAIN[pair]["Base(A)"], MAIN[pair]["Base(C)"]
    lines.append(f"| Base(A) | {fmt_ci(ba['CSR'])} | {fmt_ci(ba['SimSuccess'])} | "
                  f"{fmt_ci(ba['AvoidRate'])} | {fmt_ci(ba['FCR'])} | — |")
    lines.append(f"| Base(C) | {fmt_ci(bc['CSR'])} | {fmt_ci(bc['SimSuccess'])} | "
                  f"{fmt_ci(bc['AvoidRate'])} | {fmt_ci(bc['FCR'])} | — |")
    for base_name in ["BoN-A", "BoN-C", "SMC(decompose-C)", "SMC-C"]:
        for variant in (["pred", "oracle"] if base_name != "SMC-C" else ["pred"]):
            lines.append(sel_row_md(pair, base_name, variant, rule))
    return "\n".join(lines)


def headroom_table():
    lines = ["| pair | pool | oracle_upper | rule(R0) | gap |", "|---|---|---|---|---|"]
    for pair in PAIRS:
        for pool, r in HEADROOM[pair].items():
            lines.append(f"| {pair} | {pool} | {r['oracle_upper_CSR']:.3f} | {r['rule_CSR_R0']:.3f} | "
                          f"**{r['gap']:.3f}** |")
    return "\n".join(lines)


def crosstab_table():
    ct = DIAG["penalty_violation_crosstab"]["crosstab"]
    lines = ["| n_penalty | violated | clean | violation_rate |", "|---|---|---|---|"]
    for bucket in ["0", "1", "2", "3+"]:
        v, c = ct[bucket]["violated"], ct[bucket]["clean"]
        rate = v / (v + c) if (v + c) else float("nan")
        lines.append(f"| {bucket} | {v} | {c} | {rate:.3f} |")
    return "\n".join(lines)


def lambda_table():
    lam = DIAG["lambda_sweep"]
    lines = ["| pair | method | CSR | SimSuccess | AvoidRate |", "|---|---|---|---|---|"]
    for pair, methods in lam.items():
        for method, r in methods.items():
            lines.append(f"| {pair} | {method} | {r['CSR']:.3f} | {r['SimSuccess']:.3f} | {r['AvoidRate']:.3f} |")
    return "\n".join(lines)


if __name__ == "__main__":
    out = []
    out.append("<!-- AUTO-GENERATED TABLES (build_report.py) -->\n")
    out.append("## Main Table v2 (R0/R1/R2 3벌)\n")
    for rule in RULES:
        out.append(f"### 규칙: {rule}\n")
        for pair in PAIRS:
            tag = " (hard-case)" if pair in HARD_CASE else ""
            out.append(pair_table(pair, rule) + tag + "\n")
    out.append("## Headroom v2 (N=16)\n")
    out.append(headroom_table() + "\n")
    out.append("## Penalty x Violation Crosstab\n")
    out.append(crosstab_table() + "\n")
    out.append(f"\nzero-penalty-but-violated rate: **{DIAG['penalty_violation_crosstab']['zero_penalty_violation_rate']:.3f}** "
               f"({DIAG['penalty_violation_crosstab']['zero_penalty_but_final_violation']}/"
               f"{DIAG['penalty_violation_crosstab']['zero_penalty_total']})\n")
    out.append("## Lambda Sweep\n")
    out.append(lambda_table() + "\n")

    (ROUND2 / "report_tables_autogen.md").write_text("\n".join(out))
    print("wrote report_tables_autogen.md")
