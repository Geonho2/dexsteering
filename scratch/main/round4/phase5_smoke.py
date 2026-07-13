"""Round 4 Phase 5 -- decomposer smoke over the first 20 R5 manifest prompt C
(prep signal only; NO R5 generation/eval). Loads results into the cache and
reports schema-valid rate + fallback rate. API/SDK absent -> these 20 fall to
rule-based/hard-fallback (populating the cache is the point: it surfaces how
many R5 pairs the current decomposer can handle without a key).

Usage: python scratch/main/round4/phase5_smoke.py
"""
import json
import sys
from pathlib import Path

R4 = Path("/workspace/dexter/scratch/main/round4")
sys.path.insert(0, str(R4))
from decomposer import decompose  # noqa: E402

manifest = json.loads((R4 / "r5_pair_manifest.json").read_text())
first20 = manifest["pairs"][:20]


def main():
    rows, n_schema, n_fallback, n_manual = [], 0, 0, 0
    for p in first20:
        r = decompose(p["prompt_C"])
        schema = all(k in r for k in ("grip_prompt", "avoid_part_text", "confidence", "fallback_used"))
        n_schema += schema
        n_fallback += bool(r.get("fallback_used"))
        n_manual += (r.get("source") == "manual_claude_session")
        rows.append(dict(rank=p["rank"], cate_id=p["cate_id"], source=r.get("source"),
                         fallback=r.get("fallback_used"), avoid=r.get("avoid_part_text")))
    out = dict(n=len(first20), schema_valid=n_schema, fallback=n_fallback,
               from_manual_cache=n_manual, rows=rows)
    (R4 / "phase5_smoke.json").write_text(json.dumps(out, indent=2))
    print(f"decomposer smoke over {len(first20)} R5 prompt C:")
    print(f"  schema-valid {n_schema}/{len(first20)}, fallback {n_fallback}/{len(first20)}, "
          f"manual-cache hits {n_manual}/{len(first20)}")
    print(f"  (no API key -> non-cached pairs fall to rule-based/hard-fallback; this is the R5-readiness signal)")
    for r in rows[:6]:
        print(f"    [{r['rank']}] {r['cate_id']}: source={r['source']} fallback={r['fallback']} avoid='{r['avoid']}'")
    print(f"saved -> {R4/'phase5_smoke.json'}")


if __name__ == "__main__":
    main()
