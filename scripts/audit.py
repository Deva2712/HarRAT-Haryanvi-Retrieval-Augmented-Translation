"""200-cue quality audit (plan Section 5, 'A quality audit before scaling up').

    python scripts/audit.py sample   # draws 200 cues (seed 42) -> data/audit/audit_200.csv for hand labelling
    python scripts/audit.py score    # scores the hand-filled sheet against the three pass rules

Check 3 (no Haryanvi form normalised away) runs automatically on EVERY cue, raw_text vs clean_text.
"""
import csv, json, random, re, sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CUES, SHEET = ROOT / "data/interim/cues.jsonl", ROOT / "data/audit/audit_200.csv"
SEED, N = 42, 200

# From plan A.1. The .docx stores several conjuncts as corrupted glyphs (Thaana/Arabic codepoints).
# The forms marked PROPOSED are our reading of those glyphs and need supervisor confirmation.
PROTECTED = ["सै", "नै", "अर", "घरा", "बेरा", "आपणी", "थाम", "हाम",
             "म्ह", "म्हं", "मन्नै", "तन्नै", "न्यू", "कोन्या"]  # PROPOSED: last six (म्ह, मन्नै, तन्नै, कोन्या attested in our corpus)
LABELS = {"clean", "minor", "noisy", "reject"}


def load():
    if not CUES.exists():
        sys.exit(f"No {CUES.relative_to(ROOT)} yet: run scripts/ingest.py on permitted raw files first.")
    return [json.loads(l) for l in CUES.open(encoding="utf-8")]


def normalised_away(cue):
    """Protected forms whose whole-token count dropped from raw_text to clean_text."""
    tok = lambda t: Counter(re.findall(r"[\u0900-\u0963\u0966-\u097F]+", t))  # split on space + punctuation
    raw, cl = tok(cue["raw_text"]), tok(cue["clean_text"])
    return [f for f in PROTECTED if cl[f] < raw[f]]


def sample():
    cues = load()
    prods = {c["production_id"] for c in cues}
    if len(cues) < 2000 or len(prods) < 3:
        sys.exit(f"Plan says audit at ~2,000 cues from 3-4 productions; have {len(cues)} from {len(prods)}.")
    if SHEET.exists() and any(r["human_quality_flag"] for r in csv.DictReader(SHEET.open(encoding="utf-8"))):
        sys.exit(f"{SHEET.relative_to(ROOT)} already has human labels; move it aside before re-sampling.")
    rows = random.Random(SEED).sample(range(len(cues)), N)
    SHEET.parent.mkdir(parents=True, exist_ok=True)
    with SHEET.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["cue_index", "production_id", "episode_id", "start_ms", "raw_text", "clean_text",
                    "auto_flag", "human_quality_flag", "severely_garbled_y_n", "notes", "labeller"])
        for i in sorted(rows):
            c = cues[i]
            w.writerow([i, c["production_id"], c["episode_id"], c["start_ms"], c["raw_text"], c["clean_text"],
                        c["quality_flag"], "", "", "", ""])
    print(f"Wrote {N} cues to {SHEET.relative_to(ROOT)}. Fill human_quality_flag ({'/'.join(sorted(LABELS))}), "
          "severely_garbled_y_n and labeller (your name) by hand, then run: python scripts/audit.py score")


def score():
    rows = list(csv.DictReader(SHEET.open(encoding="utf-8")))
    bad = [r["cue_index"] for r in rows
           if r["human_quality_flag"] not in LABELS or r["severely_garbled_y_n"].lower() not in ("y", "n")
           or not r["labeller"].strip()]
    if bad:
        sys.exit(f"{len(bad)} rows not labelled yet (cue_index {', '.join(bad[:10])}...). Nothing scored.")
    n = len(rows)
    ok = sum(r["human_quality_flag"] in ("clean", "minor") for r in rows)
    garbled = sum(r["severely_garbled_y_n"].lower() == "y" for r in rows)
    hits = [(i, f) for i, c in enumerate(load()) for f in normalised_away(c)]
    result = {
        "n": n,
        "check1_clean_or_minor": f"{ok}/{n} = {ok / n:.1%} (need >= 90%)", "check1_pass": ok / n >= 0.90,
        "check2_severely_garbled": f"{garbled}/{n} = {garbled / n:.1%} (need < 5%)", "check2_pass": garbled / n < 0.05,
        "check3_forms_normalised_away": len(hits), "check3_pass": not hits,
        "check3_examples": hits[:10],
        "auto_vs_human_flag_agreement": f"{sum(r['auto_flag'] == r['human_quality_flag'] for r in rows)}/{n}",
        "labellers": sorted({r["labeller"].strip() for r in rows}),
    }
    pre = SHEET.with_name("audit_200_claude_prelabels.csv")
    if pre.exists():  # how far the human labels differ from Claude's blind pre-labels
        cl = {r["cue_index"]: r["claude_quality_flag"] for r in csv.DictReader(pre.open(encoding="utf-8"))}
        result["claude_vs_human_flag_agreement"] = f"{sum(cl.get(r['cue_index']) == r['human_quality_flag'] for r in rows)}/{n}"
    result["ALL_PASS"] = result["check1_pass"] and result["check2_pass"] and result["check3_pass"]
    out = SHEET.with_name("audit_200_result.json")
    out.write_text(json.dumps(result, indent=1, ensure_ascii=False))
    print(json.dumps(result, indent=1, ensure_ascii=False))
    if not result["ALL_PASS"]:
        print("STOP: a check failed. Report it; do not scale up scraping.")


if __name__ == "__main__":
    {"sample": sample, "score": score}[sys.argv[1] if len(sys.argv) > 1 else "sample"]()
