"""Freeze the FLORES-IN external set (plan A.9). Never used for training, retrieval, lexicon, prompts or selection.

Pairs each Haryanvi devtest sentence with the Hindi sentence that has the same English source
(IndicGenBench files carry no explicit IDs, and the bgc/hi files are in different orders).
Writes data/external/flores_in/flores_in_bgc_hi_devtest.jsonl (read-only) + overlap report + SHA-256.
"""
import hashlib, json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
D = ROOT / "data/external/flores_in"
OUT, REPORT = D / "flores_in_bgc_hi_devtest.jsonl", D / "FREEZE_REPORT.json"
CORPUS = ROOT / "data/interim/cues.jsonl"


def grams(t, n=8):
    return {t[i:i + n] for i in range(len(t) - n + 1)}


def opportunities(refs):
    """A.9: positions where a Haryanvi reference uses a lexicon_eval form. Under 300 -> leakage descriptive only."""
    lex = ROOT / "data/lexicon/lexicon_eval.tsv"
    if not lex.exists():
        return "TBD (needs lexicon_eval.tsv)"
    import leakage
    n = leakage.score(refs, refs, leakage.load_lexicon(lex))["opportunities"]
    return {"count": n, "leakage_on_this_set": "reportable" if n >= 300 else "descriptive only (fewer than 300)"}


def main():
    load = lambda lang: json.load((D / f"flores_en_{lang}_test.json").open(encoding="utf-8"))["examples"]
    hi = {e["source"]: e["target"] for e in load("hi")}
    pairs = [{"id": f"flores_devtest_{i:04d}", "en": e["source"], "bgc": e["target"], "hi": hi.get(e["source"])}
             for i, e in enumerate(load("bgc"))]
    unmatched = [p["id"] for p in pairs if p["hi"] is None]

    # ponytail: overlap against the whole ingested pool; rerun against train-split text once splits are frozen.
    pool = set().union(*(grams(json.loads(l)["clean_text"]) for l in CORPUS.open(encoding="utf-8")))
    for p in pairs:
        g = grams(p["bgc"])
        p["char8_overlap_with_pool"] = round(len(g & pool) / len(g), 3) if g else 0.0
    flagged = [p["id"] for p in pairs if p["char8_overlap_with_pool"] > 0.5]

    for f in (OUT, REPORT):
        if f.exists():
            f.chmod(0o644)
    OUT.write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in pairs), encoding="utf-8")
    report = {
        "release": "google/IndicGenBench_flores_in @ f8650438298df086750ff4973661bb58a201a5ee (CC-BY-SA 4.0)",
        "split": "devtest only; dev split not downloaded, never used",
        "pairs": len(pairs), "hi_unmatched": len(unmatched),
        "overlap_gt_50pct_vs_ingested_pool": len(flagged), "flagged_ids": flagged,
        "leakage_opportunities": opportunities([p["bgc"] for p in pairs]),
        "sha256": {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(D.glob("*.json*"))},
    }
    REPORT.write_text(json.dumps(report, indent=1, ensure_ascii=False))
    for f in D.iterdir():
        f.chmod(0o444)
    print(json.dumps({k: v for k, v in report.items() if k != "flagged_ids"}, indent=1))


if __name__ == "__main__":
    main()
