"""Split the reviewed correspondence lexicon into its two disjoint halves and lock them (plan A.4).

    python scripts/lexicon.py            # self-check
    python scripts/lexicon.py --lock     # data/lexicon/lexicon_reviewed.tsv -> lexicon_train.tsv + lexicon_eval.tsv

Input TSV (after Gemini extraction, two reviews and tie-break): haryanvi, hindi, confidence,
also_valid_in_haryanvi (yes/no), decision (accept/exclude), evidence. Only `accept` + `no` entries survive;
shared forms would produce false leaks. lexicon_train.tsv builds negatives, lexicon_eval.tsv counts leakage;
neither is ever used for the other job.
"""
import os, csv, hashlib, json, random, sys
from collections import Counter
from pathlib import Path
from leakage import tokens

ROOT = Path(os.environ.get("HARRAT_ROOT") or Path(__file__).resolve().parent.parent)
DIR = ROOT / "data/lexicon"
REVIEWED, LOCK = DIR / "lexicon_reviewed.tsv", DIR / "LEXICON_LOCK.json"
UNITS, ASSIGN = ROOT / "data/interim/units.jsonl", ROOT / "data/splits/production_assignment.json"
SEED = 42


def split_halves(entries, freq):
    """entries: dicts with haryanvi/hindi. freq: Counter of training-corpus token counts.

    Stratified by frequency: sort by count, then deal each consecutive pair one to each half at random,
    so both halves carry common and rare forms. Returns (train_half, eval_half, dropped).
    """
    keep, dropped, seen = [], [], set()
    for e in entries:
        har, hin = e["haryanvi"].strip(), e["hindi"].strip()
        reason = ("not accepted" if e.get("decision", "accept").strip().lower() != "accept" else
                  "shared form" if e.get("also_valid_in_haryanvi", "no").strip().lower() != "no" else
                  "not one whole token each" if len(tokens(har)) != 1 or len(tokens(hin)) != 1 else
                  "haryanvi equals hindi" if har == hin else
                  "duplicate haryanvi form" if har in seen else None)
        if reason:
            dropped.append((har, reason))
        else:
            seen.add(har)
            keep.append({**e, "haryanvi": har, "hindi": hin, "train_corpus_count": freq[har]})
    keep.sort(key=lambda e: (-e["train_corpus_count"], e["haryanvi"]))
    rng, halves = random.Random(SEED), ([], [])
    for i in range(0, len(keep), 2):
        first = rng.randrange(2)
        for k, e in enumerate(keep[i:i + 2]):
            halves[(first + k) % 2].append(e)
    return halves[0], halves[1], dropped


def main():
    for f in (REVIEWED, ASSIGN, UNITS):
        if not f.exists():
            sys.exit(f"Missing {f.relative_to(ROOT)}. Order: segment.py -> splits.py --lock -> reviewed lexicon -> this.")
    if LOCK.exists():
        sys.exit(f"{LOCK.relative_to(ROOT)} exists: the halves are locked and are never re-drawn.")
    assignment = json.loads(ASSIGN.read_text(encoding="utf-8"))["assignment"]
    freq = Counter(t for u in map(json.loads, UNITS.open(encoding="utf-8"))
                   if assignment.get(u["production_id"]) == "train" for t in tokens(u["text"]))
    entries = list(csv.DictReader(REVIEWED.open(encoding="utf-8"), delimiter="\t"))
    train, ev, dropped = split_halves(entries, freq)
    report = {"seed": SEED, "reviewed_entries": len(entries), "dropped": Counter(r for _, r in dropped),
              "sha256": {REVIEWED.name: hashlib.sha256(REVIEWED.read_bytes()).hexdigest()}}
    for name, half in (("lexicon_train.tsv", train), ("lexicon_eval.tsv", ev)):
        f = DIR / name
        with f.open("w", newline="", encoding="utf-8") as out:
            w = csv.DictWriter(out, fieldnames=list(half[0]), delimiter="\t", extrasaction="ignore")
            w.writeheader(); w.writerows(half)
        f.chmod(0o444)
        report[name] = {"entries": len(half), "train_corpus_occurrences": sum(e["train_corpus_count"] for e in half)}
        report["sha256"][name] = hashlib.sha256(f.read_bytes()).hexdigest()
    LOCK.write_text(json.dumps(report, indent=1, ensure_ascii=False)); LOCK.chmod(0o444)
    print(json.dumps(report, indent=1, ensure_ascii=False))
    print("Now re-run scripts/freeze_flores.py to fill the FLORES-IN leakage-opportunity count.")


def _selfcheck():
    rows = [dict(haryanvi=h, hindi=x, decision="accept", also_valid_in_haryanvi="no") for h, x in
            [("सै", "है"), ("बेरा", "पता"), ("अर", "और"), ("तन्नै", "तुम्हें"), ("मन्नै", "मुझे"), ("थाम", "तुम")]]
    rows += [dict(haryanvi="घरा", hindi="घर", decision="accept", also_valid_in_haryanvi="yes"),      # shared form
             dict(haryanvi="कोन्या", hindi="नहीं है", decision="accept", also_valid_in_haryanvi="no"),  # two tokens
             dict(haryanvi="छोरा", hindi="लड़का", decision="exclude", also_valid_in_haryanvi="no"),
             dict(haryanvi="सै", hindi="हैं", decision="accept", also_valid_in_haryanvi="no")]          # duplicate form
    freq = Counter({"सै": 900, "अर": 800, "बेरा": 50, "तन्नै": 40, "मन्नै": 5, "थाम": 4})
    tr, ev, dropped = split_halves(rows, freq)
    a, b = {e["haryanvi"] for e in tr}, {e["haryanvi"] for e in ev}
    assert len(a) == len(b) == 3 and not a & b, (a, b)
    assert len({"सै", "अर"} & a) == 1 and len({"बेरा", "तन्नै"} & a) == 1 and len({"मन्नै", "थाम"} & a) == 1  # strata
    assert sorted(r for _, r in dropped) == ["duplicate haryanvi form", "not accepted", "not one whole token each",
                                             "shared form"], dropped
    assert (tr, ev) == split_halves(rows, freq)[:2]                                                # deterministic
    print("ok")


if __name__ == "__main__":
    _selfcheck()
    if "--lock" in sys.argv:
        main()
