"""Production-disjoint splits and cross-split duplicate check (plan A.3, A.12 step 1).

    python scripts/splits.py                 # self-check, then print the proposed assignment (writes nothing)
    python scripts/splits.py --lock [--challenge N]   # write data/splits/production_assignment.json ONCE

Whole productions only. Eligible = authentic Haryanvi, not song, not an evaluation-only source.
The assignment is never changed after locking (A.3); the script refuses to overwrite it.
"""
import os, hashlib, json, random, sys
from collections import Counter, defaultdict
from pathlib import Path
from ingest import EVAL_ONLY

ROOT = Path(os.environ.get("HARRAT_ROOT") or Path(__file__).resolve().parent.parent)
UNITS, DIR = ROOT / "data/interim/units.jsonl", ROOT / "data/splits"
ASSIGN, REMOVED = DIR / "production_assignment.json", DIR / "removed_duplicates.jsonl"
SEED, MIN_PRODUCTIONS, N_TEST, N_DEV = 42, 11, 2, 1     # A.3: train A-H, dev I, test J and K
JACCARD, NGRAM = 0.8, 5


def eligible(u):
    return (u["original_language"] == "haryanvi" and u["content_type"] != "song"
            and u["production_id"] not in EVAL_ONLY)


def assign(production_ids, n_challenge=0):
    """Seeded shuffle -> {production_id: split}. Raises if the plan's minimum cannot be met."""
    prods = sorted(set(production_ids))
    if len(prods) < MIN_PRODUCTIONS + n_challenge:
        raise SystemExit(f"STOP (A.3): need {MIN_PRODUCTIONS + n_challenge} eligible productions "
                         f"({MIN_PRODUCTIONS} + {n_challenge} challenge), have {len(prods)}: {prods}")
    random.Random(SEED).shuffle(prods)
    sizes = [("test", N_TEST), ("dev", N_DEV), ("challenge", n_challenge)]
    out = {}
    for split, n in sizes:
        out.update({p: split for p in prods[:n]})
        prods = prods[n:]
    out.update({p: "train" for p in prods})
    return dict(sorted(out.items()))


def grams(t):
    t = " ".join(t.split())
    return {t[i:i + NGRAM] for i in range(len(t) - NGRAM + 1)} or {t}


def near_duplicates(eval_texts, train_texts):
    """Indices of eval_texts that have an exact or near duplicate (char 5-gram Jaccard >= 0.8) in train_texts.

    ponytail: exact Jaccard, the quantity the plan's 128-permutation MinHash estimates. Fine to ~100k units;
    switch to datasketch LSH beyond that. The plan's second pass (embedding cosine >= 0.95) is NOT done here:
    add it once the dense encoder for retrieval is chosen and installed, using that same encoder.
    """
    index, sizes = defaultdict(list), []
    for j, t in enumerate(train_texts):
        g = grams(t)
        sizes.append(len(g))
        for x in g:
            index[x].append(j)
    hits = []
    for i, t in enumerate(eval_texts):
        g = grams(t)
        shared = Counter(j for x in g for j in index.get(x, ()))
        if any(n / (len(g) + sizes[j] - n) >= JACCARD for j, n in shared.items()):
            hits.append(i)
    return hits


def main(lock, n_challenge):
    if not UNITS.exists():
        sys.exit(f"No {UNITS.relative_to(ROOT)}: run scripts/segment.py first.")
    units = [u for u in map(json.loads, UNITS.open(encoding="utf-8")) if eligible(u)]
    words = Counter()
    for u in units:
        words[u["production_id"]] += u["n_words"]
    print(f"eligible productions: {len(words)}, eligible words: {sum(words.values())}")
    a = assign(words, n_challenge)
    by_split = defaultdict(list)
    for u in units:
        by_split[a[u["production_id"]]].append(u)
    removed = [dict(unit_id=u["unit_id"], split=s, text=u["text"])
               for s in ("dev", "test", "challenge")
               for u in (by_split[s][i] for i in near_duplicates([x["text"] for x in by_split[s]],
                                                                 [x["text"] for x in by_split["train"]]))]
    summary = {s: {"productions": sorted(p for p in a if a[p] == s), "words": sum(u["n_words"] for u in us),
                   "units": len(us)} for s, us in sorted(by_split.items())}
    print(json.dumps({"assignment": summary, "eval_units_removed_as_train_duplicates": len(removed)}, indent=1))
    if not lock:
        return print("Proposal only. Re-run with --lock to write it (once, permanently).")
    if ASSIGN.exists():
        sys.exit(f"{ASSIGN.relative_to(ROOT)} is already locked. A.3: never change it; if it must change, "
                 "record why in a change log and discard every earlier result.")
    DIR.mkdir(parents=True, exist_ok=True)
    REMOVED.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in removed), encoding="utf-8")
    body = {"seed": SEED, "assignment": a, "summary": summary, "duplicates_removed_from_eval_sides": len(removed),
            "duplicate_rule": f"char {NGRAM}-gram Jaccard >= {JACCARD} (exact); embedding pass pending",
            "removed_duplicates_sha256": hashlib.sha256(REMOVED.read_bytes()).hexdigest()}
    ASSIGN.write_text(json.dumps(body, indent=1, ensure_ascii=False), encoding="utf-8")
    for f in (ASSIGN, REMOVED):
        f.chmod(0o444)
    print(f"LOCKED {ASSIGN.relative_to(ROOT)} sha256={hashlib.sha256(ASSIGN.read_bytes()).hexdigest()}")


def _selfcheck():
    a = assign([f"prod{i:02d}" for i in range(1, 14)], n_challenge=1)
    c = Counter(a.values())
    assert c == {"train": 9, "test": 2, "dev": 1, "challenge": 1}, c
    assert a == assign([f"prod{i:02d}" for i in range(13, 0, -1)], n_challenge=1)      # order-independent, seeded
    try:
        assign(["a", "b"]); raise AssertionError("should refuse fewer than 11 productions")
    except SystemExit:
        pass
    train = ["हाम अपने खेत म्हं तरबूज की खेती करांगे।", "ठीक सै"]
    ev = ["हाम अपने खेत म्हं तरबूज की खेती करांगे", "ठीक सै", "तन्नै बेरा सै ना? मैं काल गाम जाऊंगा।", "ठीक सै भाई"]
    assert near_duplicates(ev, train) == [0, 1], near_duplicates(ev, train)           # near dup + exact short dup
    print("ok")


if __name__ == "__main__":
    _selfcheck()
    if "--check" not in sys.argv:
        n = int(sys.argv[sys.argv.index("--challenge") + 1]) if "--challenge" in sys.argv else 0
        main("--lock" in sys.argv, n)
