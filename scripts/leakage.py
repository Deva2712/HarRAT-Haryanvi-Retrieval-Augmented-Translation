"""Hindi leakage scorer (plan Section 3, 'Defining Hindi leakage precisely') + dialect-marker recall.

    python scripts/leakage.py                                   # self-check
    python scripts/leakage.py lexicon_eval.tsv refs.txt hyps.txt [--slack 2]   # one line per segment, aligned

Lexicon TSV needs columns `haryanvi` and `hindi` (one whole token each). Use lexicon_eval.tsv ONLY: the
training half builds negatives and must never count leakage (A.4). Shared forms are excluded upstream.
"""
import csv, json, re, sys
from collections import Counter

TOKEN = re.compile(r"[\wऀ-ॣ०-ॿ]+")  # whole tokens incl. matras; dandas (U+0964/5) split


def tokens(text):
    return TOKEN.findall(text)


def load_lexicon(path):
    with open(path, encoding="utf-8") as f:
        return [(r["haryanvi"].strip(), r["hindi"].strip()) for r in csv.DictReader(f, delimiter="\t")]


def count(ref, hyp, lexicon, slack=2):
    """Per-form Counter of (opportunities, leaks, kept) for one segment.

    An opportunity is each reference position holding v_H. A leak is an opportunity whose aligned output
    window (position +/- slack) contains v_Hi and not v_H. `kept` = window contains v_H (marker recall).
    """
    r, h = tokens(ref), tokens(hyp)
    opp, leak, kept = Counter(), Counter(), Counter()
    for i, tok in enumerate(r):
        for har, hin in lexicon:
            if tok == har:
                win = h[max(0, i - slack): i + slack + 1]
                opp[har] += 1
                kept[har] += har in win
                leak[har] += (hin in win) and (har not in win)
    return opp, leak, kept


def score(refs, hyps, lexicon, slack=2):
    opp, leak, kept = Counter(), Counter(), Counter()
    for ref, hyp in zip(refs, hyps, strict=True):
        o, l, k = count(ref, hyp, lexicon, slack)
        opp += o; leak += l; kept += k
    forms = [f for f, _ in lexicon if opp[f]]
    return {
        "slack": slack, "n_segments": len(refs),
        "opportunities": sum(opp.values()), "leaks": sum(leak.values()),
        "L_pooled": sum(leak.values()) / sum(opp.values()) if opp else None,
        "L_per_form": sum(leak[f] / opp[f] for f in forms) / len(forms) if forms else None,
        "marker_recall": sum(kept.values()) / sum(opp.values()) if opp else None,
        "forms_with_opportunities": len(forms),
        "per_form": {f: {"opportunities": opp[f], "leaks": leak[f], "kept": kept[f]} for f in forms},
    }


def _selfcheck():
    lex = [("सै", "है"), ("बेरा", "पता"), ("अर", "और")]
    refs = ["तन्नै बेरा सै ना?", "अर यो के सै?", "ठीक सै।"]
    hyps = ["तुम्हें पता है ना?",   # two leaks (बेरा->पता, सै->है)
            "और यो के सै?",        # अर->और leaks, सै kept
            "ठीक है सै"]           # window has both: NOT a leak (sै present)
    s = score(refs, hyps, lex)
    assert s["opportunities"] == 5 and s["leaks"] == 3, s
    assert abs(s["L_pooled"] - 0.6) < 1e-9
    assert abs(s["L_per_form"] - (1 / 3 + 1 + 1) / 3) < 1e-9, s["L_per_form"]   # सै 1/3, बेरा 1/1, अर 1/1
    assert s["marker_recall"] == 2 / 5
    assert count("सै सै", "है", lex, slack=0)[1]["सै"] == 1                 # slack 0: only aligned position
    assert count("सै", "x x x है", lex, slack=2)[1]["सै"] == 0               # outside window -> no leak
    assert tokens("तन्नै, बेरा... सै?।") == ["तन्नै", "बेरा", "सै"]          # punctuation and danda never glue tokens
    print("ok")


if __name__ == "__main__":
    if len(sys.argv) < 4:
        _selfcheck()
    else:
        slack = int(sys.argv[sys.argv.index("--slack") + 1]) if "--slack" in sys.argv else 2
        read = lambda p: [l.rstrip("\n") for l in open(p, encoding="utf-8")]
        print(json.dumps(score(read(sys.argv[2]), read(sys.argv[3]), load_lexicon(sys.argv[1]), slack),
                         ensure_ascii=False, indent=1))
