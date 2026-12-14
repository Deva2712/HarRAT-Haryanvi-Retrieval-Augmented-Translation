"""Merge cues into research units (plan A.2). Run: python scripts/segment.py  (no data -> self-check only)

Reads data/interim/cues.jsonl, writes data/interim/units.jsonl. Reject cues are dropped first (A.1).
Cues without timestamps (non-subtitle sources) are never merged: each line is its own unit.
"""
import json, sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CUES, UNITS = ROOT / "data/interim/cues.jsonl", ROOT / "data/interim/units.jsonl"
MAX_GAP_MS, MAX_WORDS = 1200, 30          # A.2 settings; test on 100 merged units before scaling up
SENTENCE_END = ("।", "?", "!", '"', "”", "’", "'")
FLAG_ORDER = ["clean", "minor", "noisy"]


def merge(cues):
    """A.2 merge algorithm over one episode's cues (already in order). Yields lists of cues."""
    buf = []
    for cue in cues:
        if buf:
            prev = buf[-1]
            timed = cue["start_ms"] is not None and prev["end_ms"] is not None
            same_kind = (cue["content_type"], cue["original_language"]) == (prev["content_type"], prev["original_language"])
            if (timed and same_kind and cue["start_ms"] - prev["end_ms"] < MAX_GAP_MS
                    and not prev["clean_text"].endswith(SENTENCE_END)
                    and sum(len(c["clean_text"].split()) for c in buf) < MAX_WORDS):
                buf.append(cue)
                continue
            yield buf
        buf = [cue]
    if buf:
        yield buf


def units(cues):
    """All units for a list of cue dicts, with two units of context each side (same episode)."""
    episodes, out, stats = {}, [], Counter()
    for c in cues:
        if c["quality_flag"] != "reject":
            episodes.setdefault((c["production_id"], c["episode_id"]), []).append(c)
    seen = set()
    for (prod, ep), ep_cues in episodes.items():
        if all(c["start_ms"] is not None for c in ep_cues):
            ep_cues.sort(key=lambda c: c["start_ms"])
        ep_units = []
        for buf in merge(ep_cues):
            text = " ".join(c["clean_text"] for c in buf)
            n = len(text.split())
            # ponytail: recap = a unit of 8+ words already seen in this production; short replies ("ठीक सै")
            # legitimately repeat. Switch to run-of-units matching if real recaps slip through.
            if n >= 8 and (prod, text) in seen:
                stats["dropped_recap_repeat"] += 1
                continue
            seen.add((prod, text))
            ep_units.append(dict(
                unit_id=f"{prod}/{ep}/{len(ep_units):05d}", production_id=prod, episode_id=ep,
                start_ms=buf[0]["start_ms"], end_ms=buf[-1]["end_ms"], text=text, n_cues=len(buf), n_words=n,
                original_language=buf[0]["original_language"], content_type=buf[0]["content_type"],
                quality_flag=max((c["quality_flag"] for c in buf), key=FLAG_ORDER.index)))
            stats["units"] += 1
            stats["cues_merged_into_longer_units"] += len(buf) if len(buf) > 1 else 0
            stats["under_8_words" if n < 8 else "8_to_30_words" if n <= 30 else "over_30_words"] += 1
        for i, u in enumerate(ep_units):
            u["context_before"] = [x["text"] for x in ep_units[max(0, i - 2):i]]
            u["context_after"] = [x["text"] for x in ep_units[i + 1:i + 3]]
        out += ep_units
    return out, stats


def _selfcheck():
    cue = lambda s, e, t, **k: dict(production_id="p", episode_id="e1", start_ms=s, end_ms=e, clean_text=t,
                                    content_type="dialogue", original_language="haryanvi", quality_flag="clean", **k)
    us, st = units([
        cue(0, 1000, "हाम खेत म्हं"), cue(1500, 2500, "तरबूज की खेती करांगे।"),   # gap 500, no sentence end -> merge
        cue(2600, 3000, "ठीक सै"),                                                  # previous ends with danda -> new unit
        cue(9000, 9500, "अर तू?"),                                                  # gap > 1200 -> new unit
        {**cue(9600, 9900, "garbled"), "quality_flag": "reject"},                    # reject dropped
        {**cue(9600, 9900, "♪ गीत"), "content_type": "song"},                        # song never merges with dialogue
    ])
    assert [u["text"] for u in us] == ["हाम खेत म्हं तरबूज की खेती करांगे।", "ठीक सै", "अर तू?", "♪ गीत"], us
    assert us[0]["n_cues"] == 2 and (us[0]["start_ms"], us[0]["end_ms"]) == (0, 2500)
    assert us[1]["context_before"] == [us[0]["text"]] and us[1]["context_after"] == ["अर तू?", "♪ गीत"]
    long = [cue(i * 100, i * 100 + 50, "एक दो तीन चार पांच छह") for i in range(8)]   # 6 words each, no sentence end
    assert [u["n_words"] for u in units(long)[0]] == [30, 18]                        # stops growing at 30 words
    untimed = [cue(None, None, "पहली पंक्ति"), cue(None, None, "दूसरी पंक्ति")]
    assert len(units(untimed)[0]) == 2                                               # no timestamps -> never merged
    recap = [cue(0, 1, "यो एक लाम्बी बात सै जो हर बार दोहराई जावै सै।"),
             {**cue(0, 1, "यो एक लाम्बी बात सै जो हर बार दोहराई जावै सै।"), "episode_id": "e2"}]
    assert len(units(recap)[0]) == 1 and units(recap)[1]["dropped_recap_repeat"] == 1
    print("ok")


if __name__ == "__main__":
    _selfcheck()
    if CUES.exists() and "--check" not in sys.argv:
        us, st = units([json.loads(l) for l in CUES.open(encoding="utf-8")])
        UNITS.write_text("".join(json.dumps(u, ensure_ascii=False) + "\n" for u in us), encoding="utf-8")
        print(json.dumps(st, indent=1), f"-> {UNITS.relative_to(ROOT)}")
