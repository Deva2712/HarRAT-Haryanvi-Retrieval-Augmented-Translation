"""Self-check for ingest.py + audit.py on a synthetic SRT in a temp dir. Run: python scripts/test_pipeline.py"""
import json, tempfile
from pathlib import Path
import ingest, audit

SRT = """1
00:00:01,000 --> 00:00:02,500
<i>- तन्नै बेरा सै ना?</i>

2
00:00:03,000 --> 00:00:04,000
हाम  खेत म्हं १२ बजे जावांगे

3
00:00:03,000 --> 00:00:04,000
हाम  खेत म्हं १२ बजे जावांगे

4
bad timestamp --> nope
कोन्या

5
00:00:05,000 --> 00:00:06,000
♪ गीत ♪
"""

with tempfile.TemporaryDirectory() as d:
    d = Path(d)
    (d / "data/raw/prod99").mkdir(parents=True)
    (d / "data/raw/prod99/ep001.srt").write_text(SRT, encoding="utf-8")
    ingest.RAW, ingest.OUT, ingest.INVENTORY = d / "data/raw", d / "cues.jsonl", d / "none.csv"
    ingest.ingest()
    cues = [json.loads(l) for l in ingest.OUT.open(encoding="utf-8")]

    assert len(cues) == 3, cues                                    # duplicate + malformed dropped
    assert cues[0]["clean_text"] == "तन्नै बेरा सै ना?"             # tags + speaker dash gone, forms kept
    assert cues[0]["raw_text"] == "<i>- तन्नै बेरा सै ना?</i>"     # raw never overwritten
    assert cues[1]["clean_text"] == "हाम खेत म्हं 12 बजे जावांगे"    # whitespace + digits, म्हं kept
    assert (cues[0]["start_ms"], cues[0]["end_ms"]) == (1000, 2500)
    assert cues[2]["content_type"] == "song"
    assert all(set(c) >= {"production_id", "episode_id", "source_type", "original_language", "start_ms",
                          "end_ms", "raw_text", "clean_text", "quality_flag", "content_type"} for c in cues)
    assert "prod99/ep001.srt" in (d / "data/raw/MANIFEST.tsv").read_text()
    assert not any(audit.normalised_away(c) for c in cues)
    assert audit.normalised_away({"raw_text": "<i>तन्नै सै?</i>", "clean_text": "तुम्हें है?"}) == ["सै", "तन्नै"]
    assert ingest.word_count()["all_words_on_disk"] == 4 + 6 + 3
print("ok")
