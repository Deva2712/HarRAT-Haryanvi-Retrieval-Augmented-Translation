"""Ingest raw subtitle files into the day-one inventory JSONL (plan Section 5, appendix A.1).

Layout:  data/raw/<production_id>/<episode_id>.srt|.vtt   (episode_id = file stem, e.g. ep014)
Writes:  data/interim/cues.jsonl, data/raw/MANIFEST.tsv (SHA-256 per raw file), raw files chmod 444.

    python scripts/ingest.py            # ingest everything under data/raw
    python scripts/ingest.py --count    # only report the Haryanvi word count on disk
"""
import csv, hashlib, json, re, sys, unicodedata
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW, OUT = ROOT / "data/raw", ROOT / "data/interim/cues.jsonl"
INVENTORY = ROOT / "data/inventory/production_inventory.csv"
# Global PIQA card: "we do not allow training of AI systems on Global PIQA, or on synthetic data that uses
# Global PIQA as a seed." Ingested for evaluation / challenge use only; never in the raw pool or retrieval index.
EVAL_ONLY = {"src_globalpiqa", "src_globalpiqa_parallel"}

TS = r"(?:(\d+):)?(\d{1,2}):(\d{2})[,.](\d{3})"
CUE_TIME = re.compile(TS + r"\s*-->\s*" + TS)
TAGS = re.compile(r"<[^>]+>|\{\\[^}]*\}")           # <i>, <font ...>, {\an8}
SPEAKER_DASH = re.compile(r"^\s*[-–—]\s*", re.M)     # dash marking a speaker turn
DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")  # digits stored as ASCII
FOREIGN = re.compile(r"[\u0600-\u08FF]")  # Arabic/Thaana/Syriac glyphs inside Devanagari text
LETTER = re.compile(r"[ऀ-ॣ०-ॿA-Za-z]")


def ms(h, m, s, f):
    return ((int(h or 0) * 60 + int(m)) * 60 + int(s)) * 1000 + int(f)


def parse_cues(text):
    """Yield (start_ms, end_ms, raw_text) or (None, None, raw_text) for a malformed timestamp line."""
    for block in re.split(r"\n\s*\n", text.replace("\r\n", "\n").replace("﻿", "")):
        lines = [l for l in block.split("\n") if l.strip()]
        idx = next((i for i, l in enumerate(lines) if "-->" in l), None)
        if idx is None:
            continue  # WEBVTT header, NOTE, STYLE, or bare cue number
        m = CUE_TIME.search(lines[idx])
        body = "\n".join(lines[idx + 1:])
        yield (ms(*m.groups()[:4]), ms(*m.groups()[4:]), body) if m else (None, None, body)


def clean(raw):
    """A.1 automatic rules only. Never touches Haryanvi forms, spelling variation or code-mixing."""
    t = unicodedata.normalize("NFC", raw)
    t = SPEAKER_DASH.sub("", TAGS.sub("", t))
    return " ".join(t.translate(DEVANAGARI_DIGITS).split())


def auto_flag(raw, clean_text):
    # ponytail: crude first-pass flag; the 200-cue hand audit is the real check.
    letters = len(LETTER.findall(clean_text))
    if FOREIGN.search(clean_text):
        return "noisy"
    if "�" in raw or letters < 0.5 * len(clean_text.replace(" ", "")):
        return "noisy" if letters else "reject"
    return "clean" if clean_text == " ".join(raw.split()) else "minor"


def inventory_languages():
    if not INVENTORY.exists():
        return {}
    return {r["production_id"]: r["original_language"] for r in csv.DictReader(INVENTORY.open(encoding="utf-8"))}


def srt_units(f, langs):
    for start, end, raw in parse_cues(f.read_bytes().decode("utf-8", "replace")):
        yield dict(episode_id=f.stem, source_type="subtitle", original_language=langs.get(f.parent.name, "unknown"),
                   start_ms=start, end_ms=end, raw_text=raw,
                   content_type="song" if re.search("[♪♫]", raw) else "dialogue")


def text_unit(ep, raw, lang, content, source_type):
    return dict(episode_id=ep, source_type=source_type, original_language=lang,
                start_ms=None, end_ms=None, raw_text=raw, content_type=content)


def hindialect(d):
    """Haryanvi folk songs (HinDialect, CC-BY-SA 4.0). Lines after a 'भावार्थ' marker are a Standard Hindi gloss."""
    import pandas as pd
    for split in ("train", "test"):
        df = pd.read_parquet(d / f"{split}.parquet")
        for i, text in enumerate(df[df.label == "haryanvi-bgc"].text):
            gloss = False
            for line in text.split("\n"):
                gloss = gloss or line.strip().startswith("भावार्थ")
                yield text_unit(f"{split}{i:04d}", line, "hindi" if gloss else "haryanvi",
                                "narration" if gloss else "song", "literary")


def globalpiqa(d):
    """Global PIQA bgc (CC-BY-SA 4.0): items written by native speakers; llm_used flags machine help."""
    for r in csv.DictReader((d / "nonparallel_bgc_deva.tsv").open(encoding="utf-8"), delimiter="\t"):
        for col in ("prompt", "solution0", "solution1"):
            yield text_unit(r["example_id"], r[col], "haryanvi" if r["llm_used"] == "0" else "unknown",
                            "narration", "written")


def globalpiqa_parallel(d):
    """Global PIQA parallel split, bgc_deva (CC-BY-SA 4.0, evaluation-only): 4-way items translated by native speakers."""
    for r in csv.DictReader((d / "parallel_bgc_deva.tsv").open(encoding="utf-8"), delimiter="\t"):
        for col in ("prompt", "solution0", "solution1", "solution2", "solution3"):
            yield text_unit(r["example_id"], r[col], "haryanvi", "narration", "written")


def haryanvitts(d):
    """Bangru TTS prompts (Apache-2.0). Authorship undocumented, possibly scripted/LLM-written -> 'unknown'."""
    for r in csv.DictReader((d / "metadata.csv").open(encoding="utf-8")):
        yield text_unit("all", r["text"], "unknown", "dialogue", "transcript")


def snowmountain(d):
    """Haryanvi Bible (Snow Mountain, CC-BY-SA 4.0). Translated text -> 'adapted', never native Haryanvi."""
    import tarfile
    with tarfile.open(d / "all_verses.tar.gz") as tf:
        for r in csv.DictReader(line.decode("utf-8") for line in tf.extractfile(tf.getmembers()[0])):
            yield text_unit(r["path"].split("/")[-2], r["sentence"], "adapted", "narration", "bible_translation")


def vaani(d):
    """Vaani Haryanvi (CC-BY-4.0): transcribed spontaneous speech by native speakers -> real conversational register."""
    import pyarrow.parquet as pq
    for f in sorted(d.rglob("*.parquet")):
        cols = [c for c in pq.read_schema(f).names if c != "audio"]  # skip audio bytes
        t = pq.read_table(f, columns=cols).to_pylist()
        text_col = next((c for c in ("transcript", "transcription", "text", "sentence") if c in cols), None)
        if not text_col:
            sys.exit(f"vaani: no transcript column in {f.name}; columns are {cols}")
        for i, r in enumerate(t):
            ep = str(r.get("speakerID") or r.get("speaker_id") or f.stem)
            yield text_unit(ep, r[text_col] or "", "haryanvi", "dialogue", "transcript")


READERS = {"src_vaani": vaani, "src_hindialect": hindialect, "src_globalpiqa": globalpiqa,
           "src_globalpiqa_parallel": globalpiqa_parallel,
           "src_haryanvitts": haryanvitts, "src_snowmountain": snowmountain}


def ingest():
    langs, stats = inventory_languages(), Counter()
    manifest = [("path", "sha256", "bytes")]
    for f in sorted(p for p in RAW.rglob("*") if p.is_file() and p.name != "MANIFEST.tsv"):
        manifest.append((str(f.relative_to(RAW)), hashlib.sha256(f.read_bytes()).hexdigest(), str(f.stat().st_size)))
        f.chmod(0o444)
    units = []
    for d in sorted(p for p in RAW.iterdir() if p.is_dir()):
        if d.name in READERS:
            units.append((d.name, READERS[d.name](d)))
        else:
            units += [(d.name, srt_units(f, langs)) for f in sorted(d.iterdir()) if f.suffix.lower() in (".srt", ".vtt")]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as out:
        for prod, gen in units:
            seen = set()
            for u in gen:
                raw = u["raw_text"]
                ct = clean(raw)
                if u["source_type"] == "subtitle" and (u["start_ms"] is None or u["end_ms"] < u["start_ms"]):
                    stats["dropped_malformed_timestamp"] += 1; continue
                if not ct:
                    stats["dropped_empty"] += 1; continue
                if (u["episode_id"], ct) in seen:
                    stats["dropped_duplicate_in_episode"] += 1; continue
                seen.add((u["episode_id"], ct))
                stats["changed_by_cleaning"] += ct != raw
                out.write(json.dumps({"production_id": prod, **u, "clean_text": ct,
                                      "quality_flag": auto_flag(raw, ct)}, ensure_ascii=False) + "\n")
                stats["cues_written"] += 1
    (RAW / "MANIFEST.tsv").chmod(0o644) if (RAW / "MANIFEST.tsv").exists() else None
    (RAW / "MANIFEST.tsv").write_text("\n".join("\t".join(r) for r in manifest) + "\n")
    print(json.dumps(stats, indent=1))


def word_count():
    """Words (whitespace-split clean_text) on disk, bucketed the way the plan uses them.

    Raw pool (Section 5) = authentic Haryanvi usable for retrieval / pair sampling. Songs are kept but excluded
    (A.1: 'never used as conversational training data'; A.8: index takes conversational/mixed only).
    """
    c, by = Counter(), Counter()
    for line in OUT.open(encoding="utf-8") if OUT.exists() else []:
        r = json.loads(line)
        n = len(r["clean_text"].split())
        c["all_words_on_disk"] += n
        by[f"{r['production_id']} | {r['original_language']} | {r['content_type']}"] += n
        if r["original_language"] == "haryanvi" and r["quality_flag"] != "reject":
            c["authentic_haryanvi_all_registers"] += n
            if r["content_type"] == "song":
                c["  songs (kept separately, not in pool)"] += n
            elif r["production_id"] in EVAL_ONLY:
                c["  evaluation-only sources (Global PIQA; licence forbids training)"] += n
            else:
                c["RAW_POOL_WORDS (authentic, not song) vs 250k target"] += n
                c["  of which conversational (dialogue)"] += n * (r["content_type"] == "dialogue")
    print(json.dumps({**c, "breakdown": dict(sorted(by.items()))} if c else
                     {"all_words_on_disk": 0, "note": f"no {OUT.relative_to(ROOT)} yet"}, indent=1, ensure_ascii=False))
    return c


if __name__ == "__main__":
    word_count() if "--count" in sys.argv else (ingest(), word_count())
