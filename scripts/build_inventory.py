"""Build data/inventory/HarRAT_inventory.xlsx from files on disk (every number traces to cues.jsonl / CSVs).

Sheets: Collected sources | STAGE catalogue (registered, not collected) | Word count | Audit
"""
import csv, json
from collections import Counter, defaultdict
from pathlib import Path
from openpyxl import Workbook
from openpyxl.styles import Font
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ingest import EVAL_ONLY

ROOT = Path(__file__).resolve().parent.parent
INV = ROOT / "data/inventory"

SOURCES = {  # static facts from each dataset card; counts are computed below
    "src_vaani": ("Vaani: Haryanvi spontaneous speech transcripts", "transcript (native speakers)", "https://huggingface.co/datasets/ARTPARK-IISc/Vaani-transcription-part",
                  "CC-BY-4.0 (gated)", "d2acadff", "Real conversational register. ~0.25 h listed. PENDING: a team member must accept the gate"),
    "src_hindialect": ("HinDialect: Haryanvi folk songs", "literary / song", "https://huggingface.co/datasets/mteb/HinDialectClassification",
                       "CC-BY-SA 4.0", "d0f2bcfc", "Authentic Haryanvi; lines after 'भावार्थ' are a Standard Hindi gloss (tagged hindi)"),
    "src_globalpiqa": ("Global PIQA nonparallel (bgc_deva)", "written by native speakers", "https://huggingface.co/datasets/mrlbenchmarks/global-piqa-nonparallel",
                       "CC-BY-SA 4.0, EVALUATION ONLY", "6777742f", "llm_used = 0 on all 100 items. Card forbids training or seeding synthetic data: not in raw pool"),
    "src_globalpiqa_parallel": ("Global PIQA parallel (bgc_deva)", "translated by native speakers", "https://huggingface.co/datasets/mrlbenchmarks/global-piqa-parallel",
                       "CC-BY-SA 4.0, EVALUATION ONLY", "b0b18516", "103 four-way items with English originals. Card forbids training or seeding synthetic data: not in raw pool"),
    "src_haryanvitts": ("Haryanvi (Bangru) TTS prompts", "read-speech script", "https://huggingface.co/datasets/ankitdhiman/haryanvi-tts",
                        "Apache-2.0", "c00a2fd9", "Authorship undocumented; some lines are plain Standard Hindi; counted as unknown"),
    "src_snowmountain": ("Snow Mountain: Haryanvi Bible", "Bible translation", "https://huggingface.co/datasets/bridgeconn/snow-mountain",
                         "CC-BY-SA 4.0", "b7847b74", "Translated text: original_language = adapted, never counted as native"),
}


def bold_header(ws, header):
    ws.append(header)
    for c in ws[1]:
        c.font = Font(bold=True)


def main():
    units, words, docs, langs, pool = Counter(), Counter(), defaultdict(set), defaultdict(Counter), Counter()
    for line in (ROOT / "data/interim/cues.jsonl").open(encoding="utf-8"):
        r = json.loads(line)
        p, n = r["production_id"], len(r["clean_text"].split())
        units[p] += 1; words[p] += n; docs[p].add(r["episode_id"]); langs[p][r["original_language"] if r["quality_flag"] != "reject" else "reject"] += n
        pool[p] += n * (r["original_language"] == "haryanvi" and r["quality_flag"] != "reject" and r["content_type"] != "song"
                        and p not in EVAL_ONLY)

    wb = Workbook()
    ws = wb.active; ws.title = "Collected sources"
    hdr = ["production_id", "title", "source_type", "url", "licence", "revision", "documents", "lines (units)",
           "words total", "words haryanvi (native)", "raw-pool words (native, not song)", "words other", "original_language",
           "may release text?", "notes"]
    bold_header(ws, hdr)
    rows = []
    for p, (title, stype, url, lic, rev, note) in SOURCES.items():
        other = words[p] - langs[p]["haryanvi"]
        release = "text yes (CC-BY-SA); use for evaluation only" if p in EVAL_ONLY else f"yes, per {lic}"
        row = [p, title, stype, url, lic, rev, len(docs[p]), units[p], words[p], langs[p]["haryanvi"], pool[p], other,
               ", ".join(f"{k}={v}" for k, v in langs[p].items()) or "not downloaded", release, note]
        ws.append(row); rows.append(dict(zip(hdr, row)))
    with (INV / "source_inventory.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, hdr); w.writeheader(); w.writerows(rows)

    ws = wb.create_sheet("STAGE catalogue")
    stage = list(csv.reader((INV / "production_inventory.csv").open(encoding="utf-8")))
    bold_header(ws, stage[0])
    for r in stage[1:]:
        ws.append([int(x) if x.isdigit() else x for x in r])

    ws = wb.create_sheet("Word count")
    bold_header(ws, ["measure", "words"])
    native, raw_pool = sum(langs[p]["haryanvi"] for p in SOURCES), sum(pool.values())
    for k, v in [("RAW POOL: authentic Haryanvi, not song (plan Section 5 / A.1 / A.8)", raw_pool),
                 ("  of which conversational (dialogue)", "see: python scripts/ingest.py --count"),
                 ("Authentic Haryanvi songs (kept separately, not in pool)", sum(langs[p]["haryanvi"] for p in SOURCES if p == "src_hindialect")),
                 ("Authentic Haryanvi, evaluation-only (Global PIQA; licence forbids training)", sum(langs[p]["haryanvi"] for p in EVAL_ONLY)),
                 ("All words on disk", sum(words.values())),
                 ("Unknown provenance (TTS prompts)", sum(langs[p]["unknown"] for p in SOURCES)),
                 ("Translated Haryanvi (Bible, adapted)", sum(langs[p]["adapted"] for p in SOURCES)),
                 ("Standard Hindi gloss inside HinDialect", sum(langs[p]["hindi"] for p in SOURCES)),
                 ("Plan target: raw authentic Haryanvi (minimum)", 250000),
                 ("Raw pool share of minimum target", f"{raw_pool / 250000:.1%}")]:
        ws.append([k, v])

    ws = wb.create_sheet("Audit")
    bold_header(ws, ["check", "result", "pass"])
    res_file = ROOT / "data/audit/audit_200_result.json"
    if res_file.exists():
        res = json.loads(res_file.read_text())
        ws.append(["1. clean or minor >= 90%", res["check1_clean_or_minor"], res["check1_pass"]])
        ws.append(["2. severely garbled < 5%", res["check2_severely_garbled"], res["check2_pass"]])
        ws.append(["3. dialect forms normalised away = 0", res["check3_forms_normalised_away"], res["check3_pass"]])
        ws.append(["Labelled by", ", ".join(res["labellers"]), ""])
    else:
        ws.append(["Status", "TBD: 200-line sheet drawn (seed 42); waiting for hand labels in data/audit/audit_200.csv", ""])

    for s in wb.worksheets:
        for col in s.columns:
            s.column_dimensions[col[0].column_letter].width = min(60, max(10, *(len(str(c.value or "")) for c in col)))
    wb.save(INV / "HarRAT_inventory.xlsx")
    print(json.dumps({"native_haryanvi_words": native, "all_words": sum(words.values()),
                      "raw_pool": raw_pool, "per_source": {p: [units[p], words[p], langs[p]["haryanvi"], pool[p]] for p in SOURCES}}, indent=1))


if __name__ == "__main__":
    main()
