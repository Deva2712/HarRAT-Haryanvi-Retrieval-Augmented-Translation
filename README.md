# HarRAT: Haryanvi Retrieval-Augmented Translation

A final-year project that asks whether small open language models (3 to 4 billion parameters) can translate
between Standard Hindi and Haryanvi without quietly turning the Haryanvi into Hindi.

Team: Sarthak Amilkanthwar, Sri Hemanshu, Hrishikesh Reddy.

The full phase-by-phase record, with the file behind every number, is in [PROGRESS.md](PROGRESS.md).

## Status on 2026-12-14

- **Pipeline:** every stage of the plan (P0 to P7), the ablation configs and the scoring are written and run end
  to end on toy data (`python scripts/dryrun.py`).
- **Real result:** zero-shot (P0) on the FLORES-IN test set for all three models.
- **Blocker:** the plan needs 250,000 words of authentic conversational Haryanvi for training. We could legally
  obtain 0. The 292,393 words on disk are a Bible translation, folk songs, TTS prompts and an evaluation-only set.
- **Pilots:** to exercise the later stages anyway, we ran them on stand-in data that the plan excludes. These are
  kept apart and are not results for the paper (see below).
- **Not done:** the leakage and fidelity measures (they need a reviewed word list and a judge model), preference
  training (P4, P5), the ablations, and the 200-line hand audit.

## Result: zero-shot on FLORES-IN (1,012 pairs, 4-bit, greedy, seed 42)

chrF++ against the reference:

| Model | Hindi to Haryanvi | Haryanvi to Hindi |
|---|---|---|
| Qwen3.5-4B | 37.5 | 45.2 |
| Gemma-3-4B | 35.6 | 45.8 |
| Llama-3.2-3B | 33.6 | 41.3 |
| Source sentence copied unchanged | 39.2 | 39.2 |

Into Haryanvi, no model beats handing the Hindi sentence back unchanged. These are overlap scores only.

## Pilots outside the plan

Both pilots use data the plan rules out, so their numbers stay out of the paper's tables.

**Examples in the prompt.** Three examples from the FLORES-IN dev split (the plan says not to use it); nothing is
trained. chrF++, Hindi to Haryanvi:

| Model | Zero-shot | 3 random | 3 retrieved |
|---|---|---|---|
| Qwen3.5-4B | 37.5 | 39.6 | 39.8 |
| Gemma-3-4B | 35.6 | 39.2 | 39.7 |
| Llama-3.2-3B | 33.6 | 22.3 | 23.7 |

Llama's drop is not a translation result: 484 and 465 of its 1,012 outputs are one of the prompt's examples
returned word for word. The cause has not been checked.

**Fine-tuning on Bible verses.** The Haryanvi New Testament paired verse by verse with a Hindi Bible (6,369
training pairs; the Gospel of John held out as a 500-verse test). The plan keeps the Bible out of training.
chrF++, Hindi to Haryanvi:

| Model | Bible test: 1,000 pairs | Bible test: all pairs | FLORES-IN: zero-shot | FLORES-IN: all pairs | FLORES-IN: P3 |
|---|---|---|---|---|---|
| Qwen3.5-4B | 54.0 | 61.0 | 37.5 | 29.7 | 12.8 |
| Gemma-3-4B | 55.0 | 60.4 | 35.6 | 26.0 | 17.0 |
| Llama-3.2-3B | 53.6 | 62.1 | 33.6 | 31.9 | 17.9 |

More Bible data helps on Bible verses and hurts on news text. P3 gives the fine-tuned model three retrieved verses
in the prompt, which it never saw in training, and it writes out verses instead of translating. The P6 and P7
pilots (fine-tuning with examples in the prompt) were still running when this was written.

## Layout

| Path | What it holds |
|---|---|
| `scripts/` | The pipeline: ingest, segment, splits, lexicon, pairs, preferences, retrieval, `run.py` (all stages), `score.py`, the judge check, and the two pilot builders |
| `configs/` | Pinned model revisions and one YAML per run |
| `jobs/` | SLURM job scripts for the university DGX and the script that pulls results back |
| `data/` | Downloaded sources with their dataset cards, the download log with revisions, checksums, the inventory, the audit sample and the terms note |
| `runs/`, `results/`, `registry/` | Cached outputs and metrics per run, the scores, and one registry row per run |
| `pilot_bible/` | The Bible pilot, kept as a separate project root: data, runs, results |
| `logs/` | DGX job logs |

## Reproduce

```bash
python3.13 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python scripts/dryrun.py                 # whole pipeline on toy data, about three minutes
.venv/bin/python scripts/freeze_flores.py          # needs the two FLORES-IN files, see below
.venv/bin/python scripts/run.py configs/external/qwen/P0__external__flores.yaml   # needs a CUDA GPU for 4-bit
.venv/bin/python scripts/score.py auto             # cached outputs -> results/auto.json
```

Gemma and Llama are gated on Hugging Face: accept their licences and set `HF_TOKEN`.

## Not in this repository

- **FLORES-IN text.** The plan (A.15) says the benchmark is cited, not redistributed, and its card asks that it
  never enter training corpora. Download `flores_en_bgc_test.json` and `flores_en_hi_test.json` from
  `google/IndicGenBench_flores_in` (revision `f8650438298df086750ff4973661bb58a201a5ee`) into
  `data/external/flores_in/`, then run `scripts/freeze_flores.py`; the checksum is in `FREEZE_REPORT.json`. The
  pilot's dev files go in `data/pilot/flores_dev/`. For the same reason the per-run `outputs_flores.jsonl` files,
  which repeat the source and reference sentences, are left out; `metrics.json` and `results/auto.json` are in.
- **LoRA adapters** (336 to 464 MB each), which are over GitHub's file size limit.
- **The DGX account name and login address**, replaced by `DGX_USER` and `DGX_HOST` in scripts, logs and the registry.

## Data sources and licences

| Source | Licence | Note |
|---|---|---|
| HinDialect folk songs (`mteb/HinDialectClassification`) | CC BY-SA 4.0 | |
| Global PIQA (`mrlbenchmarks/global-piqa-nonparallel`, `-parallel`) | CC BY-SA 4.0 | Evaluation only: its card forbids training on it |
| Haryanvi TTS prompts (`ankitdhiman/haryanvi-tts`) | Apache-2.0 | |
| Snow Mountain Haryanvi New Testament (`bridgeconn/snow-mountain`) | CC BY-SA 4.0 | |
| Hindi Indian Revised Version (eBible.org `hin2017`) | CC BY-SA 4.0 | Bible pilot only |
| FLORES-IN (`google/IndicGenBench_flores_in`) | CC BY-SA 4.0 | Not redistributed here |

Revisions and download times are in `data/DOWNLOAD_LOG.tsv`; what each source's terms allow is in
`data/permissions/TERMS_NOTE.md`. Text derived from the CC BY-SA sources is shared under the same licence.
Nothing was scraped from any streaming platform.
