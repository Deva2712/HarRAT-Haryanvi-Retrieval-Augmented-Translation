# HarRAT: phase-wise progress

Updated 2026-12-14 (11:00). Every number below comes from a file on disk; the file is named next to it.
Phases follow the research plan (HarRAT_Student_Research_Plan_FINAL.docx), Section 5 and Appendix A.12.

## Where we are

**Phases 0 and 2 are done; none of the others can be completed yet.** Everything that can run without new inputs
has been run. We are still in Phase 1 (data acquisition): the trainable pool is **0 words** against the plan's 250,000-word minimum, and nothing on
disk changed between 2026-10-09 and 2026-12-12 (Vaani gate not accepted, 0 of 200 audit labels, no Hugging Face
or Gemini / Vertex AI credentials). A GPU is now available (DGX, below); the STAGE request was dropped (below). Hugging Face was searched again on
2026-12-12: no new Haryanvi dataset.

What did change on 2026-12-12: **the code for phases 5 to 12 now exists and the whole chain, phases 3 to 12, runs
end to end on a toy corpus** (`scripts/dryrun.py`): 36 run configs (P0 to P7, the SFT curve, the ablations),
cached outputs, automatic scores, blind scoring and both paper tables. That run proves the plumbing only. No
real pair, preference record, model output or score exists; every cell of the real tables is still TBD.

## DGX account (checked 2026-12-12)

A borrowed account on the university DGX (login node reachable only on the university network;
1 GPU, 4 CPUs, 16 GB RAM per job, jobs up to 7 days). **Hard limit 50 GB; the account is blocked if it goes over.**

- **Used: 30 GB of 50 GB before we started, all of it the owner's other work. Free: about 20 GB.** Measured with `du`
  on a compute node, as the admin's note requires. Only names and sizes were read.
- **Our rule: nothing heavy in the account.** Code, logs and outputs go in `~/harrat` (a few MB, capped at 1 GB by the
  job script). Python packages, model weights and checkpoints go in the compute node's own `/tmp` (1.3 TB free, not
  part of the quota) and are deleted when each job ends. The job stops by itself if the account reaches 45 GB.
- **The account expires on 31 December 2026** and its data is deleted 10 days later. All DGX work must be finished
  and copied back before then, unless the account is extended.
- GPU nodes have internet (Hugging Face reachable), driver 550 / CUDA 12.4, A100 40 GB cards and 20 GB slices.
- **Two jobs done** (46914 and 46965; logs in `logs/`). Account after them: 29.7 GB, none of it ours. Each job
  kept its heavy files in node `/tmp` and deleted them.
- The 1 GPU / 4 CPU / 16 GB limit applies to the whole account at once, so our jobs and the owner's queue behind each other.

## First real results: zero-shot on FLORES-IN, all three models (2026-12-12 and 2026-12-13)

Runs `harrat/{qwen,gemma,llama}/P0/external/flores/seed42` (4-bit NF4, greedy, 1,012 pairs each way; outputs in
`runs/.../outputs_flores.jsonl`, scores in `results/auto.json`, rows in `registry/runs.csv`). Qwen: DGX job 46914
on 12 December. Gemma and Llama: job 46965 on 13 December (27 minutes, same package versions).

| Hindi to Haryanvi | chrF++ | BLEU | Exact copies of the input | Similarity to own input (chrF++) | Outputs mainly in another script |
|---|---|---|---|---|---|
| Qwen3.5-4B | 37.5 | 10.5 | 114 of 1,012 | 85.5 | 21 (Latin) |
| Gemma-3-4B | 35.6 | 9.3 | 75 of 1,012 | 73.4 | 1 |
| Llama-3.2-3B | 33.6 | 8.9 | 582 of 1,012 | 83.6 | 147 (133 in Gurmukhi, the Punjabi script) |
| Source copied unchanged | 39.2 | | | | |

| Haryanvi to Hindi | chrF++ | BLEU | Exact copies of the input |
|---|---|---|---|
| Qwen3.5-4B | 45.2 | 20.0 | 57 |
| Gemma-3-4B | 45.8 | 20.6 | 45 |
| Llama-3.2-3B | 41.3 | 15.1 | 303 |
| Source copied unchanged | 38.1 | | |

- **Into Haryanvi, all three models score below simply copying the Hindi sentence.** Into Hindi all three beat it.
  This is the drift towards Hindi that the study is about, seen without any lexicon.
- No empty outputs. For Qwen, 3 of 2,024 outputs reached the 256-token cap (not checked for Gemma and Llama).
- Leakage and fidelity are **not** scored: they need the lexicon and Gemini.
- These runs use our own prompt wording, which the supervisor has not confirmed. If the wording changes, they become
  pilots and are re-run under new IDs.
- Gemma and Llama were not put through the toy-data training check (`dryrun.py gemma`, `dryrun.py llama`).

**DGX after the runs:** results copied to this Mac and verified file by file (18 files, identical SHA-256), then
`~/harrat` was deleted from the DGX on 2026-12-13 at the user's request. Nothing of ours is stored there now; the
next job re-uploads the code (about 3 MB). The Hugging Face token was passed to the job in memory and is in no file.

**GPU path checked on toy data** (`dryrun.py qwen`, same job, exit 0): Qwen loads in 4-bit, LoRA lands on all seven
projection families (128 modules, 84.9M trainable parameters), SFT, DPO (start loss 0.6931 = ln 2) and P0 to P7
all run; peak GPU memory 14.9 GB at microbatch 8, 4.4 GB for generation. Still unchecked: Gemma and Llama.

**Versions on the DGX** (`logs/freeze-46914.txt`): torch 2.11.0+cu126, transformers 5.27.1, peft 0.22.0,
bitsandbytes 0.51.0. The default torch wheel (CUDA 13.0) does not work with the DGX driver (550, CUDA 12.4);
the job falls back to the cu126 build.

## Presentation deck (2026-12-13, pilot slides added 2026-12-14)

`slides/HarRAT_Deck.pptx`: 13 slides with speaker notes for the 15-minute presentation, in the look of the ADNN
irreversibility deck. Built by `slides/make_deck.py`, which reads the numbers from `results/auto.json` and the cached
outputs, and now shows all three models. Slides 9 and 10 (added 2026-12-14 at the user's request) show the two
pilots, each with a banner saying it is outside the plan and not a result for the paper; the plan, limits and
next slides were reworded to match, and the sections after them renumbered. The title slide has the three team members and roll numbers
(Sarthak Amilkanthwar SE23UCSE019, Sri Hemanshu SE23UCSE057, Hrishikesh Reddy SE23UCSE065); at the user's request
(2026-12-13) no slide or note mentions a supervisor. Checked by file validation and font measurement only; it has
not been viewed as rendered slides.

## Pilots outside the plan (started 2026-12-13, at the user's request to run the remaining stages)

The remaining stages need example pairs and training pairs, and the real corpus has none. So that they can run at
all, two stand-ins are used. **Both break a rule of the plan, are kept apart from the real project files, and must
not enter the paper tables.** Results so far are in "Pilot results" just below.

| Pilot | Stand-in data | Plan rule it breaks | Stages | Where |
|---|---|---|---|---|
| Few-shot | FLORES-IN dev split (997 pairs) as prompt examples only; nothing trained on it | A.9: the dev split is not used at all | P1 (random 3-shot), P3-style (retrieved 3-shot, no fine-tuning) | `scripts/pilot_fewshot.py`, `configs/pilot/`, runs under ablation `pilot_floresdev` |
| Bible fine-tuning | Haryanvi New Testament (Snow Mountain) paired by verse number with the Hindi Indian Revised Version (eBible.org hin2017, CC-BY-SA 4.0): 7,702 verses joined, 173 dropped by a length filter, 6,369 train / 282 dev (Hebrews) / 500 test (John) | A.1: the Bible is translated text in biblical register and stays out of training | P2 on 1,000 pairs, P2 on all pairs, P3, P6, P7 | `scripts/pilot_bible.py`, `pilot_bible/` (its own project root), `configs/pilot_bible/` |

Not possible even as a pilot: **P4 and P5 (DPO)**. Preference records need the reviewed word list or Gemini, and
neither exists.

DGX queue (borrowed account, one GPU at a time, so the jobs run one after another): 46970 few-shot pilot, then
46971 to 46973 (P2 on 1,000 pairs: Qwen, Gemma, Llama), 46974 to 46976 (P2 on all pairs, then P3), 46977 to 46979
(P6), 46980 to 46982 (P7). P6 and P7 use micro-batch 2 with accumulation 8 (same effective batch) because their
prompts are about four times longer. Measured: Qwen's all-pairs P2 plus P3 took 4 h 44 min. P6 and P7 have not run yet; estimate 10 to 13 hours each.

### Pilot results (pulled 2026-12-13, 20:50; files: `results/auto.json`, `pilot_bible/results/auto.json`)

Few-shot pilot, FLORES-IN devtest, 1,012 pairs, chrF++ (job 46970, 1 h 46 min, all six runs exit 0):

| Hindi to Haryanvi | Zero-shot (P0) | 3 random examples | 3 retrieved examples | Source copied unchanged |
|---|---|---|---|---|
| Qwen3.5-4B | 37.5 | 39.6 | 39.8 | 39.2 |
| Gemma-3-4B | 35.6 | 39.2 | 39.7 | 39.2 |
| Llama-3.2-3B | 33.6 | 22.3 | 23.7 | 39.2 |

Haryanvi to Hindi: Qwen 45.2 / 47.3 / 47.5, Gemma 45.8 / 47.7 / 48.5, Llama 41.3 / 22.6 / 25.2.
Llama's drop is not a translation result: 484 (random) and 465 (retrieved) of its 1,012 outputs are one of the
prompt's example sentences returned word for word. Qwen does that once, Gemma never. Not yet investigated whether
our prompt layout causes it. With examples, no model wrote in another script.

Bible fine-tuning on 1,000 pairs (P2, jobs 46971 to 46973, about 1 hour each, exit 0), chrF++:

| Hindi to Haryanvi | Bible test (John, 500 verses) | FLORES-IN, fine-tuned | FLORES-IN, zero-shot |
|---|---|---|---|
| Qwen3.5-4B | 54.0 | 34.6 | 37.5 |
| Gemma-3-4B | 55.0 | 28.2 | 35.6 |
| Llama-3.2-3B | 53.6 | 35.4 | 33.6 |
| Source copied unchanged | 21.9 | 39.2 | 39.2 |

No zero-shot run exists on the Bible test set, so the gain from fine-tuning there is not measured. On FLORES-IN
the fine-tuned Qwen and Gemma score lower than zero-shot: the outputs are in Bible-style Haryanvi without
punctuation, and Bible vocabulary appears in news sentences (one Qwen output turns "tourists" into "God's
disciples"). Dev loss rose in the third epoch for all three; the selected checkpoint was epoch 1 (Qwen, Llama) or 2
(Gemma). Training took 0.55 / 0.39 / 0.43 hours and peaked at 9.0 / 8.8 / 6.8 GB. Adapter sizes differ by model:
Qwen about 340 MB, Gemma 464 MB, Llama about 390 MB (computed from 97.3 M parameters), so 12 adapters are nearer
4.8 GB than 4 GB.

Bible fine-tuning on all 6,369 pairs, all three models (jobs 46974 to 46976: 4 h 44 min, 4 h 05 min, 3 h 40 min,
every run exit 0; pulled 2026-12-14, 10:45), chrF++ Hindi to Haryanvi / Haryanvi to Hindi:

| Bible test (John, 500) | P2, 1,000 pairs | P2, all pairs | P3: all-pairs model + 3 retrieved verses |
|---|---|---|---|
| Qwen3.5-4B | 54.0 / 61.8 | 61.0 / 68.2 | 29.7 / 29.8 |
| Gemma-3-4B | 55.0 / 60.5 | 60.4 / 65.0 | 35.0 / 48.3 |
| Llama-3.2-3B | 53.6 / 59.7 | 62.1 / 66.5 | 43.7 / 33.7 |

| FLORES-IN (1,012) | Zero-shot | P2, 1,000 pairs | P2, all pairs | P3 |
|---|---|---|---|---|
| Qwen3.5-4B | 37.5 / 45.2 | 34.6 / 44.7 | 29.7 / 42.4 | 12.8 / 15.7 |
| Gemma-3-4B | 35.6 / 45.8 | 28.2 / 39.9 | 26.0 / 37.4 | 17.0 / 25.6 |
| Llama-3.2-3B | 33.6 / 41.3 | 35.4 / 44.9 | 31.9 / 41.8 | 17.9 / 16.3 |

More Bible pairs help on the Bible test set (+5.4 to +8.5) and hurt on FLORES-IN (-2.2 to -4.9); with all pairs,
every model is below its own zero-shot score into Haryanvi. P3 fails for all three: the model was trained without
examples, and when it gets three it writes out Bible verses instead of translating. On FLORES-IN, 135 (Qwen), 180
(Gemma) and 127 (Llama) of 1,012 Hindi to Haryanvi outputs begin with a training verse word for word. Read from
the output files; no further analysis done. P6 and P7 train with examples in the prompt, so they test whether
that fixes it. All-pairs training took 2.72 / 2.15 / 2.35 hours (2.85 to 3.61 with evaluation), peak 9.0 / 8.8 /
6.8 GB; dev loss was lowest after epoch 1 for all three (Qwen 1.263, Gemma 1.783, Llama 1.086).

Queue at 2026-12-14, 10:45: job 46977 (Qwen P6) running since 06:14; 46978 to 46982 (Gemma P6, Llama P6, then P7
for the three models) waiting.

Storage: models and the Python environment stay in the node's `/tmp`. Each fine-tuned run leaves one adapter of
about 340 MB in the account (12 in all, about 4 GB if none were ever pulled; the account was at 29.7 GB). **Run
`bash jobs/sync_from_dgx.sh` on the Mac (university network)**: it copies finished runs, compares SHA-256 on both
sides and deletes the adapter on the DGX. The job stops itself if the account reaches 43 GB or our folder 6 GB.

## Decision recorded 2026-12-12: no STAGE request

The user decided the STAGE email will not be sent (STAGE will not grant it). Nothing is taken from STAGE without
permission: its terms forbid downloading. A fresh search for public Haryanvi subtitle files or scripts (the plan's
stated fallback, Section 5) found none. With a trainable pool of 0 words, the plan's own rule applies: the paper
becomes the **"Hindi leakage and Haryanvi fidelity benchmark plus reranker"** (measurement, challenge set, leakage
metric, a modest fix). The supervisor should confirm this. Phases 4, 5, 8, 9 and 10 (pairs, preferences, SFT, DPO,
ablations) cannot produce real results without a corpus.

## What I need from you (in this order)

1. **Keep the Mac on the university network** (or its VPN) while DGX jobs run. The DGX cannot be reached from a hotspot.
2. **Hugging Face**: accept the Gemma (google/gemma-3-4b-it) and Llama (meta-llama/Llama-3.2-3B-Instruct) licences
   on the website and make a read token. The models download on the DGX, but the licence belongs to your account,
   so the token is still needed. Qwen needs nothing, so it runs first. Vaani (ARTPARK-IISc/Vaani-transcription-part)
   is the same step.
3. **Google Cloud project with Vertex AI enabled**, and its project ID. Needed for every Gemini step (lexicon,
   challenge items, judge, scoring). Without it only chrF++ and BLEU can be reported, not leakage or fidelity.
4. **Supervisor**: (a) confirm the switch to the benchmark paper; (b) say which authentic text the lexicon may be
   built from now that there is no subtitle corpus (candidates: the 45,986 words of folk songs); (c) confirm or
   change the choices listed under "Choices made where the plan is silent".
5. **200 hand labels** in `data/audit/audit_200.csv`.

## Phase table

| # | Phase (plan ref.) | Status | Evidence |
|---|---|---|---|
| 0 | Research plan written; hypotheses, decision rules, prompts fixed | Done | `HarRAT_Student_Research_Plan_FINAL.docx` |
| 0 | Pin model and tokenizer revisions, seed 42 (A.12 step 6, A.10) | Done (revisions pinned 2026-09-23); run registry exists and is empty | `configs/models.yaml`, `registry/runs.csv` |
| 1a | Register sources: STAGE catalogue, one row per production (Section 5) | Done: 23 productions, no subtitle track visible on any public page | `data/inventory/production_inventory.csv`, `scripts/register_catalogue.py` |
| 1b | Confirm permissions, write terms note (Section 5) | Partial: terms note written; STAGE permission email drafted; **the user decided on 2026-12-12 not to send it** | `data/permissions/TERMS_NOTE.md`, `data/permissions/stage_request_DRAFT.md` |
| 1c | Download licensed public sources | Done for 5 of 6 (HinDialect, Global PIQA nonparallel + parallel, Haryanvi TTS, Snow Mountain); **Vaani pending** (gated, needs a Hugging Face login) | `data/DOWNLOAD_LOG.tsv`, `data/raw/MANIFEST.tsv` |
| 1d | Ingest to day-one JSONL with the required fields; SHA-256 manifest; raw files read-only (Section 5, A.1) | Done: 17,358 units | `data/interim/cues.jsonl`, `scripts/ingest.py`, `scripts/test_pipeline.py` |
| 1e | 200-cue hand audit before scaling up (Section 5) | Partial: sample drawn (seed 42) and Claude pre-labels made; **human labels and scoring pending** | `data/audit/audit_200.csv`, `data/audit/audit_200_claude_prelabels.csv`, `scripts/audit.py` |
| 1f | Inventory workbook and word counts | Done, rebuilt today | `data/inventory/HarRAT_inventory.xlsx`, `data/inventory/source_inventory.csv` |
| 1g | Reach the coverage requirement: 250k raw authentic words, 11+ productions | **Not met** (see word table) | `python scripts/ingest.py --count` |
| 2 | Freeze FLORES-IN external set with overlap report (A.9, A.12 step 2) | Done: 1,012 devtest pairs, 0 Hindi unmatched, 0 sentences above 50% overlap; leakage-opportunity count waits on `lexicon_eval.tsv` | `data/external/flores_in/FREEZE_REPORT.json`, `scripts/freeze_flores.py` |
| 3 | Segment cues into research units (A.2) | Code done and run 2026-11-12: 17,314 units from 17,358 cues (9 rejects and 35 repeats dropped). No source on disk has timestamps, so no cue was merged; the merge rule itself is only self-checked | `scripts/segment.py`, `data/interim/units.jsonl` |
| 3 | Lock production splits and cross-split duplicate check (A.3, A.12 step 1) | Code done; **cannot lock: 0 eligible productions, plan needs 11** (the script stops with that message) | `scripts/splits.py` |
| 3 | Lock lexicon halves (A.4, A.12 step 1) | Code done for the frequency-stratified split and lock; **no reviewed lexicon to split** (needs train text + Gemini extraction and two reviews; the plan gives no prompt for these) | `scripts/lexicon.py` |
| 3' | Leakage scorer (Section 3; a released artefact) | Done 2026-10-09, with self-check | `scripts/leakage.py` |
| 3' | Preference-negative validator (A.6; mandatory before review) | Done 2026-10-09, with self-check | `scripts/prefs.py` |
| 4 | 1,200 Gemini seed pairs, Translation LLM tuning, pilot check (A.5, A.12 step 3) | Code done for the seed stage and the five-condition pilot gate; passes with a fake model. **0 pairs built; the Gemini call has never run against the live API.** Tuning-job and Translation LLM calls not written (cannot be checked without credentials). Blocked: no corpus, no credentials | `scripts/pairs.py` |
| 5 | Remaining parallel pairs, 2,000 preferences, 500 challenge items (A.12 step 4) | Code done 2026-12-12 for: remaining pairs with Gemini as drafter (the plan's fallback path; refuses to run until a person records the drafting decision), three of four negative types (hindi_lexical, over_normalised, model_mined) with validator + two reviews + tie-break, the 80 / 10 / 10 split, and leakage-type challenge items. **0 records built.** Not written: morphology negatives and the other four challenge phenomena (the plan gives no rule or prompt; needs someone who knows Haryanvi morphology), Translation LLM drafting | `scripts/pairs.py rest`, `scripts/prefs.py build`, `scripts/prefs.py challenge` |
| 6 | Gemini judge check and memorisation check (Section 8, A.12 step 5) | Code done 2026-12-12, checked with a fake judge (a judge that cannot tell the varieties fails the check). Min-K% Prob is a run mode. **Not run.** Blocked: dev pairs, lexicon, credentials | `scripts/judge.py check`, `mode: mink` in `scripts/run.py` |
| 7 | P0 and P1 for all three models (A.12 step 7) | Code done 2026-12-12 (prompt builder, random examples, greedy decoding, output cache, registry row). **P0 on FLORES-IN run for all three models** (hi to har chrF++ 37.5 / 35.6 / 33.6, below 39.2 for copying the source; see above). Everything else not run. Blocked: test pairs, Gemma and Llama licences | `scripts/run.py`, `scripts/matrix.py` |
| 8 | SFT curve 1k to 10k pairs, three models (A.12 step 8) | Code done 2026-12-12 (QLoRA r 64 / alpha 128 / dropout 0.05, loss on target tokens only, both directions, lowest-dev-loss selection). **Not run** | `scripts/run.py` |
| 9 | P3, P4, P6, P7, P5 and R1 (A.12 step 9) | Code done 2026-12-12 for P3 to P7 (dense / random / BM25 examples with the A.8 exclusions; DPO with a frozen reference and the dev rule). **Not run. R1 (IndicTrans2) not written**: it needs a Hugging Face login to load, its own toolkit, and a decision on which language tag stands in for Haryanvi (it has none) | `scripts/run.py`, `scripts/retrieve.py` |
| 10 | Every ablation (A.12 step 10) | Configs generated for: scale, review arms, k, beta, negative type, example selection, index overlap, context window, LoRA rank (36 configs per model). **Not run.** Not written: split-strictness and back-translation ablations (nothing builds their training files) | `scripts/matrix.py` |
| 11 | Cache outputs; blind scoring sets A, B, C; robustness; error analysis (A.12 step 11) | Code done 2026-12-12 for output caching, chrF++, BLEU, leakage at slack 1 / 2 / 3 and on the other lexicon half, challenge ranking and generation accuracy, paired bootstrap, Wilcoxon, Holm, blind Gemini scoring with tie-break. **Not run.** Not written: COMET, the A.13 robustness suite, the 1,200-output error analysis (no label set in the plan), pref_diag accuracy by negative type | `scripts/score.py`, `scripts/judge.py score A` |
| 12 | Fill paper tables from result files (A.12 step 12) | Code done 2026-12-12: Tables 1 and 2, TBD wherever a result file is missing. Real tables: every cell TBD | `scripts/score.py tables` |

## Words on disk (from `python scripts/ingest.py --count`, re-run 2026-11-12, unchanged since 2026-10-09)

| Bucket | Words | Usable for training? |
|---|---|---|
| Authentic Haryanvi folk songs (HinDialect) | 45,986 | No: plan A.1 keeps songs out of conversational training |
| Authentic Haryanvi, Global PIQA nonparallel + parallel | 8,362 | **No: the dataset card forbids training and seeding synthetic data** (evaluation only) |
| Haryanvi TTS prompts, authorship undocumented | 33,963 | Not as native Haryanvi (original_language = unknown) |
| Haryanvi Bible (Snow Mountain), translated | 202,188 | Not as native Haryanvi (original_language = adapted) |
| Standard Hindi gloss lines inside HinDialect | 1,885 | No (Hindi) |
| **Raw pool: authentic, conversational, trainable** | **0** | Target 250,000 minimum |
| All words on disk | 292,393 | |

## What changed on 2026-12-12

New files: `scripts/retrieve.py`, `run.py`, `matrix.py`, `score.py`, `judge.py`, `dryrun.py`, `requirements.txt`,
and a project environment `.venv/` (transformers 5.27.1, peft 0.22.0, sacrebleu 2.6.0 on top of the Anaconda
Python). `pairs.py` gained `rest`, `prefs.py` gained `build` and `challenge`. All self-checks pass.

**The dry run** (`.venv/bin/python scripts/dryrun.py`, about 3 to 11 minutes, writes only to a temp folder):
a 364-unit toy corpus in 13 fake productions goes through split locking, lexicon halves, 40 seed pairs, the
remaining pairs, 50 preference records, 20 challenge items and the judge check (all with a fake Gemini), then 36
runs on a tiny random model, automatic scoring, blind scoring sets A, B and C, and the tables. 32 runs complete
and 4 fail as they should (two review arms and two negative types have no data), each with a registry row.
Checks inside it: the DPO loss before the first update equals ln 2 (so the reference policy is the right
checkpoint), LoRA lands on all seven projection families, the example pool holds training productions only.
The toy scores are meaningless (the random model outputs nothing useful: chrF++ 0.0).

What the dry run does NOT show: that a real model learns, that 4-bit NF4 loading works, that the LoRA name
pattern matches Qwen, Gemma and Llama, or that any Gemini call works. `scripts/dryrun.py qwen` (toy data through
a real model) exists for that but was **not run**: a 1 GB test model downloaded at about 140 KB/s on this
network and was stopped. The chat-template path was checked on the tiny tokenizer with a hand-set template only.
Run `dryrun.py qwen` on the GPU box before the first real run.

Choices made where the plan is silent (added to the 2026-11-12 list below; supervisor to confirm):

- **Output length cap raised from 128 to 256 new tokens** (2026-12-12, before any real run): a 30-word Devanagari
  sentence can pass 128 tokens. One cap for every set and model. The first run reports how many outputs reach it.
- **Prompt.** The plan fixes only the direction tags. Every prompt is: tag, one instruction line ("Translate the
  Hindi sentence into Haryanvi. Return only the Haryanvi sentence."), the examples, the source. Same for all
  stages and models, wrapped in each model's own chat template.
- **SFT learning rate 2e-4, constant, no warmup; microbatch 4 x 4 accumulation.** The plan gives the DPO rate
  (5e-6) but none for SFT, and no schedule. The "fixed rescue rule" of A.12 step 8 is not defined in the plan.
- **Dense encoder**: intfloat/multilingual-e5-base (MIT), revision pinned in `scripts/run.py`. Examples are
  drawn from training pairs only; the "authentic segments" part of the index (A.8) is not used in prompts.
- **Curve subsets** are prefixes of the locked train file (1k inside 2k inside 4k ...).
- **DPO**: preference accuracy = share of dev records where the chosen response gets the higher summed
  log-probability; four evaluation points in the one epoch; dev chrF++ on the first 200 dev pairs, Hindi into
  Haryanvi. `trl` is not used: the two losses are written out in `run.py` exactly as in Section 6.
- **Scoring rubric** (`scripts/judge.py`): ours. Two calls each score adequacy and fidelity (this matches the
  plan's call counts, 2 per output); a third call settles a dimension that differs by more than one point. The
  plan also says fidelity is judged "without the reference", which one combined call cannot do strictly.
- **Preference review prompt and the over_normalised rewrite prompt** (`scripts/prefs.py`): ours.
- **Min-K% Prob**: k = 20%; "shuffled dev sentences" read as dev sentences with word order shuffled.
- **Sets A and C** take 300 and 100 seeded test inputs (C is a prefix of A); set B takes 300 seeded FLORES-IN
  inputs, not stratified.
- **Remaining pairs**: only the Gemini drafter exists. Using it without the Translation LLM pilot is a plan
  change; `pairs.py rest` refuses until `data/pairs/DRAFTING_DECISION.json` is written by hand.

## What changed on 2026-11-12

1. `scripts/segment.py` (A.2): merges cues into units (gap under 1,200 ms, previous cue not sentence-final,
   under 30 words), stores two units of context each side, drops rejects and repeated recap units. Run on the
   current cues: 17,314 units; 11,371 have 8 to 30 words, 3,612 are shorter, 2,331 are longer (long Bible
   verses and PIQA prompts, which are single lines and cannot be split by this rule).
2. `scripts/splits.py` (A.3): seeded (42) whole-production assignment, test 2 / dev 1 / optional challenge /
   rest train, refuses fewer than 11 productions, refuses to overwrite a locked file, removes eval-side units
   that duplicate a train unit. Run on the current data: stops, 0 eligible productions.
3. `scripts/lexicon.py` (A.4): drops shared, multi-token, duplicate and non-accepted entries, then splits the
   rest into two halves stratified by train-corpus frequency and locks them with hashes.
   `scripts/freeze_flores.py` now fills the FLORES-IN leakage-opportunity count once `lexicon_eval.tsv` exists
   (frozen file hash unchanged: 2959e128…).
4. `scripts/pairs.py` (A.5 steps 1 to 6, Section 4 pilot gate) and the additions to `scripts/prefs.py` (A.6):
   see the phase table.

Choices made where the plan is silent, for the supervisor to confirm before the first real batch:

- **`revise` decisions.** The plan does not say what happens to them. The code never applies a proposed
  revision (nobody reviewed the revised text); anything other than accept + accept or reject + reject goes to
  the tie-break, and only a tie-break accept of the original draft lets the pair in.
- **Automatic-check thresholds** (`pairs.py`): length ratio 0.5 to 2.0, the negation word lists, and names
  checked only when written in Latin script are our values, not the plan's. Check them on the first 100 drafts.
- **Reviewer response schema**: written from the reviewer instructions; `serious_meaning_error` added because
  the pilot gate needs it.
- **Duplicate check**: exact character 5-gram Jaccard at 0.8 instead of the 128-permutation MinHash estimate
  of the same quantity. The second pass (embedding cosine 0.95) is not implemented: no encoder chosen yet.
- **Seed sampling**: plain seeded shuffle of clean train units; stratification by dialect strength and
  register is not implemented (those tags only exist after the first reviews).

## What changed on 2026-10-09

1. **Global PIQA is evaluation-only.** Its card says "we do not allow training of AI systems on Global PIQA,
   or on synthetic data that uses Global PIQA as a seed". The earlier terms note missed this. `scripts/ingest.py`
   now carries an `EVAL_ONLY` set; those sources are excluded from the raw pool in `ingest.py --count` and in
   the inventory. `TERMS_NOTE.md` corrected.
2. **Global PIQA parallel split added** (103 four-way items, 4,158 words, CC-BY-SA 4.0, English originals
   included). Stored in `data/raw/src_globalpiqa_parallel/`, logged, hashed, read-only. Usable for the
   challenge set and external checks only.
3. `scripts/leakage.py` and `scripts/prefs.py` written (pure code from the plan, each with a self-check).
4. `scripts/freeze_flores.py` fixed so it can rewrite its own read-only report; re-run, still 0 overlap.
5. Inventory rebuilt. Note: re-ingesting shifted `cue_index` values in `cues.jsonl` (new source inserted);
   `audit_200.csv` is matched by content, not index, so the sheet stays valid.

## Data-source search results (2026-10-09)

**Global PIQA, more data?** Yes, one more file: the parallel split (103 items). The "unsampled_full" file is
the same 100 nonparallel items. Nothing else in the mrlbenchmarks org has Haryanvi. All of it is
evaluation-only by licence.

**More Haryanvi scripts / text datasets?** No new usable ones. Hugging Face search for haryanvi, bangru,
bgc_deva, haryana returns only: the five we have; transitionGap ASR sets and shivansh012 (no licence, already
excluded); legal PDFs, court judgments and a Hindi farming-helpline CSV (not Haryanvi). Wikimedia Incubator
Wp/bgc has 641 pages but 629 are Shahmukhi (Rangri); the 9 Devanagari pages hold 19 words in total. The
Leipzig CURL project lists zero Haryanvi corpora.

**Haryanvi news?** No Haryanvi-language news exists online in text form. Every "Haryana news" site
(ETV Bharat, Punjab Kesari, Haribhoomi, Dainik Tribune, Amar Ujala, Aaj Tak) writes Standard Hindi.
All India Radio's newsonair text archive lists nine languages, none Haryanvi; AIR Rohtak's Haryanvi
bulletins are audio only. The four papers listed as Haryanvi-language (Hari Desham, Rukka, Jaga Dhari
Times, Pyari Bhana) are print weeklies and monthlies with no website. haryanvio.com is a Bible-promotion
site (Snow Mountain text, already held). Scraping "Haryana news" would add Hindi, which is exactly the
contamination the study measures, so it was not done.

## Blocked on a person (detail; the short list is at the top)

1. ~~Send the STAGE permission email~~ Dropped by the user on 2026-12-12 (see the decision above). Nothing was
   scraped from STAGE: its terms forbid downloading.
2. **Accept the Vaani gate** on Hugging Face (ARTPARK-IISc/Vaani-transcription-part, CC-BY-4.0, auto-approved
   after login), then `huggingface-cli login` here and download `audio/Haryanvi/*.parquet` into
   `data/raw/src_vaani/`; `scripts/ingest.py` already has the reader. Listed at about 0.25 hours of speech, so
   expect a few thousand words, not 250k.
3. **Hand-label `data/audit/audit_200.csv`** (human_quality_flag, severely_garbled_y_n, labeller), then
   `python scripts/audit.py score`.
4. **Supervisor confirmation** of the protected-form list in `scripts/audit.py` (the .docx renders several
   conjuncts as corrupted glyphs; six forms are our reading of them).
5. **Credentials and compute**: a Google Cloud project with Vertex AI (Gemini 3.6 Flash, translation-llm-002
   tuning) The GPU is covered by the DGX account (above); this Mac cannot run QLoRA with bitsandbytes NF4.
6. **Plan inconsistency to settle (A.6)**: worked record P004 is marked "Pass", but under the plan's own
   validator rule 2 (rejected must differ from the Hindi prompt by at least 15% of its length) it is a
   near-copy (distance 4, threshold 4.65). `scripts/prefs.py` follows the written rule; the supervisor should
   either lower the threshold or re-label the example before preference data is built.
7. **Decision**: Section 5 of the plan says that if we cannot reach roughly 5,000 reviewed parallel pairs we
   scale the paper down to a "Hindi leakage and Haryanvi fidelity benchmark plus reranker". With a zero-word
   trainable pool and no STAGE reply, that fallback is the live option unless STAGE grants permission.
   STAGE is now off the table, so this fallback is the live option; the supervisor should confirm it.

## How to run what exists

```
PY=.venv/bin/python                   # project environment (versions in requirements.txt)
$PY scripts/dryrun.py                 # whole chain, phases 3-12, on toy data; touches nothing real
$PY scripts/ingest.py                 # re-ingest data/raw -> data/interim/cues.jsonl, MANIFEST.tsv
$PY scripts/ingest.py --count         # word buckets
$PY scripts/build_inventory.py        # inventory xlsx + csv
$PY scripts/freeze_flores.py          # FLORES-IN freeze + overlap report
$PY scripts/audit.py score            # after hand labels
$PY scripts/leakage.py                # self-check; or: leakage.py lexicon_eval.tsv refs.txt hyps.txt --slack 2
$PY scripts/prefs.py                  # self-check: validator, hindi_lexical negatives, preference split
$PY scripts/segment.py                # Phase 3: cues -> data/interim/units.jsonl (self-check first)
$PY scripts/splits.py                 # Phase 3: propose production splits; add --lock [--challenge N] to write once
$PY scripts/lexicon.py --lock         # Phase 3: data/lexicon/lexicon_reviewed.tsv -> two locked halves
$PY scripts/pairs.py                  # Phase 4: self-check with a fake model
GOOGLE_CLOUD_PROJECT=... $PY scripts/pairs.py seed   # Phase 4: 1,200 seed pairs (needs google-genai + Vertex AI)
GOOGLE_CLOUD_PROJECT=... $PY scripts/pairs.py rest   # Phase 5: remaining pairs -> data/pairs/pairs_{train,dev,test,challenge}.jsonl
GOOGLE_CLOUD_PROJECT=... $PY scripts/prefs.py build [runs/<baseline>/outputs_train.jsonl]   # Phase 5: preferences
GOOGLE_CLOUD_PROJECT=... $PY scripts/prefs.py challenge                                    # Phase 5: challenge items
GOOGLE_CLOUD_PROJECT=... $PY scripts/judge.py check  # Phase 6: judge check -> data/judge/JUDGE_CHECK.json
$PY scripts/matrix.py                 # Phases 7-10: write configs/runs/<model>/*.yaml ONCE, after the choices are confirmed
$PY scripts/dryrun.py qwen            # on the GPU box, before the first real run: toy data through the real model in NF4
while read c; do $PY scripts/run.py "$c" || break; done < configs/runs/ORDER.txt   # GPU box; one registry row per run
$PY scripts/score.py auto             # Phase 11: automatic scores -> results/auto.json
GOOGLE_CLOUD_PROJECT=... $PY scripts/judge.py score A   # then B, C: blind Gemini scoring
$PY scripts/score.py tables           # Phase 12: results/tables.md
(cd scripts && $PY test_pipeline.py)  # ingest + audit self-test
```
