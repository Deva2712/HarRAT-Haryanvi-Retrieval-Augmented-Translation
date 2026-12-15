# HarRAT: phase-wise progress

Updated 2026-12-15 (23:45). Every number below comes from a file on disk; the file is named next to it.
Phases follow the research plan (HarRAT_Student_Research_Plan_FINAL.docx), Section 5 and Appendix A.12.

## Where we are

**Phases 0 and 2 are done; none of the others can be completed yet.** Everything that can run without new inputs
has been run. We are still in Phase 1 (data acquisition): the trainable pool is **0 words** against the plan's 250,000-word minimum, and nothing on
disk changed between 2026-10-09 and 2026-12-12 (Vaani gate not accepted, 0 of 200 audit labels, no Hugging Face
or Gemini / Vertex AI credentials). A GPU is now available (DGX, below); the STAGE request was dropped (below). Hugging Face was searched again on
2026-12-12: no new Haryanvi dataset. On 2026-12-14 four named sources were checked (section "Four named sources
checked" below): one is new and worth requesting, the LDC-IL Haryanvi Parallel Text Corpus (5,332 human-translated
sentences, by application only). It is not on disk, so the pool is still 0.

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

**P4 and P5 (DPO)** cannot run the plan's way even as a pilot: preference records need the reviewed word list and
Gemini, and neither exists. On 2026-12-14 a rougher pilot was queued at the user's request (`scripts/pilot_prefs.py`):
one negative type only, `model_mined`. Chosen = the Haryanvi Bible verse; rejected = what a model wrote zero-shot for
the same Hindi verse (2,000 training verses, the three models take turns, empty or correct outputs dropped, then the
plan's 80 / 10 / 10 split). No validator, no review (breaks A.6): a rejected line may be acceptable Haryanvi. P4 starts
from each model's all-pairs P2 adapter, P5 from its P6 adapter; micro-batch 2 x 8 (P4) and 1 x 16 (P5), because DPO
scores two answers per record on a 20 GB GPU slice. The mining run also gives the missing zero-shot score on the
Bible test set. Jobs (resubmitted 2026-12-15): 47148 mining, 47149 to 47151 P4 (the first one builds the records),
47152, 47157 and 47158 P5. **Mining and P4 for Qwen and Gemma ran on 2026-12-15 (results in the queue notes
below); Llama P4 and all P5 not yet.**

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

Queue at 2026-12-14, 17:30: Qwen P6 (job 46977) finished at 15:00, exit 0, 8 h 45 min (7.52 h training, peak
10.9 GB, dev loss lowest after epoch 1: 1.280, 1.281, 1.339). chrF++ Hindi to Haryanvi / Haryanvi to Hindi: Bible
test 61.4 / 66.9, FLORES-IN 27.1 / 42.0 (`pilot_bible/results/auto.json`).
From 15:00 `uv pip` on the compute node timed out on files.pythonhosted.org, while curl, urllib and pip on the same
node answered in 0.1 s (IPv4 fine, IPv6 unreachable; cause on the university network, not confirmed further). The
twelve jobs waiting behind Qwen P6 (46978 to 46982, 47011 to 47017) each failed within a minute at the install step;
no run started, nothing lost. A resubmitted chain (47049 to 47060) sat in the new install retry: 16 failed attempts
in 90 minutes. `jobs/dgx_run.sh` now (a) installs with pip, uv only creates the environment, (b) retries a failed
install every 5 minutes for up to 2 hours, (c) re-runs a run that failed with a network error, up to 6 times,
(d) sets HF_HUB_DISABLE_XET=1. **The pip install has not run on the DGX yet.** Chain resubmitted at 17:23:
47068 Gemma P6, 47069 Llama P6, 47070 to 47072 P7 (Qwen, Gemma, Llama), 47073 mining for the DPO pilot,
47074 to 47076 P4, 47077 to 47079 P5.
**Waiting for a GPU:** cancelling 47049 freed the 20 GB slice we had held since 13 December and a scholar's job
(47066, 12 h limit) took it at once. All four `a100_3g.20gb` slices are now held by scholar jobs; ours is first in
line among student jobs and starts when 47066 ends, at the latest about 05:20 on 15 December.

Queue at 2026-12-15, 11:50: **no run finished overnight; still 19 finished runs.** The GPU came at 05:23, but jobs
47068 (Gemma P6), 47069 (Llama P6) and 47070 (Qwen P7) each failed at the install step after 2 hours of retries
(exit 4), 6 hours of GPU time lost. Two causes:
1. My mistake in the 14 December script change: `python -m ensurepip -q` (ensurepip has no `-q`). It failed the same
   way 24 times per job. Fixed (`>/dev/null`), and the install loop now retries only when the output shows a network
   error; anything else stops at once.
2. The real network fault, measured on dgxa at 11:45: Python 3.13 from uv (OpenSSL 3.5.8) times out in the TLS
   handshake to pypi.org and files.pythonhosted.org with its default key-exchange groups, and connects in under
   0.1 s when limited to X25519 (same Python, same minute; curl with the system OpenSSL 3.0.2 also connects).
   download.pytorch.org, huggingface.co and github.com connected either way. Why this started on 14 December is not
   known. `jobs/dgx_run.sh` now writes an OpenSSL config with `Groups = X25519:P-256:P-384` and exports
   `OPENSSL_CONF`. Whether this also explains the `uv pip` time-outs was not checked.
Job 47071 (Gemma P7) started at 11:24 with the old script. To keep the GPU it was not cancelled: the two fixes were
applied to its own Python copy in node-local scratch (`ensurepip/__init__.py` accepts `-q`; `ssl.py` sets X25519 on
every context). At 11:49 its pip install was downloading (5.2 GB in the environment). The eleven jobs behind it
were cancelled while pending and resubmitted with the fixed script, in a new order so that the short DPO pilot runs
first: 47148 mining, 47149 to 47151 P4 (Qwen, Gemma, Llama), 47152 Qwen P5, 47153 Llama P7, 47154 Qwen P7,
47155 Gemma P6, 47156 Llama P6, 47157 Gemma P5, 47158 Llama P5. Job 47071 passed its install at 11:50
(`torch 2.11.0+cu126 cuda available True`) and is training Gemma P7. The new script's install part was run once on
dgxa in a separate scratch folder at 11:52: exit 0 in 4 min 11 s, GPU visible. **No DPO run has run on the DGX yet.**

**From 2026-12-15, about 12:30, nobody on the project can reach the DGX** (campus network only; the user has left
campus). The queue runs unattended; a failed job cannot be fixed or resubmitted. Because nothing can be pulled to
the Mac, the job guard for `~/harrat` was raised from 6 GB to 9 GB (11 queued adapters, about 4.5 GB, on top of
1.5 GB; the 44 GB account guard is unchanged; account at 31.2 GB of 51.2). The Hugging Face token must stay valid
until the last job ends. Estimate (mine; P7, P4 and P5 have never run): Gemma P7 until about 20:00 on 15 December,
mining and P4 by about 02:00 on 16 December, Qwen P5 about 04:30, everything about 16:00 to 18:00 on 17 December.
Each job change is a point where another user's job can take the GPU slice; that would add up to that job's limit.
A friend on campus can fetch the results (scores and outputs, about 7 MB, adapters left out):
`ssh <account>@<login node> "cd ~/harrat && tar czf results.tar.gz --exclude=adapter pilot_bible registry logs"`
then `scp <account>@<login node>:harrat/results.tar.gz .`

**This Mac (M4 Pro, 24 GB) cannot do the remaining runs.** Ollama runs all three models for translation only
(Llama 3.2 3B is installed; a different 4-bit format, so scores are not comparable with the DGX ones) and cannot
fine-tune. `scripts/run.py` stops on a machine without CUDA when 4-bit is on (plan Section 7). All 14 remaining
runs are fine-tuning runs or feed one, so all of them stay on the DGX, for all three models.

Queue at 2026-12-15, 23:45: **25 finished runs on the Mac, 8 to go.** A friend on campus downloaded the results at
23:38 (archive without adapters, 12 MB); six new runs merged, all exit 0. chrF++ hi→har / har→hi from
`pilot_bible/results/auto.json`:

| Run | Bible test | FLORES-IN | Notes |
|---|---|---|---|
| Zero-shot, Qwen (mining run) | 21.1 / 30.0 | not scored | 2,000 training verses mined, 35 min |
| Zero-shot, Gemma (mining run) | 21.1 / 30.1 | not scored | 29 min |
| Zero-shot, Llama (mining run) | 17.2 / 27.2 | not scored | 38 min |
| Gemma P7 (job 47071) | 59.2 / 64.4 | 27.9 / 38.3 | 6.42 h wall, epoch 1 selected (dev loss 1.792 / 1.798 / 1.920); Gemma P2-all: 60.4 / 65.0 and 26.0 / 37.4 |
| Qwen P4 (job 47149) | 60.8 / 67.7 | 24.2 / 41.1 | 1.93 h wall; Qwen P2-all: 61.0 / 68.2 and 29.7 / 42.4 |
| Gemma P4 (job 47150) | 60.6 / 65.5 | 21.7 / 38.1 | 1.33 h wall; Gemma P2-all: 60.4 / 65.0 and 26.0 / 37.4 |

DPO pilot, first real runs. Preference records (`pilot_bible/data/prefs/PILOT_REPORT.json`): 2,000 kept of 2,000
(none empty, none equal to the reference), 1,600 / 200 / 200; in 580 of them the rejected line is the Hindi input
copied; chrF++ of rejected against chosen 20.1. The starting P2 adapters already prefer the Bible verse on the dev
records (preference accuracy 0.97 Qwen, 0.975 Gemma), so there was little left to learn: 1.0 at the first check
(step 200), which the rule selected for both (dev chrF++ drop 0.69 and 0.81, inside the 1-point limit). Against the
P2 adapter each started from: Bible test within 0.5 points, FLORES-IN hi→har lower by 5.5 (Qwen) and 4.3 (Gemma).
One seed, unreviewed negatives: a pilot observation, not a finding.
Still on the DGX at 23:34: Llama P4 running (47151, started 23:29), then 47152 Qwen P5, 47153 Llama P7,
47154 Qwen P7, 47155 Gemma P6, 47156 Llama P6, 47157 Gemma P5, 47158 Llama P5. Account 32.5 GB of 51.2. Revised
estimate from the measured times (P5 has never run): all done around 14:00 on 17 December.

Colab route, prepared 2026-12-15 23:55 at the user's request (presentation on the morning of 16 December),
**not run yet**: `jobs/colab_run.py` and the notebooks `jobs/colab_A.ipynb` (Gemma P6, Gemma P5, Qwen P7) and
`jobs/colab_B.ipynb` (Llama P6, Llama P5, Llama P7) run the same configs with the same code, pins and 4-bit setup
on a Colab GPU; finished runs go to the user's Google Drive. Checked on the Mac: the FLORES pairs rebuilt from the
pinned release equal the frozen file (1,012 pairs); the runner skips a finished run and packs results without
adapters. Not checked: anything on a Colab GPU (install, speed, memory). These runs duplicate jobs still queued on
the DGX; whichever copy is used must be named with its GPU. The Mac itself was ruled out: Ollama cannot train, the
home link fetched the first base model at 0.5 to 1.7 MB/s, and the speed test was stopped before it produced a number.

Deck rebuilt 2026-12-16 00:12 (`slides/make_deck.py`, 14 slides): new slide 11 with the finished later-stage pilots
(P0, P2, P4, P6, P7 on the Bible test and on FLORES-IN; a dash for runs not finished), slide 4 status line and the
notes of slides 4 and 10 updated. New count from the output files: with examples in the prompt during training,
1 (Qwen P6) and 0 (Gemma P7) of 1,012 FLORES outputs begin with a training verse, against 135 and 180 in P3.
The generator reads the scores from files, so re-running it after a merge fills in further runs. Not rendered:
no LibreOffice on the Mac; file validation passed and text fit was measured with the fonts.
`jobs/sync_from_dgx.sh` keeps a P2 or P6 adapter on the DGX until the P4 or P5 run that starts from it is done,
never overwrites an adapter already on the Mac, and resumes an interrupted copy.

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

## Four named sources checked (2026-12-14)

Asked by the user. Two were already on record, two were not. Nothing was downloaded into the project; only public
catalogue pages, cards, one public sample file and one public terms PDF were read.

| # | Source | Checked before? | What it is | Verdict |
|---|---|---|---|---|
| 1 | LDC-IL Haryanvi Parallel Text Corpus (data.ldcil.org, catalogue LDCIL-409, ISBN 978-81-69099-31-8, listed 2026-09-15) | **No. Missed**: the 2026-10-09 and 2026-12-12 searches did not cover the LDC-IL portal | 5,332 sentences / phrases, 32,885 Haryanvi words, aligned by sentence number with English and 146 Indian mother tongues, Hindi among them. Short everyday sentences taken from grammar books and translated into Haryanvi by named contributors (159 grammatical categories) | **Real and useful, but not obtainable by download.** See below |
| 2 | `shivansh012/haryanvi-dataset` (Hugging Face) | Yes (2026-09-23, `TERMS_NOTE.md`) | Re-read 2026-12-14: 2,491 train + 277 test rows of `input_features` (float arrays) and `labels` (token ids): Whisper training features, no text column, 2.66 GB, **still no licence** | Excluded, unchanged |
| 3 | `mteb/HinDialectClassification` | Yes: on disk since 2026-09-23 as `src_hindialect` | Its Haryanvi part is folk songs: 45,986 words in our count | Already counted in "Words on disk". Songs stay out of conversational training (plan A.1). Could serve later as look-alike-dialect negatives; not needed now |
| 4 | "Regional Dialect Synthesis Pipeline", 5,594 Hindi-Haryanvi pairs (GitHub `SatyamDevX/Group-12-DS-and-AI-Lab-Project`, data at Hugging Face `Satyam-Srivastava/RDS`, Apache-2.0) | **No** (the Hugging Face search by "haryanvi" does not return it: the dataset is named RDS and tagged Hindi) | A student course project. By its own Milestone 2 report: **5,000 pairs were written by Gemini** and 594 come from Google's XOR-QA-IN Haryanvi dev file with the Hindi side made by Google Translate. Its audio is `ankitdhiman/haryanvi-tts`, which we already hold | **Not usable as authentic Haryanvi.** Model-written Haryanvi is the Hindi-contaminated text this study measures; the 594 are a benchmark dev set |

**LDC-IL detail** (the only one that changes anything):
- It is translated text, so under plan A.1 it would be tagged `original_language = adapted`, like the Bible. It does
  **not** count toward the 250,000-word authentic conversational pool, and it is 32,885 words in any case.
- It is still the best Hindi-Haryanvi parallel set found: 5,332 human-made pairs of everyday sentences (the public
  50-sentence sample reads as plain spoken Haryanvi, e.g. "बालक घरा कोण्या" for "बच्चा घर पर नहीं है"). It would
  cover the 1k to 5k points of the fine-tuning curve far better than Bible verses.
- **Access is by application, not download.** Register on the portal as a non-commercial user with an ID, sign the
  7-page undertaking on every page, have it countersigned and sealed by the Head of Department with a forwarding
  letter, and post hard copies to CIIL, Mysuru. Approval takes at least 10 working days after the papers arrive.
  List price Rs 14,790 per language component (Haryanvi and Hindi are two components); the FAQ says some datasets are
  free to research students of recognised Indian institutions, and the portal says to ignore the bill amount on a
  non-commercial request. Whether this corpus is free is not stated: ask before paying.
- **Terms that bind us** (non-commercial undertaking, read 2026-12-14): non-profit research only; no redistribution
  of the data **or of any work derived from it** without LDC-IL's prior permission (clauses 2.xi and 3.i); not to be
  used in any computer application (2.viii); destroy on leaving the institution. So results could be reported in the
  paper, but the text could not go in the GitHub repo and an adapter trained on it could not be released without
  asking LDC-IL.
- **Timing:** 10 working days after posting lands at or after the DGX account's expiry on 2026-12-31. Applying
  only makes sense if the DGX account is extended or another GPU is found.

**By-product:** Google's IndicGenBench (the source of our frozen FLORES-IN test set) also has Haryanvi in XOR-QA-IN
(train / dev / test, licence tag MIT) and CrossSum-IN (train / dev / test, CC-BY-NC-SA 4.0). Both are human
translations from English, small, and made as benchmarks. Not downloaded, not inspected.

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
