"""PILOT, OUTSIDE THE PLAN: a stand-in training corpus from Bible verses, so the training stages can run at all.

Plan A.1 keeps the Haryanvi Bible out of training (translated text, biblical register), and the real corpus has
0 trainable pairs. This pilot pairs the Haryanvi New Testament (Snow Mountain, CC-BY-SA 4.0, already on disk) with
the Hindi Indian Revised Version (eBible.org hin2017, (c) Bridge Connectivity Solutions, CC-BY-SA 4.0) by verse number.
Books stand in for productions, chapters for episodes. Everything lives under pilot_bible/ (its own HARRAT_ROOT),
so no file of the real project is touched and no pilot number can reach the paper tables.

    python scripts/pilot_bible.py        # writes pilot_bible/data/* and configs/pilot_bible/<model>/*.yaml
"""
import csv, hashlib, io, json, random, re, shutil, tarfile, zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
P = REPO / "pilot_bible"
CODE = {"MAR": "MRK", "JOH": "JHN", "PHI": "PHP", "JAM": "JAS", "1JO": "1JN", "2JO": "2JN", "3JO": "3JN"}   # eBible -> Snow Mountain
clean = lambda t: " ".join(re.sub(r"\([^)]*\d+:\d+[^)]*\)", " ", t).split())      # drop cross-references like (प्रका. 22:6)

t = tarfile.open(REPO / "data/raw/src_snowmountain/all_verses.tar.gz")
rows = csv.DictReader(io.TextIOWrapper(t.extractfile([m for m in t.getmembers() if m.name.endswith(".csv")][0]), encoding="utf-8"))
har = {r["path"].split("/")[-1][:-4]: clean(r["sentence"]) for r in rows}
hi = {}
for line in io.TextIOWrapper(zipfile.ZipFile(P / "raw/hin2017_vpl.zip").open("hin2017_vpl.txt"), encoding="utf-8"):
    m = re.match(r"(\S+) (\d+):(\d+) (.*)", line.strip())
    if m:
        hi[f"{CODE.get(m[1], m[1])}_{int(m[2]):03d}_{int(m[3]):03d}"] = clean(m[4])
assert {k[:3] for k in har} <= {k[:3] for k in hi}, "a Haryanvi book has no Hindi counterpart"

pairs, dropped = [], 0
for k in sorted(set(har) & set(hi)):
    a, b = len(hi[k].split()), len(har[k].split())
    if a < 3 or b < 3 or not 0.5 <= b / a <= 2.0:       # verse numbering differs between the two editions in places
        dropped += 1
        continue
    book, ch, _ = k.split("_")
    pairs.append(dict(pair_id=f"bible_{k}", production_id=book, episode_id=f"{book}_{ch}", hindi=hi[k], haryanvi=har[k]))

rng = random.Random(42)
# Whole books are held out. Test is John: the other gospels retell each other, so Matthew, Mark or Luke as the test
# book would leave near-copies of test verses in training. Dev is Hebrews (a letter, about 300 verses).
split = {b: {"JHN": "test", "HEB": "dev"}.get(b, "train") for b in sorted({p["production_id"] for p in pairs})}
out = {s: [p for p in pairs if split[p["production_id"]] == s] for s in ("train", "dev", "test")}
rng.shuffle(out["train"])                               # run.py takes the first n_pairs: must not be one book
out["dev"], out["test"] = rng.sample(out["dev"], min(300, len(out["dev"]))), rng.sample(out["test"], 500)
(P / "data/pairs").mkdir(parents=True, exist_ok=True); (P / "data/splits").mkdir(parents=True, exist_ok=True)
(P / "data/external/flores_in").mkdir(parents=True, exist_ok=True)
for s, rows in out.items():
    (P / f"data/pairs/pairs_{s}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
(P / "data/splits/production_assignment.json").write_text(json.dumps({"note": "pilot: Bible books as productions", "assignment": split}, indent=1))
f = "data/external/flores_in/flores_in_bgc_hi_devtest.jsonl"
if not (P / f).exists():
    shutil.copy(REPO / f, P / f)
report = dict(haryanvi_verses=len(har), hindi_verses=len(hi), joined=len(set(har) & set(hi)), dropped_length_filter=dropped,
              pairs={s: len(r) for s, r in out.items()}, books={s: sorted(b for b in split if split[b] == s) for s in out},
              words_train=dict(hindi=sum(len(p["hindi"].split()) for p in out["train"]), haryanvi=sum(len(p["haryanvi"].split()) for p in out["train"])),
              sha256={"hin2017_vpl.zip": hashlib.sha256((P / "raw/hin2017_vpl.zip").read_bytes()).hexdigest()},
              sources="Snow Mountain bgc @ b7847b7 (CC-BY-SA 4.0); eBible.org hin2017 IRV (CC-BY-SA 4.0), fetched 2026-12-13")
(P / "data/BUILD_REPORT.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))
print(json.dumps(report, indent=1, ensure_ascii=False))

# 3 examples make each training prompt about 4 times longer: half the micro-batch, same effective batch of 16
HALF = "batch: {micro: 2, accum: 8, gen: 16}\n"
RID = "harrat/{m}/{stage}/pilot_bible/{level}/seed42"
for m in ("qwen", "gemma", "llama"):
    for stage, level, extra in [
            ("P2", "1k", "mode: sft\nn_pairs: 1000\n"),
            ("P2", "all", "mode: sft\n"),
            ("P3", "all", f"mode: generate\ninit: {RID.format(m=m, stage='P2', level='all')}\nexamples: {{select: dense, k: 3}}\n"),
            ("P7", "all", "mode: sft\nexamples: {select: random, k: 3}\n" + HALF),
            ("P6", "all", "mode: sft\nexamples: {select: dense, k: 3}\n" + HALF)]:
        c = REPO / f"configs/pilot_bible/{m}/{stage}__pilot_bible__{level}.yaml"
        c.parent.mkdir(parents=True, exist_ok=True)
        c.write_text(f"run_id: {RID.format(m=m, stage=stage, level=level)}\nmodel: {m}\neval_sets: [test, flores]\n{extra}")
