"""PILOT, OUTSIDE THE PLAN: preference records for the DPO stages (P4, P5) with no word list and no Gemini.

Plan A.6 wants 2,000 records of four types, each passed by the validator (needs lexicon_train.tsv) and by two
Gemini reviews. None of that exists. This pilot keeps one type only, `model_mined`, the way the plan mines it
(hi2har outputs of a baseline run on training pairs): chosen = the Bible verse in Haryanvi, rejected = what a model
wrote zero-shot for the same Hindi verse. The three models take turns, so all three train on the same records.
NOT validated, NOT reviewed: a "rejected" line may be acceptable Haryanvi. Not a result for the paper.

    python scripts/pilot_prefs.py setup   # Mac: pilot_bible/data/pairs/pairs_mine.jsonl + P0-mine, P4, P5 configs
    python scripts/pilot_prefs.py build   # DGX, after the three mining runs: pilot_bible/data/prefs/pref_*.jsonl
"""
import json, sys
from pathlib import Path
from prefs import normalise, split_prefs

REPO = Path(__file__).resolve().parent.parent
P = REPO / "pilot_bible"
MODELS, N = ("qwen", "gemma", "llama"), 2000             # 2,000 candidates = the plan's total (1,600 / 200 / 200)
RID = "harrat/{m}/{stage}/pilot_bible/{level}/seed42"
jsonl = lambda f: [json.loads(l) for l in f.open(encoding="utf-8")]
dump = lambda f, rows: f.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def setup():
    dump(P / "data/pairs/pairs_mine.jsonl", jsonl(P / "data/pairs/pairs_train.jsonl")[:N])
    # 20 GB GPU slice: DPO scores chosen and rejected together, so half the SFT micro-batch, same effective batch
    for m in MODELS:
        for stage, level, extra in [
                ("P0", "mine", "eval_sets: [mine, test]\nmode: generate\n"),
                ("P4", "all", f"eval_sets: [test, flores]\nmode: dpo\ninit: {RID.format(m=m, stage='P2', level='all')}\n"
                              "batch: {micro: 2, accum: 8, gen: 16}\n"),
                ("P5", "all", f"eval_sets: [test, flores]\nmode: dpo\ninit: {RID.format(m=m, stage='P6', level='all')}\n"
                              "examples: {select: dense, k: 3}\nbatch: {micro: 1, accum: 16, gen: 16}\n")]:
            c = REPO / f"configs/pilot_bible/{m}/{stage}__pilot_bible__{level}.yaml"
            c.write_text(f"run_id: {RID.format(m=m, stage=stage, level=level)}\nmodel: {m}\n{extra}")
    print(f"{N} pairs to mine, 9 configs written")


def build():
    import sacrebleu
    d = P / "data/prefs"
    if (d / "pref_train.jsonl").exists():
        return print("preference files exist already; nothing built")
    hyp = {m: {r["id"].rsplit(":", 1)[0]: r["hyp"] for r in jsonl(
               P / "runs" / RID.format(m=m, stage="P0", level="mine") / "outputs_mine.jsonl") if r["direction"] == "hi2har"}
           for m in MODELS}
    recs = []
    for i, p in enumerate(jsonl(P / "data/pairs/pairs_mine.jsonl")):
        m = MODELS[i % 3]
        rej = hyp[m][p["pair_id"]].strip()
        if rej and normalise(rej) != normalise(p["haryanvi"]):          # an empty or correct output is no negative
            recs.append(dict(pref_id=f"{p['pair_id']}#model_mined", source_pair_id=p["pair_id"], prompt_hindi=p["hindi"],
                             chosen=p["haryanvi"], rejected=rej, type="model_mined", mined_from=m, status="unreviewed"))
    recs = split_prefs(recs)
    d.mkdir(parents=True, exist_ok=True)
    parts = {s: [r for r in recs if r["split"] == f"pref_{s}"] for s in ("train", "dev", "diag")}
    ids = {s: {r["source_pair_id"] for r in rows} for s, rows in parts.items()}
    assert not ids["train"] & ids["dev"] and all(parts.values()), "preference split is broken"
    assert set().union(*ids.values()) <= {p["pair_id"] for p in jsonl(P / "data/pairs/pairs_train.jsonl")}
    for s, rows in parts.items():
        dump(d / f"pref_{s}.jsonl", rows)
    report = dict(note="PILOT: model_mined only, no validator, no review", candidates=N, kept=len(recs),
                  records={s: len(rows) for s, rows in parts.items()},
                  mined_from={m: sum(r["mined_from"] == m for r in recs) for m in MODELS},
                  rejected_is_the_hindi_input=sum(normalise(r["rejected"]) == normalise(r["prompt_hindi"]) for r in recs),
                  chrf_rejected_vs_chosen=round(sacrebleu.corpus_chrf(
                      [r["rejected"] for r in recs], [[r["chosen"] for r in recs]], word_order=2).score, 1))
    (d / "PILOT_REPORT.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    {"setup": setup, "build": build}.get(sys.argv[1] if len(sys.argv) > 1 else "", lambda: sys.exit(__doc__))()
