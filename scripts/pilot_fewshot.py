"""PILOT, OUTSIDE THE PLAN: few-shot prompting with FLORES-IN dev sentences as the prompt examples.

Plan A.9 says the FLORES-IN dev split is not used at all. Nothing else on disk can serve as an example pool
(0 trainable pairs), so this pilot uses the 997 dev pairs as prompt examples only. Nothing is trained on them
(the dataset forbids training). Results are kept under ablation "pilot_floresdev" and never enter the paper tables.

    python scripts/pilot_fewshot.py      # writes data/pilot/* and configs/pilot/<model>/*.yaml
"""
import json
from splits import ROOT

D = ROOT / "data/pilot"
load = lambda lang: json.load((D / f"flores_dev/flores_en_{lang}_dev.json").open(encoding="utf-8"))["examples"]
hi = {e["source"]: e["target"] for e in load("hi")}
pool = [dict(pair_id=f"flores_dev_{i:04d}", production_id="flores_dev", episode_id=f"flores_dev_{i:04d}",
             hindi=hi[e["source"]], haryanvi=e["target"]) for i, e in enumerate(load("bgc"))]
test = [json.loads(l) for l in (ROOT / "data/external/flores_in/flores_in_bgc_hi_devtest.jsonl").open(encoding="utf-8")]
assert not {e["source"] for e in load("bgc")} & {t["en"] for t in test}, "dev and devtest share a sentence"
assert not {p["haryanvi"] for p in pool} & {t["bgc"] for t in test}
(D / "pairs_flores_dev.jsonl").write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in pool), encoding="utf-8")
(D / "assignment.json").write_text(json.dumps({"note": "pilot only, not the plan's production split",
                                               "assignment": {"flores_dev": "train"}}))
for m in ("qwen", "gemma", "llama"):
    for stage, how in (("P1", "random"), ("P3", "dense")):
        f = ROOT / f"configs/pilot/{m}/{stage}__pilot_floresdev__flores.yaml"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(f"run_id: harrat/{m}/{stage}/pilot_floresdev/flores/seed42\nmodel: {m}\nmode: generate\n"
                     f"eval_sets: [flores]\ntrain_pairs: data/pilot/pairs_flores_dev.jsonl\nsplits: data/pilot/assignment.json\n"
                     f"examples: {{select: {how}, k: 3}}\n")
print(len(pool), "pool pairs; 6 configs under configs/pilot/")
