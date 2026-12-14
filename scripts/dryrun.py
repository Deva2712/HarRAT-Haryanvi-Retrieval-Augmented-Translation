"""End-to-end dry run of phases 3 to 12 on a toy corpus, a tiny random model and a fake Gemini.

    python scripts/dryrun.py          # about three minutes on a laptop; touches nothing under data/, runs/, registry/
    python scripts/dryrun.py qwen     # same toy data through a real model (a configs/models.yaml key or a repo
                                      # name), main stages P0-P7 only; 4-bit NF4 when a CUDA GPU is present.
                                      # Run this on the GPU box before the first real run.

It proves the plumbing only: files flow from units to locked splits, lexicon halves, reviewed pairs, preferences,
challenge items, the judge check, every run config (P0-P7, curve, ablations), cached outputs, automatic scores,
blind scoring and the two paper tables. The numbers it prints mean nothing about Haryanvi.
"""
import csv, json, os, random, sys, tempfile
from pathlib import Path

TOY = Path(tempfile.mkdtemp(prefix="harrat_dryrun_"))
os.environ["HARRAT_ROOT"] = str(TOY)                 # must be set before the project modules are imported
import judge, lexicon, matrix, pairs, prefs, run, score, splits
from leakage import TOKEN, tokens

LEX = [("सै", "है"), ("बेरा", "पता"), ("अर", "और"), ("तन्नै", "तुम्हें"), ("मन्नै", "मुझे"), ("थाम", "तुम"),
       ("म्हारा", "हमारा"), ("कोनी", "नहीं"), ("घणा", "बहुत"), ("छोरा", "लड़का"), ("आपणी", "अपनी"), ("इब", "अब")]
TO_HINDI = dict(LEX)
to_hindi = lambda t: TOKEN.sub(lambda m: TO_HINDI.get(m.group(), m.group()), t)
NOUNS = "खेत गाम बाजार स्कूल घर पेपर ट्रैक्टर भैंस चौपाल सड़क दुकान नहर".split()
TEMPLATES = ["तन्नै बेरा सै के {a} अर {b} घणा दूर सै", "मन्नै आपणी {a} कोनी देखी इब {b} चाल", "थाम इब {a} जाओ अर {b} ल्याओ",
             "म्हारा छोरा {n} बजे {a} जावै सै अर {b} आवै सै", "इब तन्नै {a} का बेरा कोनी के", "यो म्हारा {a} सै अर वो आपणी {b} सै",
             "मन्नै बेरा सै थाम {a} गए अर {b} घणा देख्या", "छोरा {a} कोनी गया अर इब {b} जावैगा"]


def sentence(rng):
    a, b = rng.sample(NOUNS, 2)
    return rng.choice(TEMPLATES).format(a=a, b=b, n=rng.randint(2, 11))


def make_corpus():
    rng, units, seen = random.Random(1), [], set()
    for p in range(1, 14):
        for e in (1, 2):
            ep = []
            while len(ep) < 14:
                t = sentence(rng)
                if t not in seen:
                    seen.add(t); ep.append(t)
            for i, t in enumerate(ep):
                units.append(dict(unit_id=f"prod{p:02d}/ep{e}/{i:05d}", production_id=f"prod{p:02d}", episode_id=f"ep{e}",
                                  start_ms=i * 2000, end_ms=i * 2000 + 1500, text=t, n_cues=1, n_words=len(t.split()),
                                  original_language="haryanvi", content_type="dialogue", quality_flag="clean",
                                  context_before=ep[max(0, i - 2):i], context_after=ep[i + 1:i + 3]))
    write = lambda rel, rows: ((TOY / rel).parent.mkdir(parents=True, exist_ok=True),
                               (TOY / rel).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"))
    write("data/interim/units.jsonl", units)
    fl = [sentence(rng) + " भाई" for _ in range(20)]
    write("data/external/flores_in/flores_in_bgc_hi_devtest.jsonl",
          [dict(id=f"flores_{i:04d}", bgc=t, hi=to_hindi(t)) for i, t in enumerate(fl)])
    (TOY / "data/lexicon").mkdir(parents=True)
    with (TOY / "data/lexicon/lexicon_reviewed.tsv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["haryanvi", "hindi", "confidence", "also_valid_in_haryanvi", "decision", "evidence"])
        w.writerows([h, x, "high", "no", "accept", ""] for h, x in LEX)
        w.writerow(["घरा", "घर", "medium", "yes", "accept", ""])                     # shared form: must be dropped


calls = {"n": 0}


def fake_gemini(prompt, thinking, schema):
    """Drafts by swapping lexicon forms; reviews accept (every 9th says revise, to exercise the tie-break);
    scores fidelity by whether any Haryanvi form is present."""
    calls["n"] += 1
    meta = {"prompt_sha256": pairs.sha(prompt), "thinking_level": thinking, "fake": True}
    if schema is None:
        text = prompt.rstrip().rsplit("Haryanvi: ", 1)[1]
        return (to_hindi(text) if prompt.startswith("Convert") else text.replace("पेपर", "परीक्षा")), meta
    if "decision" in schema["properties"]:
        return json.dumps(dict(decision="revise" if calls["n"] % 9 == 0 else "accept", reason="", phenomena=[],
                               serious_meaning_error=False, dialect_strength=4, dialect_evidence="")), meta
    out = prompt.split("<output>")[1]
    fid = 5 if set(tokens(out)) & set(TO_HINDI) else 2
    return json.dumps(dict(fidelity=fid, adequacy=3, reason="")), meta


def main():
    make_corpus()
    splits.main(lock=True, n_challenge=1)                                            # phase 3
    lexicon.main()
    pairs.N_SEED, pairs.N_GATE = 40, 8                                               # phase 4 (seed stage)
    pairs.TARGETS.update(train=120, dev=24, test=24, challenge=20)
    pairs.run_seed(llm=fake_gemini)
    pairs.DECISION.write_text(json.dumps({"drafter": "gemini", "reason": "dry run"}))
    pairs.run_rest(llm=fake_gemini)                                                  # phase 5
    prefs.TARGETS.update(hindi_lexical=40, over_normalised=10, model_mined=10)
    prefs.build(fake_gemini)
    prefs.build_challenge(fake_gemini)
    judge.run_check(fake_gemini)                                                     # phase 6
    assert json.loads((TOY / "data/judge/JUDGE_CHECK.json").read_text())["PASS"]

    tiny = dict(repo="hf-internal-testing/tiny-random-LlamaForCausalLM", revision="9fb191250dd56d0ba7ec9785a025ed29c03d5998")
    extra = dict(load_4bit=False, device="cpu", encoder="chargram", max_new_tokens=12, sft=dict(lr=1e-3, epochs=2),
                 batch=dict(micro=8, accum=2, gen=32))
    # The three study models all have a chat template; the tiny test model does not. Check that path by hand.
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tiny["repo"], revision=tiny["revision"])
    tok.chat_template = ("{% for m in messages %}<|user|>{{ m['content'] }}{% endfor %}"
                         "{% if add_generation_prompt %}<|assistant|>{% endif %}")
    p_ids, t_ids = run.encode(tok, "<hi2har>\nHindi: ठीक है\nHaryanvi:", "ठीक सै")
    text = tok.decode(p_ids)
    assert text.index("<|user|>") < text.index("hi2har") < text.index("<|assistant|>"), text
    assert t_ids[-1] == tok.eos_token_id and "सै" in tok.decode(t_ids[:-1]) and tok.bos_token_id not in t_ids
    real = sys.argv[1] if len(sys.argv) > 1 else None
    if real:
        import torch, yaml
        known = yaml.safe_load((run.REPO / "configs/models.yaml").read_text())["models"]
        tiny = real if real in known else dict(repo=real, revision=None)
        extra = dict(load_4bit=torch.cuda.is_available(), encoder="chargram", max_new_tokens=48, sft=dict(epochs=2),
                     dpo=dict(lr=5e-5), batch=dict(micro=8, accum=1, gen=32))
    configs = matrix.write({"tiny": tiny}, TOY / "configs/runs", extra)              # phases 7 to 10
    if real:
        for c in [c for c in configs if "__main__" in c.name and "mink" not in c.name]:
            run.main(c)
        score.MODELS = ("tiny",)
        score.auto()
        for r in json.loads((TOY / "results/auto.json").read_text()):
            if r["set"] == "test":
                print(r["run_id"].split("/")[2], r["direction"], f"chrF++ {r['chrf']:.1f}", f"empty {r['empty']}/{r['n']}",
                      "leakage", (r.get("leakage") or {}).get("2", {}).get("L_pooled"))
        for s in ("P2", "P5"):
            print(s, json.dumps(json.loads((TOY / f"runs/harrat/tiny/{s}/main/10k/seed42/metrics.json").read_text()), indent=1)[:1500])
        return print(f"REAL-MODEL DRY RUN DONE ({real}); toy data only, numbers are not results. Files in {TOY}")
    status = {}
    for c in configs:
        rid = run.read_config(c)["run_id"]
        try:
            run.main(c)
            status[rid] = "completed"
        except (Exception, SystemExit) as e:
            status[rid] = f"failed: {str(e)[:90]}"
    failed = {r.split("/", 2)[2]: s for r, s in status.items() if s != "completed"}
    # Expected failures: the two review arms (their training files do not exist) and the DPO runs on morphology
    # and model_mined negatives alone (none are built here). Each must still have a registry row.
    assert set(failed) == {"P2/review/unreviewed/seed42", "P2/review/mix/seed42", "P5/negtype/morphology/seed42",
                           "P5/negtype/model_mined/seed42"}, failed
    assert "no preference records" in failed["P5/negtype/morphology/seed42"]
    reg = list(csv.DictReader((TOY / "registry/runs.csv").open(encoding="utf-8")))
    assert len(reg) == len(configs) and sum(r["status"] == "failed" for r in reg) == 4

    m = lambda stage: json.loads((TOY / f"runs/harrat/tiny/{stage}/main/10k/seed42/metrics.json").read_text())
    p2, p5 = m("P2"), m("P5")
    assert p2["sft"]["train_examples"] == 240 and len(p2["sft"]["history"]) == 2          # 120 pairs, both directions
    assert abs(p5["dpo"]["start"]["loss"] - 0.6931) < 1e-2                                 # policy == reference at step 0
    assert set(p2["lora_modules"]["families"]) == {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
    p6 = run.read_jsonl("runs/harrat/tiny/P6/main/10k/seed42/outputs_test.jsonl")
    assert len(p6) == 48 and {r["direction"] for r in p6} == {"hi2har", "har2hi"}

    score.MODELS = ("tiny",)                                                         # phases 11 and 12
    score.auto()
    for name in "ABC":
        judge.score_set(name, llm=fake_gemini)
    score.tables()
    table = (TOY / "results/tables.md").read_text(encoding="utf-8")
    rows = [l for l in table.splitlines() if l.startswith("| tiny |")]
    assert len(rows) == 9 and not any("TBD" in l for l in rows[:8]), rows              # 8 stages + Table 2 row
    assert "TBD" in rows[8].rsplit("|", 2)[1]                                          # no CUDA here: compute cell stays TBD
    print(table)
    print(f"DRY RUN OK: {len(configs)} run configs ({len(failed)} expected failures), {calls['n']} fake Gemini calls, files in {TOY}")


if __name__ == "__main__":
    main()
