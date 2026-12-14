"""One run = one YAML config (plan Section 7, A.11): P0-P7, the SFT curve, the knob ablations, the Min-K% check.

    python scripts/run.py configs/runs/qwen/P2__main__10k.yaml

mode: generate (P0, P1, P3, test-time ablations) | sft (P2, P6, P7) | dpo (P4, P5) | mink (Section 8).
Every run caches its outputs under runs/<run_id>/ and appends one row to registry/runs.csv, also when it
fails. Scores are computed afterwards, from the cached files only, by scripts/score.py.
Configs come from scripts/matrix.py; a finished run is never re-run.
"""
import csv, datetime, json, math, random, shutil, sys, time
from pathlib import Path
import torch, yaml
import torch.nn.functional as F
from retrieve import embed_chargram, embed_encoder, select
from splits import ROOT

REPO = Path(__file__).resolve().parent.parent
DEFAULTS = dict(
    seed=42, load_4bit=True, device=None, init=None, train_pairs="data/pairs/pairs_train.jsonl", n_pairs=None,
    splits="data/splits/production_assignment.json",
    examples=dict(select="none", k=3, restrict_production=True), context="none",       # context: none | prev2 | both2
    encoder=dict(repo="intfloat/multilingual-e5-base", revision="d128750597153bb5987e10b1c3493a34e5a4502a",
                 prefix="query: "),
    lora=dict(r=64, alpha=128, dropout=0.05),
    sft=dict(lr=2e-4, epochs=3), dpo=dict(beta=0.1, lr=5e-6, evals=4, types="all", dev_chrf_n=200),
    batch=dict(micro=4, accum=4, gen=16), max_len=2048, max_new_tokens=256, eval_sets=["dev", "test", "flores", "challenge"])
# Same attention and MLP projection families on Qwen, Gemma and Llama (Section 7); the vision tower is left alone.
# NOT YET CHECKED on the real checkpoints: read lora_modules in metrics.json after the first GPU run.
LORA_TARGETS = r"^(?!.*vision).*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"
TAG = {"hi2har": "<hi2har>", "har2hi": "<har2hi>"}
NAMES = {"hi2har": ("Hindi", "Haryanvi"), "har2hi": ("Haryanvi", "Hindi")}
SIDE = {"hi2har": ("hindi", "haryanvi"), "har2hi": ("haryanvi", "hindi")}
# The plan fixes the direction tags only. This one instruction line is ours; it is identical for every stage and model.
INSTRUCTION = "Translate the {a} sentence into {b}. Return only the {b} sentence."


def read_config(path):
    cfg = json.loads(json.dumps(DEFAULTS))
    for k, v in yaml.safe_load(Path(path).read_text(encoding="utf-8")).items():
        if isinstance(v, dict) and isinstance(cfg.get(k), dict):
            cfg[k].update(v)
        else:
            cfg[k] = v
    return cfg


def read_jsonl(rel):
    return [json.loads(l) for l in (ROOT / rel).open(encoding="utf-8")]


def eval_pairs(name):
    if name == "flores":
        return [dict(pair_id=r["id"], production_id="flores_in", episode_id=r["id"], hindi=r["hi"], haryanvi=r["bgc"])
                for r in read_jsonl("data/external/flores_in/flores_in_bgc_hi_devtest.jsonl")]
    if name == "challenge":
        return read_jsonl("data/challenge/challenge.jsonl")
    return read_jsonl(f"data/pairs/pairs_{name}.jsonl")


def prompt(direction, pair, examples, context="none"):
    (a, b), (s, t) = NAMES[direction], SIDE[direction]
    lines = [TAG[direction], INSTRUCTION.format(a=a, b=b), ""]
    for e in examples:
        lines += [f"{a}: {e[s]}", f"{b}: {e[t]}", ""]
    if context != "none" and pair.get("context_before"):          # no context available -> no line (A.13)
        lines.append("Previous turns: " + " | ".join(pair["context_before"]))
    if context == "both2" and pair.get("context_after"):
        lines.append("Next turns: " + " | ".join(pair["context_after"]))
    return "\n".join(lines + [f"{a}: {pair[s]}", f"{b}:"])


def items(pairs, pool, cfg, embed, directions=("hi2har", "har2hi")):
    ex, out = cfg["examples"], []
    for d in directions:
        s, t = SIDE[d]
        shots = select(pairs, pool, s, ex["select"], ex["k"], ex["restrict_production"], cfg["seed"], embed)
        out += [dict(id=f"{p['pair_id']}:{d}", direction=d, src=p[s], ref=p[t], prompt=prompt(d, p, e, cfg["context"]))
                for p, e in zip(pairs, shots)]
    return out


def encode(tok, prompt_text, target=None, max_len=2048):
    """Prompt ids, or (prompt ids, target ids + EOS). Uses the model's own chat template when it has one."""
    if tok.chat_template:
        text = tok.apply_chat_template([{"role": "user", "content": prompt_text}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)   # no thinking block (Qwen)
        p = tok(text, add_special_tokens=False).input_ids
    else:
        p = tok(prompt_text + "\n").input_ids
    if target is None:
        return p[-max_len:]
    t = tok(target, add_special_tokens=False).input_ids[:max_len // 2] + [tok.eos_token_id]
    return p[-(max_len - len(t)):], t


def collate(seqs, pad, dev):
    """Right-padded batch; labels are -100 on prompt and padding, so only target tokens are scored (Section 6)."""
    n = max(len(p) + len(t) for p, t in seqs)
    ids = torch.full((len(seqs), n), pad)
    lab, att = torch.full((len(seqs), n), -100), torch.zeros((len(seqs), n), dtype=torch.long)
    for i, (p, t) in enumerate(seqs):
        ids[i, :len(p) + len(t)] = torch.tensor(p + t)
        lab[i, len(p):len(p) + len(t)] = torch.tensor(t)
        att[i, :len(p) + len(t)] = 1
    return ids.to(dev), att.to(dev), lab.to(dev)


def seq_logp(model, ids, att, lab):
    """Sum of target-token log-probabilities per sequence, and the target-token counts."""
    tgt = lab[:, 1:]
    mask = tgt != -100                     # score target positions only: prompts with examples are mostly prompt
    tok_lp = -F.cross_entropy(model(input_ids=ids, attention_mask=att).logits[:, :-1][mask].float(), tgt[mask],
                              reduction="none")
    rows = mask.nonzero()[:, 0]
    return torch.zeros(len(ids), device=ids.device).index_add(0, rows, tok_lp), mask.sum(-1)


@torch.no_grad()
def generate(model, tok, prompts, cfg, dev):
    """Greedy decoding, first line of the answer. Empty outputs are kept as empty strings (A.14)."""
    pad, out = _pad(tok), []
    for i in range(0, len(prompts), cfg["batch"]["gen"]):
        enc = [encode(tok, p, max_len=cfg["max_len"]) for p in prompts[i:i + cfg["batch"]["gen"]]]
        n = max(map(len, enc))
        ids = torch.tensor([[pad] * (n - len(e)) + e for e in enc], device=dev)          # left padding
        att = torch.tensor([[0] * (n - len(e)) + [1] * len(e) for e in enc], device=dev)
        gen = model.generate(input_ids=ids, attention_mask=att, max_new_tokens=cfg["max_new_tokens"],
                             do_sample=False, pad_token_id=pad)
        out += [(tok.decode(g[n:], skip_special_tokens=True).strip().splitlines() or [""])[0] for g in gen]
    return out


def _pad(tok):
    return tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id


def load(cfg):
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    m = cfg["model"]
    spec = m if isinstance(m, dict) else yaml.safe_load((REPO / "configs/models.yaml").read_text())["models"][m]
    cuda = torch.cuda.is_available()
    if cfg["load_4bit"] and not cuda:
        sys.exit("STOP: 4-bit NF4 needs a CUDA GPU (plan Section 7: never touch precision). Run this on the GPU box.")
    dev = cfg["device"] or ("cuda" if cuda else "mps" if torch.backends.mps.is_available() else "cpu")
    kw = dict(revision=spec.get("revision"))
    if cfg["load_4bit"]:
        kw |= dict(device_map={"": 0}, quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16))
    tok = AutoTokenizer.from_pretrained(spec["repo"], revision=spec.get("revision"))
    model = AutoModelForCausalLM.from_pretrained(spec["repo"], **kw)
    return tok, (model if cfg["load_4bit"] else model.to(dev)).eval(), spec, dev


def attach(model, cfg, init_dir, trainable):
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    if cfg["load_4bit"] and trainable:
        model = prepare_model_for_kbit_training(model)
    if init_dir:
        return PeftModel.from_pretrained(model, str(init_dir), is_trainable=trainable)
    L = cfg["lora"]
    return get_peft_model(model, LoraConfig(r=L["r"], lora_alpha=L["alpha"], lora_dropout=L["dropout"],
                                            target_modules=LORA_TARGETS, task_type="CAUSAL_LM"))


def fit(model, batches, loss_fn, lr, accum, eval_at, evaluate, out):
    """Train over `batches` in order; at each step in `eval_at` evaluate and save the adapter as ckpt<i>."""
    # ponytail: constant learning rate, no warmup, no mid-run resume. The plan sets no schedule; add warmup or
    # resume only if a real run shows it is needed, and then for all three models at once.
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    hist = []
    model.train()
    for i, b in enumerate(batches, 1):
        (loss_fn(b) / accum).backward()
        if i % accum == 0 or i == len(batches):
            opt.step(); opt.zero_grad()
        if i in eval_at:
            model.eval()
            with torch.no_grad():
                hist.append({"step": i, **evaluate()})
            model.save_pretrained(str(out / f"ckpt{len(hist) - 1}"))
            model.train()
    model.eval()
    return hist


def keep(model, out, best, n):
    """Make checkpoint `best` the run's adapter (on disk and in memory); delete the others."""
    from peft import load_peft_weights, set_peft_model_state_dict
    if best != n - 1:
        set_peft_model_state_dict(model, load_peft_weights(str(out / f"ckpt{best}")))
    (out / f"ckpt{best}").rename(out / "adapter")
    for i in range(n):
        shutil.rmtree(out / f"ckpt{i}", ignore_errors=True)


def sft(model, tok, cfg, pool, embed, out, dev):
    """Plain or retrieval-trained SFT, both directions, select on lowest dev loss (Section 3)."""
    enc = lambda its: [encode(tok, x["prompt"], x["ref"], cfg["max_len"]) for x in its]
    tr = enc(items(pool[:cfg["n_pairs"]], pool, cfg, embed))
    dv = enc(items(eval_pairs("dev"), pool, cfg, embed))
    bs, rng, batches = cfg["batch"]["micro"], random.Random(cfg["seed"]), []
    for _ in range(cfg["sft"]["epochs"]):                 # seeded order: the same for every model (A.14)
        order = rng.sample(range(len(tr)), len(tr))
        batches += [[tr[j] for j in order[i:i + bs]] for i in range(0, len(tr), bs)]
    per_epoch = math.ceil(len(tr) / bs)

    def nll(b):
        lp, n = seq_logp(model, *collate(b, _pad(tok), dev))
        return -lp.sum(), n.sum()

    def dev_loss():
        tot = [nll(dv[i:i + bs]) for i in range(0, len(dv), bs)]
        return {"dev_loss": (sum(a for a, _ in tot) / sum(n for _, n in tot)).item()}

    def loss(b):
        total, n = nll(b)
        return total / n

    hist = fit(model, batches, loss, cfg["sft"]["lr"], cfg["batch"]["accum"],
               {per_epoch * (e + 1) for e in range(cfg["sft"]["epochs"])}, dev_loss, out)
    best = min(range(len(hist)), key=lambda i: hist[i]["dev_loss"])
    keep(model, out, best, len(hist))
    return dict(history=hist, selected=best, rule="lowest dev loss", train_examples=len(tr),
                train_prompt_tokens=sum(len(p) for p, _ in tr), train_target_tokens=sum(len(t) for _, t in tr))


def dpo(model, tok, cfg, pool, embed, out, dev):
    """DPO from the init checkpoint; a frozen copy of it is the reference policy (Section 6).

    The reference never changes, so its log-probabilities are computed once, before the first update.
    Selection: best dev preference accuracy among checkpoints whose dev chrF++ fell by at most 1 point.
    """
    import sacrebleu
    c, ex, by_id = cfg["dpo"], cfg["examples"], {p["pair_id"]: p for p in pool}

    def records(split, types):
        rows = [r for r in read_jsonl(f"data/prefs/pref_{split}.jsonl") if types in ("all", r["type"])]
        src = [by_id[r["source_pair_id"]] for r in rows]     # same retrieved examples as in P6 training
        shots = select(src, pool, "hindi", ex["select"], ex["k"], ex["restrict_production"], cfg["seed"], embed)
        ps = [prompt("hi2har", p, e, cfg["context"]) for p, e in zip(src, shots)]
        return [(encode(tok, q, r["chosen"], cfg["max_len"]), encode(tok, q, r["rejected"], cfg["max_len"]))
                for q, r in zip(ps, rows)]

    def logps(b):
        lp, _ = seq_logp(model, *collate([s for pair in b for s in pair], _pad(tok), dev))
        return lp[0::2], lp[1::2]

    train, devp, bs = records("train", c["types"]), records("dev", "all"), cfg["batch"]["micro"]
    if not train or not devp:
        raise RuntimeError(f"DPO: no preference records (pref_train type={c['types']}: {len(train)}, pref_dev: {len(devp)})")
    random.Random(cfg["seed"]).shuffle(train)
    chunks = [train[i:i + bs] for i in range(0, len(train), bs)]
    model.eval()                                             # no LoRA dropout while scoring the reference
    with torch.no_grad():
        batches = [(b, logps(b)) for b in chunks]            # (records, reference log-probs)
    dev_items = items(eval_pairs("dev")[:c["dev_chrf_n"]], pool, cfg, embed, ("hi2har",))

    def loss(batch):
        b, (rc, rr) = batch
        pc, pr = logps(b)
        return -F.logsigmoid(c["beta"] * ((pc - rc) - (pr - rr))).mean()

    def evaluate():
        wins = sum((lambda pc, pr: (pc > pr).sum().item())(*logps(devp[i:i + bs])) for i in range(0, len(devp), bs))
        hyps = generate(model, tok, [x["prompt"] for x in dev_items], cfg, dev)
        return {"pref_acc": wins / len(devp),
                "dev_chrf": sacrebleu.corpus_chrf(hyps, [[x["ref"] for x in dev_items]], word_order=2).score}

    with torch.no_grad():
        start = evaluate()
        # Before any update the policy IS the reference, so the loss must be ln 2. Anything else means the
        # reference log-probabilities do not belong to this checkpoint.
        if batches:
            start["loss"] = loss(batches[0]).item()
            assert abs(start["loss"] - math.log(2)) < 1e-2, start
    n = len(batches)
    hist = fit(model, batches, loss, c["lr"], cfg["batch"]["accum"],
               {math.ceil(n * (i + 1) / c["evals"]) for i in range(c["evals"])}, evaluate, out)
    info = dict(start=start, history=hist, pref_train=len(train), pref_dev=len(devp),
                rule="best dev preference accuracy with dev chrF++ drop <= 1 point")
    ok = [i for i, h in enumerate(hist) if h["dev_chrf"] >= start["dev_chrf"] - 1]
    if not ok:
        (out / "dpo_history.json").write_text(json.dumps(info, indent=1))
        raise RuntimeError("DPO: no checkpoint kept dev chrF++ within 1 point of the start; run reported as failed")
    best = max(ok, key=lambda i: hist[i]["pref_acc"])
    keep(model, out, best, len(hist))
    return {**info, "selected": best}


@torch.no_grad()
def mink(model, tok, cfg, dev, k=0.2, n=500):
    """Min-K% Prob (Section 8): mean of the lowest 20% token log-probabilities, on three sets of up to 500."""
    from scipy.stats import mannwhitneyu
    rng = random.Random(cfg["seed"])
    take = lambda texts: rng.sample(texts, min(n, len(texts)))
    shuffled = lambda t: " ".join(rng.sample(t.split(), len(t.split())))
    sets = {"test_segments": take([p["haryanvi"] for p in eval_pairs("test")]),
            "flores_in": take([p["haryanvi"] for p in eval_pairs("flores")]),
            # Our reading of "500 shuffled dev sentences": word order shuffled, so nothing can be memorised.
            "shuffled_dev": [shuffled(t) for t in take([p["haryanvi"] for p in eval_pairs("dev")])]}
    score = {}
    for name, texts in sets.items():
        vals = []
        for t in texts:
            ids = torch.tensor([tok(t).input_ids[:cfg["max_len"]]], device=dev)
            if ids.shape[1] < 2:
                continue
            lp = -F.cross_entropy(model(input_ids=ids).logits[0, :-1].float(), ids[0, 1:], reduction="none")
            vals.append(lp.sort().values[:max(1, int(k * len(lp)))].mean().item())
        score[name] = vals
    auc = lambda a, b: mannwhitneyu(a, b).statistic / (len(a) * len(b))
    return {"k": k, "n": {s: len(v) for s, v in score.items()}, "mean": {s: sum(v) / len(v) for s, v in score.items()},
            "auroc_vs_shuffled_dev": {s: auc(score[s], score["shuffled_dev"]) for s in ("test_segments", "flores_in")}}


def execute(cfg, out, path):
    torch.manual_seed(cfg["seed"])
    shutil.copy(path, out / "config.yaml")
    mode, ex, t0 = cfg["mode"], cfg["examples"], time.time()
    tok, model, spec, dev = load(cfg)
    metrics = dict(mode=mode, device=dev, load_4bit=cfg["load_4bit"], model=spec)
    if mode == "mink":
        metrics["mink"] = mink(model, tok, cfg, dev)
        return (out / "metrics.json").write_text(json.dumps(metrics, indent=1))
    pool = read_jsonl(cfg["train_pairs"]) if mode != "generate" or ex["select"] != "none" else []
    if pool:        # A.8: the index holds training productions only; the check is saved with the run
        asg = json.loads((ROOT / cfg["splits"]).read_text())["assignment"]
        bad = sorted({p["production_id"] for p in pool if asg.get(p["production_id"]) != "train"})
        assert not bad, f"non-training productions in the example pool: {bad}"
        metrics["index_check"] = f"{len(pool)} pool pairs, all from training productions"
    embed = None
    if ex["select"] == "dense" and ex["k"]:
        e = cfg["encoder"]
        embed = embed_chargram if e == "chargram" else embed_encoder(e["repo"], e["revision"], e.get("prefix", ""))
    init = cfg["init"] and ROOT / "runs" / cfg["init"] / "adapter"
    if mode != "generate" or init:
        model = attach(model, cfg, init, trainable=mode != "generate")
        mods = [n for n, _ in model.named_modules() if n.endswith("lora_A")]
        metrics["lora_modules"] = dict(count=len(mods), families=sorted({n.split(".")[-2] for n in mods}),
                                       trainable_params=sum(p.numel() for p in model.parameters() if p.requires_grad))
    if mode in ("sft", "dpo"):
        metrics[mode] = (sft if mode == "sft" else dpo)(model, tok, cfg, pool, embed, out, dev)
        metrics["train_hours"] = (time.time() - t0) / 3600
    for name in cfg["eval_sets"]:                          # cache every output before any scoring (A.14)
        pairs = eval_pairs(name)
        its = items(pairs, pool, cfg, embed, ("hi2har",) if name == "challenge" else ("hi2har", "har2hi"))
        hyps = generate(model, tok, [x["prompt"] for x in its], cfg, dev)
        rows = [{k: x[k] for k in ("id", "direction", "src", "ref")} | {"hyp": h} for x, h in zip(its, hyps)]
        if name == "challenge":                            # ranking: correct form must outscore every incorrect one
            for row, x, p in zip(rows, its, pairs):
                seqs = [encode(tok, x["prompt"], c, cfg["max_len"]) for c in [p["haryanvi"]] + p["incorrect"]]
                lp, _ = seq_logp(model, *collate(seqs, _pad(tok), dev))
                row |= dict(phenomenon=p["phenomenon"], correct_form=p["correct_form"],
                            incorrect_forms=p["incorrect_forms"], rank_correct=bool(lp.argmax() == 0))
        (out / f"outputs_{name}.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    metrics |= dict(wall_hours=(time.time() - t0) / 3600,
                    peak_gb=torch.cuda.max_memory_allocated() / 2 ** 30 if dev == "cuda" else None)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1))


def main(path):
    cfg = read_config(path)
    out = ROOT / "runs" / cfg["run_id"]
    if (out / "DONE").exists():
        sys.exit(f"{cfg['run_id']} is complete. A finished run is never re-run; make a new config for a new run.")
    out.mkdir(parents=True, exist_ok=True)
    now = lambda: datetime.datetime.now().isoformat(timespec="seconds")
    started, status, note = now(), "failed", ""
    try:
        with torch.no_grad() if cfg["mode"] in ("generate", "mink") else torch.enable_grad():
            execute(cfg, out, path)
        (out / "DONE").touch()
        status = "completed"
    except BaseException as e:
        note = repr(e)[:300]
        raise
    finally:                                               # every run keeps a registry row, failed ones included
        reg = ROOT / "registry/runs.csv"
        reg.parent.mkdir(parents=True, exist_ok=True)
        cols = ["run_id", "model", "stage", "ablation", "level", "seed", "model_revision", "config_path", "status",
                "started_at", "ended_at", "output_path", "notes"]
        new = not reg.exists()
        _, model, stage, ablation, level, _ = cfg["run_id"].split("/")
        m = cfg["model"]
        rev = m.get("revision") if isinstance(m, dict) else yaml.safe_load(
            (REPO / "configs/models.yaml").read_text())["models"][m]["revision"]
        with reg.open("a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if new:
                w.writerow(cols)
            w.writerow([cfg["run_id"], model, stage, ablation, level, cfg["seed"], rev, str(path), status, started,
                        now(), str(out), note])
    print(f"{status}: {cfg['run_id']}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
