"""Automatic scores, statistics and the paper tables, from cached outputs only (plan Sections 8 and 9).

    python scripts/score.py            # self-check
    python scripts/score.py auto       # runs/**/outputs_*.jsonl -> results/auto.json
    python scripts/score.py tables     # results/auto.json (+ Gemini scores, run metrics) -> results/tables.md

A cell with no result file behind it is written as TBD, never estimated. No Gemini or Translation LLM row exists.
"""
import hashlib, json, sys
import numpy as np
import sacrebleu
from scipy import stats
from leakage import count, load_lexicon, score as leak_score, tokens
from splits import ROOT

RUNS, RESULTS, LEX = ROOT / "runs", ROOT / "results", ROOT / "data/lexicon"
MODELS, STAGES = ("qwen", "gemma", "llama"), ("P0", "P1", "P2", "P3", "P4", "P5", "P6", "P7")
main_run = lambda model, stage: f"harrat/{model}/{stage}/main/10k/seed42"
blind_id = lambda run_id, item_id, seed=42: hashlib.sha256(f"{seed}|{run_id}|{item_id}".encode()).hexdigest()[:16]


def outputs(run_id, name, direction):
    f = RUNS / run_id / f"outputs_{name}.jsonl"
    if not f.exists() or not (RUNS / run_id / "DONE").exists():
        return None
    return [r for r in map(json.loads, f.open(encoding="utf-8")) if r["direction"] == direction]


def bootstrap(delta, n_items, n=1000, seed=42):
    """Paired item bootstrap (Section 8). `delta(idx)` maps an (n, n_items) index array to n resampled values."""
    v = delta(np.random.default_rng(seed).integers(0, n_items, (n, n_items)))
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def holm(pvals):
    """Holm-adjusted p-values, in the input order."""
    order, m, adj, top = np.argsort(pvals), len(pvals), [0.0] * len(pvals), 0.0
    for rank, i in enumerate(order):
        top = max(top, min(1.0, (m - rank) * pvals[i]))
        adj[i] = top
    return adj


def binom_ci(k, n):
    return tuple(stats.binomtest(k, n).proportion_ci())


def compare(rows_a, rows_b, lexicon=None, slack=2):
    """B minus A on the same items: chrF++ and (with a lexicon) pooled leakage, each with a 95% bootstrap interval."""
    a, b = {r["id"]: r for r in rows_a}, {r["id"]: r for r in rows_b}
    assert a.keys() == b.keys(), "the two runs were not generated on the same ordered set"
    ids = sorted(a)
    # ponytail: the interval is on the mean sentence-level chrF++, not the corpus score (cheap, no re-scoring per
    # resample). Use sacrebleu's own paired bootstrap if a reviewer asks for the corpus-level interval.
    seg = lambda rows: np.array([sacrebleu.sentence_chrf(rows[i]["hyp"], [rows[i]["ref"]], word_order=2).score for i in ids])
    d = seg(b) - seg(a)
    out = {"n": len(ids), "chrf_delta": float(d.mean()), "chrf_ci": bootstrap(lambda ix: d[ix].mean(1), len(ids))}
    if lexicon:
        cnt = lambda rows: np.array([[sum(c.values()) for c in count(rows[i]["ref"], rows[i]["hyp"], lexicon, slack)[:2]]
                                     for i in ids])
        ca, cb = cnt(a), cnt(b)                      # columns: opportunities, leaks
        opp = ca[:, 0]
        if opp.sum():
            la, lb = ca[:, 1].sum() / opp.sum(), cb[:, 1].sum() / opp.sum()
            rate = lambda ix: (cb[:, 1][ix].sum(1) - ca[:, 1][ix].sum(1)) / np.maximum(opp[ix].sum(1), 1)
            out |= {"leak_a": float(la), "leak_b": float(lb), "leak_delta": float(lb - la),
                    "leak_ci": bootstrap(rate, len(ids)), "leak_relative_change": float((lb - la) / la) if la else None}
    return out


def auto():
    """One row per run x set x direction. Failed and empty outputs stay in the counts."""
    lex = {h: load_lexicon(LEX / f"lexicon_{h}.tsv") for h in ("eval", "train") if (LEX / f"lexicon_{h}.tsv").exists()}
    rows = []
    for f in sorted(RUNS.rglob("outputs_*.jsonl")):
        run_id, name = str(f.parent.relative_to(RUNS)), f.stem.removeprefix("outputs_")
        for d in ("hi2har", "har2hi"):
            out = outputs(run_id, name, d)
            if not out:
                continue
            hyps, refs = [r["hyp"] for r in out], [r["ref"] for r in out]
            row = dict(run_id=run_id, set=name, direction=d, n=len(out), empty=sum(not h.strip() for h in hyps),
                       chrf=sacrebleu.corpus_chrf(hyps, [refs], word_order=2).score,
                       bleu=sacrebleu.corpus_bleu(hyps, [refs]).score)
            if d == "hi2har" and "eval" in lex:      # leakage: evaluation half only (A.4); slack 1/2/3 for robustness
                row["leakage"] = {s: {k: v for k, v in leak_score(refs, hyps, lex["eval"], s).items() if k != "per_form"}
                                  for s in (1, 2, 3)}
                if "train" in lex:                   # the other half: forms seen while building negatives (Section 8)
                    row["leakage_train_half"] = {k: v for k, v in leak_score(refs, hyps, lex["train"], 2).items()
                                                 if k != "per_form"}
            if name == "challenge":
                gen = [r["correct_form"] in tokens(r["hyp"]) and not set(r["incorrect_forms"]) & set(tokens(r["hyp"]))
                       for r in out]
                row["challenge"] = dict(rank_acc=sum(r["rank_correct"] for r in out) / len(out), gen_acc=sum(gen) / len(out))
            rows.append(row)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "auto.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{len(rows)} result rows -> {RESULTS / 'auto.json'}")


def gemini_scores(name):
    """{blind_id: record} for scoring set A, B or C (written by scripts/judge.py). Empty if not scored yet."""
    f = RESULTS / "gemini" / f"set_{name}.jsonl"
    return {r["blind_id"]: r for r in map(json.loads, f.open(encoding="utf-8"))} if f.exists() else {}


def tables():
    auto_rows = {(r["run_id"], r["set"], r["direction"]): r for r in json.loads((RESULTS / "auto.json").read_text())}
    lex = load_lexicon(LEX / "lexicon_eval.tsv") if (LEX / "lexicon_eval.tsv").exists() else None
    judged = {"test": gemini_scores("A"), "flores": gemini_scores("B")}
    fmt = lambda x, p=1: "TBD" if x is None else f"{x:.{p}f}"

    def judge(run_id, name, dim):
        """Per-item Gemini scores of one run, keyed by item id; None when the run has not been scored."""
        out = outputs(run_id, name, "hi2har") or []
        got = {r["id"]: judged[name][blind_id(run_id, r["id"])].get(dim) for r in out
               if blind_id(run_id, r["id"]) in judged[name]}
        return {k: v for k, v in got.items() if v is not None} or None

    def judge_delta(a, b, name, dim="fidelity"):
        sa, sb = judge(a, name, dim), judge(b, name, dim)
        if not sa or not sb:
            return "TBD", None
        ids = sorted(sa.keys() & sb.keys())
        d = np.array([sb[i] - sa[i] for i in ids])
        lo, hi = bootstrap(lambda ix: d[ix].mean(1), len(ids))
        p = stats.wilcoxon(d).pvalue if d.any() else 1.0          # Wilcoxon signed-rank on the ordinal scores
        return f"{d.mean():+.2f} [{lo:+.2f}, {hi:+.2f}]", p

    L = ["# HarRAT result tables", "", "Filled by `scripts/score.py tables` from saved run files. TBD = no result file.", "",
         "## Table 1. Main results, Hindi into Haryanvi (in-domain test set)", "",
         "| Model | Stage | chrF++ | Adequacy (mean 1-5) | Fidelity (% rated 4-5) | Leakage, pooled (leaks / opportunities) | Challenge rank / gen. |",
         "|---|---|---|---|---|---|---|"]
    for m in MODELS:
        for s in STAGES:
            rid = main_run(m, s)
            r, ch = auto_rows.get((rid, "test", "hi2har"), {}), auto_rows.get((rid, "challenge", "hi2har"), {}).get("challenge")
            lk, ad, fi = (r.get("leakage") or {}).get("2"), judge(rid, "test", "adequacy"), judge(rid, "test", "fidelity")
            L.append(f"| {m} | {s} | {fmt(r.get('chrf'))} | {fmt(ad and np.mean(list(ad.values())), 2)} | "
                     f"{fmt(fi and 100 * np.mean([v >= 4 for v in fi.values()]))} | "
                     + (f"{lk['L_pooled']:.3f} ({lk['leaks']} / {lk['opportunities']})" if lk and lk["opportunities"] else "TBD")
                     + f" | {fmt(ch and ch['rank_acc'], 3)} / {fmt(ch and ch['gen_acc'], 3)} |")
    L += ["| IndicTrans2 | R1 | TBD | TBD | TBD | TBD | TBD |", "",
          "## Table 2. Within-model effects and external results", "",
          "Fidelity changes are mean Gemini score differences with 95% item-bootstrap intervals. Leakage is the pooled-rate change.", "",
          "| Model | P6 − P7 fidelity | P3 − P2 fidelity | P4 − P2 leakage | P5 − P2 fidelity | FLORES-IN P5 − P2 fidelity | GPU-hours / peak GB |",
          "|---|---|---|---|---|---|---|"]
    family = {}
    for m in MODELS:
        R = lambda s: main_run(m, s)
        a, b = outputs(R("P2"), "test", "hi2har"), outputs(R("P4"), "test", "hi2har")
        c = compare(a, b, lex) if a and b and lex else {}
        leak = (f"{c['leak_delta']:+.3f} [{c['leak_ci'][0]:+.3f}, {c['leak_ci'][1]:+.3f}]" if "leak_delta" in c else "TBD")
        ms = [json.loads(f.read_text()) for f in (RUNS / "harrat" / m).rglob("metrics.json")]
        gpu = [x for x in ms if x.get("device") == "cuda"]
        compute = f"{sum(x['wall_hours'] for x in gpu):.1f} / {max(x['peak_gb'] for x in gpu):.1f}" if gpu else "TBD"
        main_cell, family[m] = judge_delta(R("P2"), R("P5"), "test")
        L.append(f"| {m} | {judge_delta(R('P7'), R('P6'), 'test')[0]} | {judge_delta(R('P2'), R('P3'), 'test')[0]} | {leak} | "
                 f"{main_cell} | {judge_delta(R('P2'), R('P5'), 'flores')[0]} | {compute} |")
    if all(p is not None for p in family.values()):        # Holm over the declared main family: P5 vs P2, three models
        adj = holm(list(family.values()))
        L += ["", "Holm-adjusted Wilcoxon p-values, P5 vs P2 fidelity: " + ", ".join(f"{m} {p:.4f}" for m, p in zip(family, adj))]
    (RESULTS / "tables.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"-> {RESULTS / 'tables.md'}")


def _selfcheck():
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    lo, hi = binom_ci(180, 200)
    assert 0.84 < lo < 0.9 < hi < 0.94
    lex = [("सै", "है"), ("बेरा", "पता")]
    ref = ["तन्नै बेरा सै ना?", "ठीक सै।", "यो के सै?", "मन्नै बेरा कोनी"] * 10
    mk = lambda hyps: [dict(id=f"i{i:02d}", ref=r, hyp=h) for i, (r, h) in enumerate(zip(ref, hyps))]
    a = mk(["तुम्हें पता है ना?", "ठीक है।", "यह क्या है?", "मुझे पता नहीं"] * 10)      # every opportunity leaks
    b = mk(ref)                                                                       # perfect output
    c = compare(a, b, lex)
    assert c["leak_a"] == 1.0 and c["leak_b"] == 0.0 and c["leak_ci"] == (-1.0, -1.0), c
    assert c["chrf_delta"] > 30 and c["chrf_ci"][0] > 0, c
    same = compare(a, a, lex)
    assert same["chrf_delta"] == 0 and same["chrf_ci"] == (0.0, 0.0) and same["leak_delta"] == 0
    assert blind_id("r", "x") == blind_id("r", "x") != blind_id("r2", "x")
    print("ok")


if __name__ == "__main__":
    {"auto": auto, "tables": tables}.get(sys.argv[1] if len(sys.argv) > 1 else "", _selfcheck)()
