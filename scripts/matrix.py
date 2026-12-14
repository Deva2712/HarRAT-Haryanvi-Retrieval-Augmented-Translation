"""Write one YAML config per run, before any run starts (plan A.10, Section 7). Never edit a config afterwards.

    python scripts/matrix.py            # configs/runs/<model>/*.yaml for qwen, gemma, llama + configs/runs/ORDER.txt

Run them in the order of ORDER.txt (a run that starts from a checkpoint comes after the run that makes it):
    while read c; do python scripts/run.py "$c" || break; done < configs/runs/ORDER.txt
Run ID pattern: harrat/model/stage/ablation/level/seed42.
"""
import sys
from pathlib import Path
import yaml

REPO = Path(__file__).resolve().parent.parent
DENSE, RANDOM = dict(select="dense"), dict(select="random")


def runs(model):
    """(stage, ablation, level, settings) for one model. `init` names (stage, ablation, level) of the same model."""
    main = lambda stage: (stage, "main", "10k")
    out = [
        ("mink", "main", "base", dict(mode="mink", eval_sets=[])),
        ("P0", "main", "10k", dict(mode="generate")),
        ("P1", "main", "10k", dict(mode="generate", examples=RANDOM)),
        *[("P2", "scale", f"{n}k", dict(mode="sft", n_pairs=n * 1000)) for n in (1, 2, 4, 8)],
        ("P2", "main", "10k", dict(mode="sft", n_pairs=10000)),
        ("P3", "main", "10k", dict(mode="generate", init=main("P2"), examples=DENSE)),
        ("P4", "main", "10k", dict(mode="dpo", init=main("P2"))),
        ("P6", "main", "10k", dict(mode="sft", examples=DENSE)),
        ("P7", "main", "10k", dict(mode="sft", examples=RANDOM)),
        ("P5", "main", "10k", dict(mode="dpo", init=main("P6"), examples=DENSE)),
        # Data review (H6). The unreviewed and mixed files are not built yet; these runs stop until they exist.
        ("P2", "review", "unreviewed", dict(mode="sft", train_pairs="data/pairs/pairs_train_unreviewed.jsonl")),
        ("P2", "review", "mix", dict(mode="sft", train_pairs="data/pairs/pairs_train_mix.jsonl")),
        # Test-time changes on the P6 checkpoint.
        *[("P6", "k", str(k), dict(mode="generate", init=main("P6"), examples=dict(select="dense", k=k)))
          for k in (0, 1, 5)],
        # DPO changes from the P6 checkpoint (everything else as P5).
        *[("P5", "beta", str(b), dict(mode="dpo", init=main("P6"), examples=DENSE, dpo=dict(beta=b)))
          for b in (0.05, 0.2)],
        *[("P5", "negtype", t, dict(mode="dpo", init=main("P6"), examples=DENSE, dpo=dict(types=t)))
          for t in ("hindi_lexical", "morphology", "over_normalised", "model_mined")],
    ]
    # SFT-side changes: retrain P6 with one factor changed, then DPO on top, so the result is a P5 variant.
    for ablation, level, change in [
            ("selection", "bm25", dict(examples=dict(select="bm25"))),
            ("overlap", "unrestricted", dict(examples=dict(select="dense", restrict_production=False))),
            ("context", "prev2", dict(examples=DENSE, context="prev2")),
            ("context", "both2", dict(examples=DENSE, context="both2")),
            ("rank", "32", dict(examples=DENSE, lora=dict(r=32, alpha=64))),
            ("rank", "128", dict(examples=DENSE, lora=dict(r=128, alpha=256)))]:
        out += [("P6", ablation, level, dict(mode="sft", **change)),
                ("P5", ablation, level, dict(mode="dpo", init=("P6", ablation, level), **change))]
    # Not generated: split strictness and back-translation (their training files do not exist and no script builds
    # them yet), and R1 (IndicTrans2 is not a causal LM; see PROGRESS.md).
    return out


def write(models, out_dir, extra=None):
    """Write the configs for `models` (name -> value for the config's `model` key). Returns paths in run order."""
    paths = []
    for name, spec in models.items():
        for stage, ablation, level, settings in runs(name):
            rid = lambda s: f"harrat/{name}/{s[0]}/{s[1]}/{s[2]}/seed42"
            cfg = {"run_id": rid((stage, ablation, level)), "model": spec, **(extra or {}), **settings}
            if cfg.get("init"):
                cfg["init"] = rid(cfg["init"])
            p = Path(out_dir) / name / f"{stage}__{ablation}__{level}.yaml"
            if p.exists():
                sys.exit(f"{p} exists. Configs are written once and never edited (A.10).")
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
            paths.append(p)
    return paths


if __name__ == "__main__":
    paths = write({m: m for m in ("qwen", "gemma", "llama")}, REPO / "configs/runs")
    (REPO / "configs/runs/ORDER.txt").write_text("".join(f"{p}\n" for p in paths))
    print(f"{len(paths)} configs written under configs/runs/ ({len(paths) // 3} per model)")
