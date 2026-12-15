"""Google Colab runner for the Bible pilot: one run config per call, same code and 4-bit setup as jobs/dgx_run.sh.
Usage (from the repo root, Python environment with requirements.txt): SAVE=<Google Drive folder> python jobs/colab_run.py <config.yaml>
SAVE keeps every finished run with its adapter (P5 starts from the P6 adapter, also in a later session) and
results.tar.gz (finished runs without adapters) to carry back to the Mac. Scores are computed on the Mac
(scripts/score.py auto), where the FLORES outputs of the earlier runs are."""
import hashlib, json, os, shutil, subprocess, sys, tarfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
ROOT = REPO / "pilot_bible"
FLORES = ROOT / "data/external/flores_in/flores_in_bgc_hi_devtest.jsonl"
FLORES_REV = "f8650438298df086750ff4973661bb58a201a5ee"           # data/external/flores_in/FREEZE_REPORT.json
FLORES_SHA = "3ff1dae78eb6327aa1617dc597b19f3a29f69d105ff1a3c9b5f72ce44c25328e"   # of triples(), from the frozen file on the Mac


def triples(pairs):
    return hashlib.sha256(json.dumps([[p["id"], p["hi"], p["bgc"]] for p in pairs], ensure_ascii=False).encode()).hexdigest()


def flores(out=FLORES):
    """FLORES-IN is not in the repo (cited, not redistributed): rebuild the frozen pairs from the pinned release,
    the way scripts/freeze_flores.py did, and stop if they are not the pairs every earlier run was scored on."""
    if out.exists():
        return
    from urllib.request import urlopen
    url = f"https://huggingface.co/datasets/google/IndicGenBench_flores_in/resolve/{FLORES_REV}/flores_en_%s_test.json"
    load = lambda lang: json.load(urlopen(url % lang, timeout=120))["examples"]
    hi = {e["source"]: e["target"] for e in load("hi")}
    pairs = [{"id": f"flores_devtest_{i:04d}", "en": e["source"], "bgc": e["target"], "hi": hi.get(e["source"])}
             for i, e in enumerate(load("bgc"))]
    assert triples(pairs) == FLORES_SHA, f"FLORES rebuild differs from the frozen file: {triples(pairs)}"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in pairs), encoding="utf-8")


def main(cfg):
    save = Path(os.environ["SAVE"])
    flores()
    for done in save.glob("runs/**/DONE"):                        # runs finished in an earlier Colab session
        rel = done.parent.relative_to(save / "runs")
        if not (ROOT / "runs" / rel / "DONE").exists():
            shutil.copytree(done.parent, ROOT / "runs" / rel, dirs_exist_ok=True)
    rid = next(l.split(":", 1)[1].strip() for l in (REPO / cfg).read_text().splitlines() if l.startswith("run_id:"))
    run = ROOT / "runs" / rid
    rc = 0 if (run / "DONE").exists() else subprocess.run(                # run.py refuses (exit 1) a finished run
        [sys.executable, "run.py", str(REPO / cfg)], cwd=REPO / "scripts", env=dict(os.environ, HARRAT_ROOT=str(ROOT))).returncode
    if rc == 0 and (run / "DONE").exists():
        shutil.copytree(run, save / "runs" / rid, dirs_exist_ok=True)
    keep = lambda t: None if "/adapter" in t.name or "/ckpt" in t.name else t
    save.mkdir(parents=True, exist_ok=True)
    with tarfile.open(save / "results.tar.gz", "w:gz") as tar:
        for d in ("runs", "registry"):
            tar.add(ROOT / d, arcname=f"pilot_bible/{d}", filter=keep)
    print(f"RUN {cfg} EXIT {rc}; results in {save / 'results.tar.gz'}")
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
