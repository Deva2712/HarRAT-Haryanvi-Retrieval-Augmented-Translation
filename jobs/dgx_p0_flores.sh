#!/bin/bash
# DGX job: check the GPU path on toy data (dryrun.py qwen), then the first real run (Qwen P0 on FLORES-IN).
# The account is shared and has a hard 50 GB limit. Everything heavy (Python packages, model weights, toy
# checkpoints) lives in node-local /tmp and is deleted when the job ends; only logs and outputs (a few MB) stay in ~/harrat.
#SBATCH -J harrat-p0
#SBATCH -p gpu_student
#SBATCH --gres=gpu:a100_3g.20gb:1
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 04:00:00
#SBATCH -o /dgxa_home/DGX_USER/harrat/logs/%x-%j.log
set -u
H=$HOME/harrat
SCR=/tmp/harrat_${USER}_${SLURM_JOB_ID}
mkdir -p "$SCR/tmp"; trap 'rm -rf "$SCR"' EXIT
export UV_CACHE_DIR=$SCR/uv UV_PYTHON_INSTALL_DIR=$SCR/py HF_HOME=$SCR/hf TMPDIR=$SCR/tmp XDG_CACHE_HOME=$SCR/xdg \
       TRITON_CACHE_DIR=$SCR/triton PYTHONDONTWRITEBYTECODE=1 HF_HUB_DISABLE_TELEMETRY=1
# Quota guard: stop if the whole account is at 45 GB or our folder passes 1 GB.
guard() { local t o; t=$(du -s --block-size=1M "$HOME" | cut -f1); o=$(du -s --block-size=1M "$H" | cut -f1)
          echo "QUOTA: account ${t} MB of 51200, harrat ${o} MB"; [ "$t" -lt 46080 ] && [ "$o" -lt 1024 ]; }
guard || { echo "STOP: quota guard"; exit 3; }
UV=$HOME/.local/bin/uv; PY=$SCR/venv/bin/python
$UV venv -q --python 3.13 "$SCR/venv" && $UV pip install -q --python $PY -r $H/requirements.txt || { echo "STOP: install failed"; exit 4; }
cuda() { $PY -c "import torch,sys; print('torch', torch.__version__, 'cuda build', torch.version.cuda, 'available', torch.cuda.is_available()); sys.exit(not torch.cuda.is_available())"; }
# Driver here is 550 (CUDA 12.4). If the default wheel is built for a newer CUDA major, fall back to the cu126 build.
cuda || { $UV pip install -q --python $PY --reinstall torch==2.11.0 --index-url https://download.pytorch.org/whl/cu126 && cuda; } \
     || { echo "STOP: no CUDA-capable torch 2.11.0 for this driver"; exit 5; }
$UV pip freeze --python $PY > $H/logs/freeze-$SLURM_JOB_ID.txt
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1
cd $H/scripts
echo "== dryrun qwen $(date +%T)"; $PY dryrun.py qwen; echo "DRYRUN EXIT $?"
echo "== P0 flores $(date +%T)"; $PY run.py $H/configs/external/qwen/P0__external__flores.yaml; echo "P0 EXIT $?"
$PY score.py auto
$PY - <<'PYEOF'
import json, yaml
from pathlib import Path
from transformers import AutoTokenizer
H = Path.home() / "harrat"
m = yaml.safe_load((H / "configs/models.yaml").read_text())["models"]["qwen"]
tok = AutoTokenizer.from_pretrained(m["repo"], revision=m["revision"])
f = H / "runs/harrat/qwen/P0/external/flores/seed42/outputs_flores.jsonl"
if f.exists():
    rows = [json.loads(l) for l in f.open(encoding="utf-8")]
    n = lambda t: len(tok(t, add_special_tokens=False).input_ids)
    for d in ("hi2har", "har2hi"):
        r = [x for x in rows if x["direction"] == d]
        ref, hyp = sorted(n(x["ref"]) for x in r), [n(x["hyp"]) for x in r]
        print(f"TOKENS {d}: n {len(r)}, ref median {ref[len(ref)//2]}, ref max {ref[-1]}, refs over 128: {sum(v > 128 for v in ref)}, "
              f"hyps at cap (>=250): {sum(v >= 250 for v in hyp)}, empty hyps: {sum(not x['hyp'].strip() for x in r)}")
PYEOF
du -sh "$SCR" | sed 's/^/SCRATCH USED (deleted now): /'
guard
echo "JOB END $(date +%T)"
