#!/bin/bash
# DGX job: every config under configs/$1/<model>/ for the models named after it (e.g. pilot qwen gemma llama).
# HF_TOKEN comes from the submitting shell's environment and is never written to disk here.
# Heavy files live in node-local /tmp and are deleted at job end (shared account, hard 50 GB limit).
#SBATCH -J harrat-run
#SBATCH -p gpu_student
#SBATCH --gres=gpu:a100_3g.20gb:1
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 05:00:00
#SBATCH -o /dgxa_home/DGX_USER/harrat/logs/%x-%j.log
set -u
H=$HOME/harrat
SCR=/tmp/harrat_${USER}_${SLURM_JOB_ID}
mkdir -p "$SCR/tmp"; trap 'rm -rf "$SCR"' EXIT
export UV_CACHE_DIR=$SCR/uv UV_PYTHON_INSTALL_DIR=$SCR/py HF_HOME=$SCR/hf TMPDIR=$SCR/tmp XDG_CACHE_HOME=$SCR/xdg \
       TRITON_CACHE_DIR=$SCR/triton PYTHONDONTWRITEBYTECODE=1 HF_HUB_DISABLE_TELEMETRY=1
guard() { local t o; t=$(du -s --block-size=1M "$HOME" | cut -f1); o=$(du -s --block-size=1M "$H" | cut -f1)
          echo "QUOTA: account ${t} MB of 51200, harrat ${o} MB"; [ "$t" -lt 46080 ] && [ "$o" -lt 1024 ]; }
guard || { echo "STOP: quota guard"; exit 3; }
UV=$HOME/.local/bin/uv; PY=$SCR/venv/bin/python
# The DGX driver is 550 (CUDA 12.4): the default torch 2.11.0 wheel (CUDA 13.0) does not work, the cu126 build does.
$UV venv -q --python 3.13 "$SCR/venv" && $UV pip install -q --python $PY torch==2.11.0 --index-url https://download.pytorch.org/whl/cu126 \
  && $UV pip install -q --python $PY -r $H/requirements.txt || { echo "STOP: install failed"; exit 4; }
$PY -c "import torch,sys; print('torch', torch.__version__, 'cuda available', torch.cuda.is_available()); sys.exit(not torch.cuda.is_available())" \
  || { echo "STOP: torch cannot see the GPU"; exit 5; }
$UV pip freeze --python $PY > $H/logs/freeze-$SLURM_JOB_ID.txt
cd $H/scripts
SET=$1; shift
for m in "$@"; do
  for c in $H/configs/$SET/$m/*.yaml; do echo "== $c $(date +%T)"; $PY run.py $c; rc=$?; echo "RUN $(basename $c .yaml) $m EXIT $rc"; done
  rm -rf "$SCR/hf"          # one model's weights at a time in scratch
done
$PY score.py auto
du -sh "$SCR" | sed 's/^/SCRATCH USED (deleted now): /'
guard
echo "JOB END $(date +%T)"
