#!/bin/bash
# DGX job: the run configs given as arguments (paths relative to ~/harrat), in order; stops at the first failure.
# HROOT (optional, from the submitting shell) names a separate project root under ~/harrat, e.g. pilot_bible.
# HF_TOKEN comes from the submitting shell's environment and is never written to disk here.
# Models, caches and the Python environment live in node-local /tmp and are deleted at job end. Only run outputs
# and the selected adapter (about 340 MB per fine-tuned run) are written to the account; the Mac pulls and deletes
# them (jobs/sync_from_dgx.sh). Shared account, hard 50 GB limit: the guard stops the job well before that.
#SBATCH -J harrat-run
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
[ -n "${HROOT:-}" ] && export HARRAT_ROOT=$H/$HROOT
guard() { local t o; t=$(du -s --block-size=1M "$HOME" | cut -f1); o=$(du -s --block-size=1M "$H" | cut -f1)
          echo "QUOTA: account ${t} MB of 51200, harrat ${o} MB"; [ "$t" -lt 44032 ] && [ "$o" -lt 6144 ]; }
guard || { echo "STOP: quota guard"; exit 3; }
UV=$HOME/.local/bin/uv; PY=$SCR/venv/bin/python
# The DGX driver is 550 (CUDA 12.4): the default torch 2.11.0 wheel (CUDA 13.0) does not work, the cu126 build does.
$UV venv -q --python 3.13 "$SCR/venv" && $UV pip install -q --python $PY torch==2.11.0 --index-url https://download.pytorch.org/whl/cu126 \
  && $UV pip install -q --python $PY -r $H/requirements.txt || { echo "STOP: install failed"; exit 4; }
$PY -c "import torch,sys; print('torch', torch.__version__, 'cuda available', torch.cuda.is_available()); sys.exit(not torch.cuda.is_available())" \
  || { echo "STOP: torch cannot see the GPU"; exit 5; }
cd $H/scripts
for c in "$@"; do
  guard || { echo "STOP: quota guard"; exit 3; }
  echo "== $c $(date '+%F %T')"; $PY run.py $H/$c; rc=$?; echo "RUN $c EXIT $rc"
  [ $rc -eq 0 ] || break
done
$PY score.py auto
du -sh "$SCR" | sed 's/^/SCRATCH USED (deleted now): /'
guard
echo "JOB END $(date '+%F %T')"
