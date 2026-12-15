#!/bin/bash
# DGX job: the run configs given as arguments (paths relative to ~/harrat), in order; stops at the first failure.
# HROOT (optional, from the submitting shell) names a separate project root under ~/harrat, e.g. pilot_bible.
# HF_TOKEN comes from the submitting shell's environment and is never written to disk here.
# Models, caches and the Python environment live in node-local /tmp and are deleted at job end. Only run outputs
# and the selected adapter (about 340 MB per fine-tuned run) are written to the account; the Mac pulls and deletes
# them (jobs/sync_from_dgx.sh). Shared account, hard 50 GB limit: the guard stops the job well before that.
# 2026-12-15: nobody can pull from 15 Dec on (off campus), so ~/harrat may hold all 11 queued adapters (4.5 GB): 9 GB.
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
       TRITON_CACHE_DIR=$SCR/triton PYTHONDONTWRITEBYTECODE=1 HF_HUB_DISABLE_TELEMETRY=1 \
       HF_HUB_DISABLE_XET=1 PIP_DISABLE_PIP_VERSION_CHECK=1    # model files over Python's HTTPS too, not the Rust client
[ -n "${HROOT:-}" ] && export HARRAT_ROOT=$H/$HROOT
# 2026-12-15, measured on dgxa: Python 3.13 from uv (OpenSSL 3.5.8) times out in the TLS handshake to pypi.org and
# files.pythonhosted.org with its default key-exchange groups; limited to the classic groups below it connects in
# 0.1 s, as curl does (system OpenSSL 3.0.2). This file sets those groups for every Python in the job.
printf 'openssl_conf = o\n[o]\nssl_conf = s\n[s]\nsystem_default = d\n[d]\nGroups = X25519:P-256:P-384\n' > "$SCR/openssl.cnf"
export OPENSSL_CONF=$SCR/openssl.cnf
guard() { local t o; t=$(du -s --block-size=1M "$HOME" | cut -f1); o=$(du -s --block-size=1M "$H" | cut -f1)
          echo "QUOTA: account ${t} MB of 51200, harrat ${o} MB"; [ "$t" -lt 44032 ] && [ "$o" -lt 9216 ]; }
guard || { echo "STOP: quota guard"; exit 3; }
UV=$HOME/.local/bin/uv; PY=$SCR/venv/bin/python
# The DGX driver is 550 (CUDA 12.4): the default torch 2.11.0 wheel (CUDA 13.0) does not work, the cu126 build does.
# 2026-12-14, from 15:00: `uv pip` times out on files.pythonhosted.org from this node (probably the same cause
# as above, not checked; uv does not read that file). Twelve chained jobs failed here one after another. So: uv only makes the
# environment, pip installs into it, and an install that failed on the network waits (up to 2 hours) and tries again.
install() { rm -rf "$SCR/venv"; $UV venv -q --python 3.13 "$SCR/venv" && $PY -m ensurepip >/dev/null \
  && $PY -m pip install -q --no-input torch==2.11.0 --index-url https://download.pytorch.org/whl/cu126 \
  && $PY -m pip install -q --no-input -r $H/requirements.txt; }
NET='connect|timed out|timeout|temporary failure|max retries|name resolution|network is unreachable|failed to (fetch|download)|error sending request'
for try in $(seq 24); do
  install > "$SCR/tmp/install.log" 2>&1 && break; cat "$SCR/tmp/install.log"
  # 2026-12-15: a wrong flag failed here 24 times in a row on three jobs. Only a network error is worth waiting for.
  grep -qiE "$NET" "$SCR/tmp/install.log" || { echo "install failed, not a network error: not retrying"; break; }
  echo "install failed (try $try of 24) $(date +%T); waiting 5 min"; sleep 300
done
[ -x $PY ] && $PY -c "import peft" || { echo "STOP: install failed"; exit 4; }
$PY -c "import torch,sys; print('torch', torch.__version__, 'cuda available', torch.cuda.is_available()); sys.exit(not torch.cuda.is_available())" \
  || { echo "STOP: torch cannot see the GPU"; exit 5; }
cd $H/scripts
# PRE (optional, from the submitting shell): one script step before the runs, e.g. "pilot_prefs.py build"
[ -n "${PRE:-}" ] && { echo "== PRE $PRE"; $PY $PRE || { echo "STOP: PRE failed"; exit 6; }; }
for c in "$@"; do
  for try in $(seq 6); do       # a run that failed with a network error (model download) waits 10 min and runs again
    guard || { echo "STOP: quota guard"; exit 3; }
    echo "== $c $(date '+%F %T')"; $PY run.py $H/$c 2>&1 | tee "$SCR/tmp/last.log"; rc=${PIPESTATUS[0]}; echo "RUN $c EXIT $rc"
    [ $rc -ne 0 ] && [ $try -lt 6 ] && grep -qiE "$NET" "$SCR/tmp/last.log" || break
    echo "network error (try $try of 6) $(date +%T); waiting 10 min"; sleep 600
  done
  [ $rc -eq 0 ] || break
done
$PY score.py auto
du -sh "$SCR" | sed 's/^/SCRATCH USED (deleted now): /'
guard
echo "JOB END $(date '+%F %T')"
