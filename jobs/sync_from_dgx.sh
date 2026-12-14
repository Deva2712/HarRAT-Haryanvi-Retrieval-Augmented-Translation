#!/bin/bash
# Run on the Mac (university network): pull finished runs from the DGX, verify them, then delete the heavy adapter
# files there. Safe to run at any time and as often as you like. Small text outputs stay on the DGX until the end.
#     bash jobs/sync_from_dgx.sh
set -u
cd "$(dirname "$0")/.."
R=DGX_USER@DGX_HOST
SOCK=${DGX_SOCK:-/private/tmp/claude-501/s/502889028174/scratchpad/dgx.sock}
SSH="ssh -o ConnectTimeout=10"; [ -S "$SOCK" ] && SSH="$SSH -o ControlPath=$SOCK"
remote() { $SSH $R "$@"; }
remote true || { echo "DGX not reachable (university network?)"; exit 1; }
# 1. everything small: outputs, metrics, registry, scores, logs (never half-written checkpoints)
rsync -a -e "$SSH" --relative --exclude 'adapter/' --exclude 'ckpt*/' \
  "$R:harrat/./runs" ":harrat/./results" ":harrat/./registry" ":harrat/./logs" \
  ":harrat/./pilot_bible/runs" ":harrat/./pilot_bible/results" ":harrat/./pilot_bible/registry" . 2>/dev/null
# 2. adapters of finished runs: copy, compare SHA-256 on both sides, delete on the DGX
for a in $(remote 'cd ~/harrat && find . -type d -name adapter -path "*/runs/*"'); do
  d=${a%/adapter}
  remote "test -f ~/harrat/$d/DONE" || continue
  rsync -a -e "$SSH" --relative "$R:harrat/$a" . || continue
  there=$(remote "cd ~/harrat/$a && sha256sum * | sort"); here=$(cd "$a" && shasum -a 256 * | sort)
  [ -n "$there" ] && [ "$there" = "$here" ] || { echo "MISMATCH, kept on DGX: $a"; continue; }
  case $d in */P2/pilot_bible/all/*)        # the plain fine-tune is the starting point of P3: keep it until P3 is done
    remote "test -f ~/harrat/${d/P2/P3}/DONE" || { echo "verified, kept on DGX for P3: $a"; continue; };; esac
  remote "rm -rf ~/harrat/$a" && echo "verified and deleted on DGX: $a ($(du -sh "$a" | cut -f1) now on the Mac)"
done
echo "finished runs on the Mac: $(find runs pilot_bible/runs -name DONE 2>/dev/null | wc -l | tr -d ' ')"
remote 'squeue -u $USER -h -o "%i %j %T %M %E" | head -20'
