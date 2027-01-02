#!/bin/sh
# Resilient GPU training: idempotent (resumes from the newest checkpoint, saved every 500 steps and every epoch), low CPU/IO priority,
# watchdog restarts a hung trainer. Run under systemd (Restart=on-failure) so it also survives the shell/session dying.
# usage: run_resilient.sh TAG_SUFFIX HIDDEN LAYERS EPOCHS NTR
SUF=$1; H=$2; L=$3; EP=$4; export NTR=$5 RUNID=_$SUF VALEVERY=1
BIN=rs/target_gpu2/release/gputrain; LOG=log_${SUF}_run.txt; cd /home/claire/dirichlet-divisor-conjecture/nn_hull
while ! grep -q "e21: regression" $LOG 2>/dev/null; do
  RESUME=1 nice -n 19 ionice -c3 $BIN 97 $H $L $EP 4096 3e-4 four3X16384 9 >> $LOG 2>&1 &
  pid=$!
  while kill -0 $pid 2>/dev/null; do sleep 20; age=$(( $(date +%s) - $(stat -c %Y $LOG) )); if [ $age -gt 600 ]; then echo "watchdog: hang, restart" >> $LOG; kill -9 $pid; sleep 15; break; fi; done
  wait $pid 2>/dev/null; sleep 5
done
