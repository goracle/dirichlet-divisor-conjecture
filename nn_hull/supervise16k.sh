#!/bin/sh
# restart the GPU trainer from its per-epoch checkpoint when it hangs (i915 GPU hang -> log stops growing)
BIN=rs/target_stream/release/gputrain; ARGS="97 1024 5 30 4096 3e-4 four3X16384 9"; LOG=log_big3X_16384.txt
rm -f data/ckpt_four3X16384.bin; : > $LOG; tries=0
while [ $tries -lt 40 ]; do
  RESUME=1 $BIN $ARGS >> $LOG 2>&1 &
  pid=$!
  while kill -0 $pid 2>/dev/null; do
    sleep 30
    age=$(( $(date +%s) - $(stat -c %Y $LOG) ))
    if [ $age -gt 300 ]; then echo "SUPERVISOR: hang detected, restarting" >> $LOG; kill -9 $pid; sleep 20; break; fi
  done
  wait $pid 2>/dev/null
  grep -q "e21: regression" $LOG && break
  tries=$((tries+1))
done
grep -E "regression|TRAIN-set" $LOG
