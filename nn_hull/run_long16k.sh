#!/bin/sh
# long run on all 15,990,784 rows, 40 epochs, H=512 L=3 (same model as the scaling curve), held-out R2 every epoch; restart from checkpoint on GPU hang.
BIN=rs/target_stream/release/gputrain; LOG=log_long16k.txt; : > $LOG
export NTR=15990784 RUNID=_long VALEVERY=1; rm -f data/ckpt_four3X16384_long.bin
tries=0
while [ $tries -lt 15 ]; do
  RESUME=1 $BIN 97 512 3 40 4096 3e-4 four3X16384 9 >> log_long_run.txt 2>&1 &
  pid=$!
  while kill -0 $pid 2>/dev/null; do sleep 20; age=$(( $(date +%s) - $(stat -c %Y log_long_run.txt) )); if [ $age -gt 600 ]; then echo "hang, restart" >> $LOG; kill -9 $pid; sleep 15; break; fi; done
  wait $pid 2>/dev/null; grep -q "e21: regression" log_long_run.txt && break; tries=$((tries+1))
done
grep VAL log_long_run.txt >> $LOG; grep -E "regression|TRAIN-set" log_long_run.txt >> $LOG; echo ALLDONE >> $LOG
