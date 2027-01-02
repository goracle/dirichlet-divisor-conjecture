#!/bin/sh
# data-scaling test, g=16384 regression (reg_k=9): held-out R2 per epoch vs training-set size; model H=512 L=3, lr 3e-4. One run at a time (GPU hangs: restart from checkpoint).
BIN=rs/target_stream/release/gputrain; LOG=log_scaling16k_b.txt; : > $LOG
for NTR in 3145728 12582912 15990784 786432 196608; do
  spe=$((NTR/4096)); ep=$((12000/spe)); [ $ep -gt 120 ] && ep=120; [ $ep -lt 12 ] && ep=12
  export NTR RUNID=_s$NTR VALEVERY=1; rm -f data/ckpt_four3X16384_s$NTR.bin
  tries=0
  while [ $tries -lt 10 ]; do
    RESUME=1 $BIN 97 512 3 $ep 4096 3e-4 four3X16384 9 > log_scal_$NTR.txt 2>&1 &
    pid=$!
    while kill -0 $pid 2>/dev/null; do sleep 20; age=$(( $(date +%s) - $(stat -c %Y log_scal_$NTR.txt) )); if [ $age -gt 400 ]; then echo "hang ntr=$NTR, restart" >> $LOG; kill -9 $pid; sleep 15; break; fi; done
    wait $pid 2>/dev/null; grep -q "e21: regression" log_scal_$NTR.txt && break; tries=$((tries+1))
  done
  grep VAL log_scal_$NTR.txt >> $LOG; grep -E "regression|TRAIN-set" log_scal_$NTR.txt >> $LOG
done
echo ALLDONE >> $LOG
