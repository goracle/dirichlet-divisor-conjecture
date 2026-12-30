#!/bin/sh
while pgrep -f run_rec.sh > /dev/null; do sleep 20; done
for g in 1024 4096; do
  for s in 1 2 3 4 5 6; do python3 blockagg3.py $g 500000 $s 50000 > log_gen_f3_${g}_$s.txt 2>&1 & done
  wait
  python3 finalize3.py $g || exit 1
  rm -f data/f3raw${g}_*_train_*
  rs/target/release/gputrain 97 1024 5 30 4096 5e-4 four3X$g 9 > log_long3X_$g.txt 2>&1
  grep -E "regression|TRAIN-set" log_long3X_$g.txt
  rm -f data/four3X${g}_train_*
done
