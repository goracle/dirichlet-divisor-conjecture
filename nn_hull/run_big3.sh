#!/bin/sh
g=4096
rm -f data/f3raw${g}_*
for w in 0 1 2; do
  for i in 1 2 3 4 5 6 7; do s=$((100+w*7+i)); [ $s -gt 120 ] && continue; python3 blockagg3.py $g 500000 $s 50000 > log_gen_f3b_$s.txt 2>&1 & done
  wait
done
python3 finalize3.py $g || exit 1
rm -f data/f3raw${g}_*_train_*
rs/target/release/gputrain 97 1024 5 30 4096 5e-4 four3X$g 9 > log_big3X_$g.txt 2>&1
grep -E "regression|TRAIN-set" log_big3X_$g.txt
