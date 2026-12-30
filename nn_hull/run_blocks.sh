#!/bin/sh
# block predictor: classify the (a,b) code j corners ahead from compact state (mode 1 features), j in 1 2 3 4 6 8
for j in 1 2 3 4 6 8; do
  if [ $j -eq 1 ]; then tag=m1; else tag=m1s$j; fi
  python3 export.py 1 $j > /dev/null 2>&1
  rs/target/release/gputrain 1 1024 4 4 4096 2e-3 $tag > log_blk_$j.txt 2>&1
  rm -f data/${tag}_train_x.bin
done
