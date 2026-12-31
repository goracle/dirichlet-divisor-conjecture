#!/bin/sh
# all 20 shards (seeds 101..120) for g=4096 regenerated at low priority so the running GPU job is not starved
for w in 0 1 2 3 4; do
  for i in 1 2 3 4; do s=$((101+w*4+i-1)); nice -n 19 python3 blockagg3.py 4096 500000 $s 50000 > log_gen_f3b_$s.txt 2>&1 & done
  wait
done
