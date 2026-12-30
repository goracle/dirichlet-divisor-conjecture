#!/bin/sh
python3 blockagg2.py 16 1200000 > log_gen_four16.txt 2>&1 &
python3 blockagg2.py 64 1200000 > log_gen_four64.txt 2>&1 &
python3 blockagg2.py 256 800000 > log_gen_four256.txt 2>&1 &
python3 blockagg2.py 1024 600000 > log_gen_four1024.txt 2>&1 &
wait
for g in 16 64 256 1024; do
  rs/target/release/gputrain 98 1024 3 4 4096 2e-3 four$g 9 > log_four_$g.txt 2>&1
  grep regression log_four_$g.txt
done
