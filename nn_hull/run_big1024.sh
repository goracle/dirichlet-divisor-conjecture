#!/bin/sh
for s in 1 2 3 4 5 6; do python3 blockagg2.py 1024 500000 $s 50000 > log_gen_f1024_$s.txt 2>&1 & done
wait
python3 finalize.py 1024
rs/target/release/gputrain 97 1024 5 8 4096 2e-3 fourX1024 9 > log_fourX_1024.txt 2>&1
grep regression log_fourX_1024.txt
