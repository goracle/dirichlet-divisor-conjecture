#!/bin/sh
for s in 1 2 3 4 5 6; do python3 blockagg2.py 4096 500000 $s 50000 > log_gen_f4096_$s.txt 2>&1 & done
wait
python3 finalize.py 4096
rs/target/release/gputrain 97 1024 3 6 4096 5e-4 fourX4096 9 > log_fourX_4096.txt 2>&1
grep regression log_fourX_4096.txt
