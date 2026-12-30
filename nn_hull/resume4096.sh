#!/bin/sh
python3 finalize.py 4096 || exit 1
rm -f data/fraw4096_*_train_*
rs/target/release/gputrain 97 1024 3 6 4096 5e-4 fourX4096 9 > log_fourX_4096.txt 2>&1
grep regression log_fourX_4096.txt
