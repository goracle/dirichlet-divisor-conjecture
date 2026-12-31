#!/bin/sh
rs/target_stream/release/gputrain 97 1024 5 30 4096 5e-4 four3X4096 9 > log_big3X_4096.txt 2>&1
grep -E "regression|TRAIN-set" log_big3X_4096.txt
