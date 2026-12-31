#!/bin/sh
# wait for generation (CPU) to finish: never overlap CPU load with GPU training (i915 GPU hangs under CPU contention)
while pgrep -f gen_more.sh > /dev/null; do sleep 30; done
python3 finalize_stream.py 4096 > log_fin.txt 2>&1 || exit 1
rm -f data/f3raw4096_*_train_*
rs/target_stream/release/gputrain 97 1024 5 30 4096 5e-4 four3X4096 9 > log_big3X_4096.txt 2>&1
grep -E "regression|TRAIN-set" log_big3X_4096.txt
