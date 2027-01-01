#!/bin/sh
# one stage at a time: CPU generation -> streaming finalize -> GPU training (supervised, checkpointed)
g=16384
rm -f data/f3raw${g}_*
for s in 201 202 203 204 205 206 207 208; do python3 blockagg3.py $g 500000 $s 50000 > log_gen_f3_${g}_$s.txt 2>&1 & done
wait
python3 finalize_stream.py $g > log_fin16k.txt 2>&1 || exit 1
rm -f data/f3raw${g}_*_train_*
./supervise16k.sh
