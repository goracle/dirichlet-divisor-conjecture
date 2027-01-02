#!/bin/sh
for s in $(seq 211 234); do rs/target_stream/release/genf3 16384 500000 $s 50000 || exit 1; done
echo GEN_DONE > log_gen16k_more.txt
