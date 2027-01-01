#!/bin/bash
# Out-of-order window sizes by op type.
T=$(mktemp -d); python3 probes/win/gen.py > $T/w.c; gcc -O1 -mavx2 -mfma $T/w.c -o $T/w; taskset -c 1 $T/w
