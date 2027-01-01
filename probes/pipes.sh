#!/bin/bash
# Which pipe each shuffle-like instruction competes for.
T=$(mktemp -d); python3 probes/win/gen2.py > $T/w.c; gcc -O1 -mavx2 -mfma $T/w.c -o $T/w; taskset -c 1 $T/w
