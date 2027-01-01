#!/bin/bash
# Settings search for N = 2048 in whole products (see tune.py).
SECS=${SECS:-3000}; f=$(ls lead/entries/2048/lead_01_*.c); echo "RES 2048 from $f"; s=; [ -f probes/set_2048.json ] && s=probes/set_2048.json; python3 probes/tune.py $f 2048 $SECS $s | sed "s/^/RES 2048 /"
