#!/bin/bash
# Settings search for N = 512 in whole products (see tune.py).
SECS=${SECS:-3000}; f=$(ls lead/entries/512/lead_01_*.c); echo "RES 512 from $f"; s=; [ -f probes/set_512.json ] && s=probes/set_512.json; python3 probes/tune.py $f 512 $SECS $s | sed "s/^/RES 512 /"
