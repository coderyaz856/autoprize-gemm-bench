#!/bin/bash
# Settings search for N = 256 in whole products (see tune.py).
SECS=${SECS:-3000}; f=$(ls lead/entries/256/lead_01_*.c); echo "RES 256 from $f"; s=; [ -f probes/set_256.json ] && s=probes/set_256.json; python3 probes/tune.py $f 256 $SECS $s | sed "s/^/RES 256 /"
