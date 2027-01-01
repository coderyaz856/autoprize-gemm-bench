#!/bin/bash
# Settings search for N = 1024 in whole products (see tune.py).
SECS=${SECS:-3000}; f=ours/1024/ours_1024_defer.c; echo "RES 1024 from $f"; s=; [ -f probes/set_1024.json ] && s=probes/set_1024.json; python3 probes/tune.py $f 1024 $SECS $s | sed "s/^/RES 1024 /"
