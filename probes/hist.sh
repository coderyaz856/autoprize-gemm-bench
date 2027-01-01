#!/bin/bash
# Public score history: how far apart does the site score near-identical code?
T=$(mktemp -d); cd $T; for u in Lexovian SohaibAli9 Violet_Turner; do curl -s -m 60 -A gemm-bench/1.0 https://autoprize.org/u/$u -o $u.html; done; ls -la | sed 's/^/RES /'; tar cJf h.txz *.html; echo "RES PACK $(base64 -w0 h.txz)"
