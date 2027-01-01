#!/bin/bash
# New public entries since the last download, packed as text.
T=$(mktemp -d); python3 probes/fetch_leaders.py --top 12 --root $T > $T/log 2>&1; sed 's/^/RES /' $T/log; cd $T; tar cJf new.txz entries board.json; echo "RES PACK $(base64 -w0 new.txz)"
