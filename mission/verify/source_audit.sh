#!/bin/bash
# source_audit.sh: rebuild the five changed entries from the previous ones (entries_before/) with the three generators and compare byte for byte with entries/.
# The same idea as a generated-weights audit: every changed line of a shipped file must come from a script that can be rerun.
set -u -o pipefail; cd "$(dirname "$0")/.."; T=$(mktemp -d)
python3 search/overflow_guard.py entries_before $T/v > /dev/null && python3 search/range_check.py entries_before $T/v && python3 search/headers_1940.py $T/v $T/f || { echo "AUDIT FAILED: a generator stopped"; exit 1; }
bad=0; for f in general.c n8.c n128.c n512.c n2048.c; do if cmp -s $T/f/$f entries/$f; then echo "$f: identical to its generated source"; else echo "$f: DIFFERS"; bad=1; fi; done
for f in n16.c n32.c n64.c n256.c n1024.c; do if cmp -s entries_before/$f entries/$f; then echo "$f: unchanged"; else echo "$f: DIFFERS from entries_before"; bad=1; fi; done
[ $bad = 0 ] && echo "audit passed" || { echo "AUDIT FAILED"; exit 1; }
