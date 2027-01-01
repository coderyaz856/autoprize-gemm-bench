#!/bin/bash
# Full accuracy, memory and page-hint test of the ten files. Needs gcc and a CPU with AVX2 and FMA; OPENBLAS_LIB=/path/libopenblas.so makes the FP64
# reference fast. Fails closed: every job must exit with 0 and print its summary, and the number of summaries must match the number of jobs.
# HOLDOUT=1 uses seeds that were never used while the entries were built.
set -u -o pipefail
cd "$(dirname "$0")"; T=$(mktemp -d); F="-O3 -march=native -ffast-math -fno-math-errno -funroll-loops -shared -fPIC -w"
gcc -O3 -march=native -w verify.c -o $T/verify -ldl -lm && gcc -O3 -march=native -w -DNOMEM -rdynamic verify.c -o $T/verify_nomem -ldl -lm && gcc -O2 -w -rdynamic hints.c -o $T/hints -ldl || { echo "SOMETHING FAILED: build"; exit 1; }
export OPENBLAS_NUM_THREADS=1
for f in ../entries/*.c; do gcc $F $f -o $T/$(basename $f .c).so || { echo "SOMETHING FAILED: $f does not compile"; exit 1; }; done
job(){ for s in 8 16 32 64 128; do echo "$T/verify $T/n$s.so $s 100"; echo "$T/verify $T/n$s.so $s rect"; done
  for s in 7x7x7 13x13x13 15x15x15 23x23x23 31x31x31 45x45x45 50x50x50 63x63x63 100x100x100 48x48x100 16x128x128 128x16x128; do echo "$T/verify $T/general.so $s 100"; done; echo "$T/verify $T/general.so 0 rect"
  for k in $(seq 0 5 50); do echo "$T/verify $T/n256.so 256 40 $k $((k+5))"; echo "$T/verify $T/n512.so 512 10 $k $((k+5))"; echo "$T/verify $T/n1024.so 1024 2 $k $((k+5))"; done
  for k in $(seq 0 3 45); do echo "$T/verify $T/n2048.so 2048 1 $k $((k+3))"; done; for k in 46 48 50 52; do echo "$T/verify $T/n2048.so 2048 1 $k $((k+2))"; done
  for s in 256 512 1024 2048; do echo "$T/verify $T/n$s.so $s rect"; done
  for s in 8 16 32 64 128 256 512 1024 2048; do echo "$T/verify_nomem $T/n$s.so $s 1"; done; echo "$T/verify_nomem $T/general.so 0 1"
  echo "$T/hints $T/n256.so 256 200"; echo "$T/hints $T/n512.so 512 100"; echo "$T/hints $T/n1024.so 1024 30"; echo "$T/hints $T/n2048.so 2048 10"; }
n=$(job | wc -l); job | xargs -P "${JOBS:-4}" -I{} sh -c '{}; echo "EXIT $? {}"' > $T/log 2>&1; cat $T/log | grep -v "^EXIT 0 "
ok=$(grep -c "^EXIT 0 " $T/log); sums=$(grep -c "^size \|^rect size \|memory layouts" $T/log)
if [ "$ok" -ne "$n" ] || [ "$sums" -lt "$n" ] || grep -q "OVER\|FAIL\|crash" $T/log; then echo "SOMETHING FAILED: $ok of $n jobs passed"; exit 1; fi
echo "all passed: $n jobs"
