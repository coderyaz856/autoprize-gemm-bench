# AutoPrize matrix multiply
This folder times C entries against OpenBLAS and the public leaders, with the AutoPrize accuracy checks.

    pip install scipy-openblas32     # the OpenBLAS baseline
    export OPENBLAS_LIB=.../scipy_openblas32/lib/libscipy_openblas.so
    python3 harness/run_all.py --sizes 1024 --rounds 9

Put an entry in `entries/SIZE/name.c` (SIZE 0 = the general shapes). 
Files named `ref_`, `repo_` or `lead_` are other people's public MIT code, kept as the reference to beat. `ours_` files are our changes.

Only a run on an AMD Zen 3 chip says anything about the AutoPrize ranking.

The `zen3-timing` workflow downloads the current public leaders and times everything on GitHub machines, keeping only Zen 3 ones.

Credits and the MIT License for the code taken from other entries are in [THIRD_PARTY.md](THIRD_PARTY.md).

## Latest entries and notes
- `mission/entries_final2/`: the six entries as of January 1, 2027 (64, 128, 256, 512, 1024, 2048), plus versions of 512, 1024 and 2048 that make no large-page request.
- `mission/docs/` and `mission/compliance.md`: accuracy, overflow, timing and rule notes.
- `mission/bench/`: raw timing results from the Zen 3 runs.

The `run` workflow runs encrypted speed tests on Zen 3 machines.
