# Our ten files beside today's boards

Boards read on December 29, 2026, 00:20 UTC: six new entries in the top 12s since 19:25, no new first place; four of the six fail our accuracy suite. Our files are the overflow-guarded ones. Speeds: 4 AMD Zen 3 machines, every public top 12 entry and ours, one process per timing in random order. **These are our own measurements. No score here is official, and nothing has been entered.**

| Board | 1st place on the site | 10th | Lexovian | Ours against 1st, typical run | Ours against 1st, best 5% of runs | Ours against Lexovian, typical run | Fastest other public entry, typical run | Points on speed alone |
|---|---|---|---|---|---|---|---|---|
| General | 3.2111 Violet_Turner | 3.178 | 3.191 (place 6) | -10.87% | -10.43% | -10.93% | #35540 isultanov, ours -10.95% | 0.0 |
| 8 | 12.8141 RouteLark | 12.7677 | 12.8089 (place 2) | -38.56% | -32.96% | -38.95% | #29674 tcb_dna, ours -41.00% | 0.0 |
| 16 | 4.762 Lexovian | 4.7155 | 4.762 (place 1) | +0.02% | +0.02% | +0.02% | #35764 isultanov, ours -0.01% | 7.5 |
| 32 | 2.6548 1337isnot1337 | 2.6219 | 2.6315 (place 7) | +0.01% | -0.09% | +0.00% | #45009 Akemi, ours -0.07% | 7.0 |
| 64 | 1.9859 Violet_Turner | 1.9668 | 1.9691 (place 9) | +0.39% | +0.53% | +0.36% | #38144 coroutinely, ours -0.21% | 6.8 |
| 128 | 1.6733 Lexovian | 1.6548 | 1.6733 (place 1) | +0.34% | +0.33% | +0.34% | #35344 isultanov, ours -0.14% | 7.3 |
| 256 | 1.5409 coroutinely | 1.5246 | 1.5285 (place 7) | -0.15% | -0.18% | -0.19% | #40518 Lexovian, ours -0.19% | 4.0 |
| 512 | 1.6239 saatvik-viniak | 1.61 | 1.6219 (place 3) | +0.06% | +0.22% | +0.01% | #39483 CedarloopDataAI, ours -0.06% | 6.3 |
| 1024 | 1.7103 saatvik-viniak | 1.6634 | 1.6907 (place 3) | +1.22% | +1.11% | +1.02% | #40243 1337isnot1337, ours -0.08% | 7.7 |
| 2048 | 1.8179 CedarloopDataAI | 1.7962 | 1.815 (place 2) | +0.44% | +0.09% | +0.43% | #38656 coroutinely, ours +0.26% | 10.0 |

On General, 8 our files are more than 5% behind first place because of the overflow checks (docs/overflow.md), so no number of tries brings points there; the figures with noise below count them as 0.

Points if the judge had no timing noise: **about 57 of 100**. With noise, and if nobody else moves: about 3 with one try per board, 23 with 10, 49 with 40 and 70 with 150 (from the public score histories of three leading rivals). Standings on December 29, 00:20 UTC: SohaibAli9 73, Lexovian 69, Violet_Turner 66, CedarloopDataAI 66, coroutinely 56. Without the overflow checks at 8 and General (the files in entries_before/, which give NaN or infinity on the overflow tests, as the public leaders of those boards do), our files would get about 73 on speed alone: 9.0 at 8 and 7.4 on General.

## How to read this
- Anything within 0.2% is level: machines differ by about that much.
- Percentages are 100 times the natural log of the speed ratio, the same as plain percentages for small values; -38.8% means 1.47 times slower.
- **Best 5% of runs** matters most, because only the best try counts on the site.
- At 8 and on General the files now carry exact overflow checks, which cost 39% and 11% there (docs/overflow.md). Without them (the files of 17:56, in entries_before/), 8 was 2% ahead of first place in typical runs and level in the best runs, and General was level.
- The site's own order inside a top 10 says little about the code: the same file moves by 2 to 6% from try to try there, while on a quiet machine of ours it stays within 1%.
- Places on speed alone are simulated from the measured differences and their spread. The figures with noise assume that our entries see the same luck as the public tries of Lexovian, SohaibAli9 and Violet_Turner.

## Best 2, 5, 10 and 50% of runs, ours = 100 at the middle
```
    0 ours: 101.09 100.94 100.76 100.00  rank of 13 at best 2,5,10,50%: [1, 1, 6, 3] | best others at 5%: ours_0_v2 100.94, 04_35540_isultanov 100.93, 01_39009_Violet_Turner 100.92 4
    8 ours: 100.02 100.02 100.02 100.00  rank of 13 at best 2,5,10,50%: [12, 5, 1, 3] | best others at 5%: 04_38830_CedarloopData 100.02, 06_27504_Praveen 100.02, 08_40124_BajwaLabs 100.02 4
   16 ours: 101.32 101.21 100.98 100.00  rank of 13 at best 2,5,10,50%: [7, 3, 6, 1] | best others at 5%: 02_34156_SohaibAli9 101.25, 08_35764_isultanov 101.21, ours_16_v2 101.21 4
   32 ours: 101.12 100.82 100.68 100.00  rank of 13 at best 2,5,10,50%: [3, 6, 4, 2] | best others at 5%: 10_45009_Akemi 101.06, 01_41131_1337isnot1337 100.91, 02_40407_SohaibAli9 100.90 4
   64 ours: 100.95 100.90 100.83 100.00  rank of 13 at best 2,5,10,50%: [4, 4, 4, 5] | best others at 5%: 06_38144_coroutinely 101.09, 05_38359_CedarloopData 100.93, 04_34848_SohaibAli9 100.92 4
  128 ours: 100.93 100.82 100.71 100.00  rank of 13 at best 2,5,10,50%: [3, 4, 4, 3] | best others at 5%: 06_35344_isultanov 100.95, 08_37777_coroutinely 100.94, 05_33931_kamenlevi 100.84 4
  256 ours: 101.27 100.93 100.78 100.00  rank of 13 at best 2,5,10,50%: [5, 7, 7, 8] | best others at 5%: 07_40518_Lexovian 101.15, 05_39403_1337isnot1337 101.14, 01_39087_coroutinely 101.11 4
  512 ours: 101.28 101.06 100.92 100.00  rank of 13 at best 2,5,10,50%: [3, 4, 1, 5] | best others at 5%: 03_40759_Lexovian 101.08, 06_38814_Violet_Turner 101.07, 07_39483_CedarloopData 101.07 4
 1024 ours: 101.60 101.45 101.25 99.99  rank of 13 at best 2,5,10,50%: [4, 4, 4, 2] | best others at 5%: 04_40974_CedarloopData 101.57, 02_40207_coroutinely 101.56, 10_40243_1337isnot1337 101.47 4
 2048 ours: 101.39 101.12 100.98 100.00  rank of 13 at best 2,5,10,50%: [1, 2, 2, 1] | best others at 5%: 04_37940_SohaibAli9 101.19, ours_2048_v6 101.12, 02_35547_Lexovian 101.04 4
```
