# Raw results of the locked Zen 3 runs, December 28 evening
Each out_RUN-MACHINE.txt is what one test machine sent back, decrypted. RES lines are the summaries the script printed
(paired medians, bootstrap intervals, quantiles); RAW lines are the individual timings (final9.sh, model11.sh, board12.sh).
| Run ids | Script | What |
|---|---|---|
| 52364925325, 52364938703, 52364951996, 52364965456 | og9.sh | cost of the overflow guards at 8, 128, 512, 2048 and General |
| 52367340566, 52367356190, 52367369795, 52367384137 | og10.sh | cost of the range checks at 8 and on the small General shapes |
| 52367764438 | model11.sh | calibration of the cost model (block additions, whole products) |
| 52368233110 | board12.sh | the boards' top 12 at 19:25 UTC |
| 52369530336, 52369543375 | final9.sh | the final ten against every public top 12 entry |
| 52373172484, 52373860973, 52373872956 | post12.sh | result check at 8 against the input check, the unchecked base and the board leader |
| 52373744532, 52373756486 | post13.sh | result check on the 7, 13 and 15 cubed General shapes against the same |
| 52416312726, 52416322471 | final10.sh | the ten files (and the unchecked 8 and General) against the top 12 of December 29, 00:20 UTC |
| 52416758533, 52416767387 | place32.sh | 64 code places for the new 32 entries #44637 and #45009 and their base #41131, beside our 32 file |
| 52426759982, 52426769320 | k32.sh | Akemi #45009 with newer-input-first FMAs against #45009, #44637, #41131 and our 32 file |
| 52427041989, 52427049201 | k64.sh | our 64 file with newer-input-first FMAs against itself and the 64 leaders |
