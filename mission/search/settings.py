"""settings.py LOG ENTRY.c N OUT.c : rebuilds the settings that a tune.py run kept (from its log lines) and writes the entry with them."""
import ast, json, re, runpy, sys
log, src, N, out = sys.argv[1:5]; best = {}
for l in open(log):
    m = re.search(r'\d+ s  \+[\d.]+% \(se [\d.]+\) (\[.*\])\s*$', l)
    if m:
        for kind, k, v in ast.literal_eval(m.group(1)):
            if v is None: best.pop(k, None)
            else: best[k] = v
sys.argv = ['tune.py', src, N, '1']; g = runpy.run_path(__file__.replace('settings.py', 'tune.py'), run_name='x'); s = g['S']
for k in sorted(best, reverse=True): a, e = g['sites'][k][:2]; s = s[:a] + g['text'](k, best[k]) + s[e:]
open(out, 'w').write(s); print(out, len(best), 'settings', len(s), 'bytes')
