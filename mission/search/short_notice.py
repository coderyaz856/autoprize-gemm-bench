"""short_notice.py DIR: in each file, the licence comments become one short notice after our header: the licence's name (SPDX line),
every copyright holder named in the file's notices, and the header that one upstream entry asks derived kernels to keep. The MIT
permission text, the warranty text and the credit lists are dropped. Code is not touched."""
import re, sys, os, glob
K = re.compile(r"Copyright|Permission is hereby granted|SPDX-License-Identifier|must keep")
LINES = [("AutoPrize & Contributors", "Copyright (c) 2026 AutoPrize & Contributors (sgemm-claude, muatfan-Najm, CubeJerry, rpinho, zianyan)"),
         ("authors of the upstream entries", "Copyright (c) 2026 the authors of the upstream entries (tugay, zmtrx, Lexovian, tcb_dna, saatvik-viniak, apullin, CubeJerry, antoine-olivier) and SohaibAli9"),
         ("Copyright (c) 2026 SohaibAli9", "Copyright (c) 2026 SohaibAli9"),
         ("tcb_dna and the AutoPrize contributors", "Copyright (c) 2026 tcb_dna and the AutoPrize contributors"),
         ("work_g4_sree", "Copyright (c) 2026 AutoPrize contributor (work_g4_sree)"),
         ("Violet_Turner #34357", "Copyright (c) 2026 Violet_Turner and saatvik-viniak")]
KEEPHDR = [("#13816 by apullin", "Derived from autoprize entry #13816 by apullin."), ("#13743 by apullin must keep", "Derived from autoprize entry #13743 by apullin.")]
for f in sorted(glob.glob(os.path.join(sys.argv[1], '*.c'))):
    s = open(f).read(); first = re.match(r'/\*.*?\*/\n?', s, re.S); cs = [m for m in re.finditer(r'/\*.*?\*/', s, re.S) if m.start() > 0 and K.search(m.group(0))]
    lic = ' '.join(m.group(0) for m in cs); flat = re.sub(r'\s+', ' ', lic)
    out = [l for key, l in LINES if key in flat]
    if re.search(r'Copyright \(c\) 2026 AutoPrize contributors(?! named)', flat): out.append("Copyright (c) 2026 AutoPrize contributors")
    out += [l for key, l in KEEPHDR if key in flat]
    block = '/* SPDX-License-Identifier: MIT\n' + ''.join(f' * {l}\n' for l in out) + ' */\n'
    t = s
    for m in reversed(cs):
        a, b = m.start(), m.end()
        if b < len(t) and t[b] == '\n' and t[a - 1] == '\n': b += 1
        t = t[:a] + t[b:]
    t = t[:first.end()] + block + t[first.end():]
    open(f, 'w').write(t); print(os.path.basename(f), len(s), '->', len(t), '|', len(out), 'lines')
