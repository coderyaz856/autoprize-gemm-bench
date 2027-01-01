"""headers_1940.py VARIANTS_DIR FINAL_DIR: the header notes of the five changed entries; writes the final files general.c, n8.c, n128.c, n512.c, n2048.c"""
import sys
o, f = sys.argv[1].rstrip('/') + '/', sys.argv[2].rstrip('/') + '/'; import os; os.makedirs(f, exist_ok=True)
def rep(s,a,b):
    assert s.count(a)==1,(a[:70],s.count(a)); return s.replace(a,b)
s=open(o+'n8_pa.c').read()
s=rep(s,'This is entry #29674 by tcb_dna with two changes: other shapes than 8 x 8 x 8 are summed in FP64, and the hot code starts 1344 bytes into its page, picked from 64 places timed on Zen 3.',
 'This is entry #29674 by tcb_dna with three changes: other shapes than 8 x 8 x 8 are summed in FP64, the hot code starts 1344 bytes into its page, picked from 64 places timed on Zen 3,\n * and a range check before the kernel: unless every |a| and |b| is below 2^60, the call goes to the FP64 path, so inputs up to FP32\'s largest values cannot overflow (it costs about 40% of this call on Zen 3).')
s=rep(s,'Arithmetic, order of operations, registers and guard are that entry\'s; results are bit-identical.','Arithmetic, order of operations and registers are that entry\'s; results are bit-identical where the range check passes.')
open(f+'n8.c','w').write(s)
g=open(o+'general_pc.c').read()
g=rep(g,'This is entry #35540 by isultanov (after SohaibAli9 #34898) with two changes.','This is entry #35540 by isultanov (after SohaibAli9 #34898) with three changes; the third: the 7, 13 and 15 cubed tiles, which test no range, get a test before the call (end of this file), so that inputs up to FP32\'s largest values cannot overflow.')
open(f+'general.c','w').write(g)
s=open(o+'n128_mx.c').read()
s=rep(s,'This is entry #33931 by kamenlevi with two changes: other shapes than 128 x 128 x 128 are summed in FP64 (kl_shape), and the hot code starts 832 bytes into its page.',
 'This is entry #33931 by kamenlevi with three changes: other shapes than 128 x 128 x 128 are summed in FP64 (kl_shape), the hot code starts 832 bytes into its page, and an overflow guard\n * (end of this file) computes a call again in FP64 if any value left FP32\'s range on the way, so inputs up to FP32\'s largest values give the right product.')
open(f+'n128.c','w').write(s)
s=open(o+'n512_mx.c').read()
s=rep(s,' * large memory pages are requested for the entry\'s own work area only.\n',' * large memory pages are requested for the entry\'s own work area only;\n * an overflow guard (end of this file) computes a call again in FP64 if any value left FP32\'s range on the way, so inputs up to FP32\'s largest values give the right product.\n')
open(f+'n512.c','w').write(s)
s=open(o+'n2048_mx.c').read()
s=rep(s,' * the 32 MB of rescaled copies for inputs of very uneven size are allocated only when they are needed, so 110 MB instead of 142 MB are reserved;\n',
 ' * the 32 MB of rescaled copies for inputs of very uneven size are allocated only when they are needed, so 110 MB instead of 142 MB are reserved, and no pointer into them is formed before the allocation is known to have worked;\n * an overflow guard (end of this file) computes a call again in FP64 if any value left FP32\'s range on the way, so inputs up to FP32\'s largest values give the right product;\n')
open(f+'n2048.c','w').write(s)
