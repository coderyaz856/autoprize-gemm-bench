#!/usr/bin/env python3
"""submit_loop.py: enter the files in probes/sub/plan.json on autoprize, one every GAP seconds (7 per 10 minutes at most from this
machine), until END (UTC epoch) or MINUTES. The handle is Ftg-Ygh; the private contact is read from probes/sub/contact.txt and never printed.
Stops at once on any answer that is not accepted for a reason other than the judge being busy, or that mentions the handle or contact.
Only the owner of the handle asked for these entries; each accepted file becomes public under the MIT licence."""
import json, os, time, urllib.request, urllib.error, random
H = os.path.dirname(os.path.abspath(__file__)); P = json.load(open(f'{H}/sub/plan.json')); CONTACT = open(f'{H}/sub/contact.txt').read().strip()
GAP = float(P.get('gap', 90)); END = float(P['end']); STOP = time.time() + 60 * float(P.get('minutes', 140)); HANDLE = P['handle']
files = {e['size']: open(f"{H}/sub/{e['file']}").read() for e in P['entries']}; w = {e['size']: float(e['weight']) for e in P['entries']}
best = {}; n = 0; tries = {s: 0 for s in files}
def post(size, code, name):
    body = json.dumps({'author': HANDLE, 'contact': CONTACT, 'name': name, 'size': size, 'code': code}).encode()
    r = urllib.request.Request('https://autoprize.org/api/submit', data=body, headers={'content-type': 'application/json', 'User-Agent': 'gemm-bench/1.0'})
    try:
        with urllib.request.urlopen(r, timeout=180) as f: return f.status, json.load(f)
    except urllib.error.HTTPError as e:
        try: return e.code, json.loads(e.read().decode() or '{}')
        except Exception: return e.code, {}
    except Exception as e: return 0, {'status': 'error', 'reason': type(e).__name__}
last = 0
while time.time() < min(END, STOP):
    wait = last + GAP - time.time()
    if wait > 0: time.sleep(wait)
    sizes = [s for s in files if w[s] > 0]
    if not sizes: break
    s = random.choices(sizes, [w[x] for x in sizes])[0]; tries[s] += 1; n += 1
    last = time.time(); code, d = post(s, files[s], f"n{s} r{tries[s]}" if s else f"general r{tries[s]}")
    keep = {k: d.get(k) for k in ('status', 'reason', 'gflops', 'ratio', 'place', 'points', 'id')}
    print('RES', time.strftime('%H:%M:%S', time.gmtime()), 'http', code, 'size', s, json.dumps(keep), flush=True)
    st = str(d.get('status')); why = str(d.get('reason') or '').lower()
    if code == 429 or 'rate' in why: last = time.time() + 120; continue
    if st in ('unavailable', 'error') or code >= 500 or code == 0: last = time.time() + 30; continue
    if st != 'accepted' or any(x in why for x in ('handle', 'author', 'contact', 'taken', 'reserved')):
        print('RES STOP', s, st, why[:200], flush=True); break
    if d.get('place') is not None: best[s] = min(best.get(s, 999), d['place'])
print('RES DONE', n, 'entries; best places', json.dumps(best), flush=True)
