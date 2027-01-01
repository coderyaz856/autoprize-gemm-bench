#!/usr/bin/env python3
"""Submission client for AutoPrize. It is OFF: without --live it sends nothing, it only checks the files and shows what would go out.

    python3 submit.py                               check all ten files, send nothing
    python3 submit.py --boards 1024,64 --tries 3    the same for a plan of 3 tries on two boards
    AUTOPRIZE_CONTACT=you@example.org python3 submit.py --live --author HANDLE --boards 1024 --tries 1

--live needs all of: a public handle (--author), a private contact in AUTOPRIZE_CONTACT, and the sentence it asks you to type. Entering makes the code and the handle public
under the MIT licence for good. The site allows 7 matrix entries per 10 minutes from one address; the client keeps to 7 per 10.5 minutes over all boards. Run it from one
address only: spreading entries over addresses to get round that limit is not allowed. The contact is never printed or written to the log.
"""
import argparse, hashlib, json, os, subprocess, sys, tempfile, time, urllib.error, urllib.request
HERE = os.path.dirname(os.path.abspath(__file__)); ENT = os.path.join(HERE, '..', 'entries'); LOG = os.path.join(HERE, 'log.jsonl'); URL = 'https://autoprize.org/api/submit'
FILES = {0: 'general.c', 8: 'n8.c', 16: 'n16.c', 32: 'n32.c', 64: 'n64.c', 128: 'n128.c', 256: 'n256.c', 512: 'n512.c', 1024: 'n1024.c', 2048: 'n2048.c'}
FLAGS = '-O3 -march=native -ffast-math -fno-math-errno -funroll-loops -shared -fPIC -w'.split()
PER, WINDOW = 7, 630.0

def check(n):
    p = os.path.join(ENT, FILES[n]); code = open(p, encoding='utf-8').read(); h = hashlib.sha256(code.encode()).hexdigest()
    want = json.load(open(os.path.join(ENT, 'SHA256.json')))[FILES[n]]
    if h != want: sys.exit(f'{FILES[n]} differs from the tested version ({h[:12]} instead of {want[:12]}). Run the tests again and update SHA256.json first.')
    if len(code.encode()) >= 65000: sys.exit(f'{FILES[n]} is too large')
    if 'MIT' not in code[:20000] or 'Permission is hereby granted' not in code: sys.exit(f'{FILES[n]}: licence text missing')
    with tempfile.TemporaryDirectory() as d:
        r = subprocess.run(['cc', *FLAGS, p, '-o', d + '/k.so'], capture_output=True, text=True)
        if r.returncode: sys.exit(f'{FILES[n]} does not compile:\n{r.stderr[:800]}')
    return code, h

def main():
    a = argparse.ArgumentParser(); a.add_argument('--live', action='store_true'); a.add_argument('--author'); a.add_argument('--boards', default=','.join(map(str, FILES))); a.add_argument('--tries', type=int, default=1)
    a.add_argument('--stop-at-place', type=int, default=1, help='no more tries on a board once this place is reached'); o = a.parse_args()
    boards = [int(x) for x in o.boards.split(',')]; code = {}
    for n in boards:
        code[n] = check(n); print(f'board {n or "General"}: {FILES[n]}, {len(code[n][0].encode())} bytes, sha256 {code[n][1][:12]}, compiles')
    total = len(boards) * o.tries; print(f'plan: {total} entries, at least {max(0, (total - 1) // PER) * WINDOW / 60:.0f} minutes')
    if not o.live: print('Nothing was sent. This is a check only.'); return
    contact = os.environ.get('AUTOPRIZE_CONTACT', '')
    if not o.author or not contact: sys.exit('--live needs --author and AUTOPRIZE_CONTACT')
    say = f'enter {total} as {o.author}'
    if not sys.stdin.isatty() or input(f'This publishes the code above as {o.author}, for good. Type "{say}" to go on: ').strip() != say: sys.exit('Not sent.')
    sent, best = [], {n: 99 for n in boards}
    for t in range(o.tries):
        for n in boards:
            if best[n] <= o.stop_at_place: continue
            sent = [x for x in sent if time.time() - x < WINDOW]
            if len(sent) >= PER: time.sleep(WINDOW - (time.time() - sent[0]) + 1)
            body = json.dumps({'author': o.author, 'contact': contact, 'name': f'n{n}-{code[n][1][:8]}', 'size': n, 'code': code[n][0]}).encode()
            try:
                with urllib.request.urlopen(urllib.request.Request(URL, body, {'content-type': 'application/json'}), timeout=900) as r: v = json.load(r)
            except urllib.error.HTTPError as e:
                print(f'board {n}: the site answered {e.code}, stopping.'); print(e.read()[:300].decode(errors='replace').replace(contact, '***')); return
            if v.get('status') != 'unavailable': sent.append(time.time())
            best[n] = min(best[n], v.get('place') or 99); rec = {'time': time.strftime('%F %T', time.gmtime()), 'board': n, 'sha256': code[n][1], **{k: v.get(k) for k in ('status', 'reason', 'gflops', 'ratio', 'place', 'points')}}
            open(LOG, 'a').write(json.dumps(rec) + '\n'); print(json.dumps(rec))
            if v.get('status') == 'rejected': print('Rejected: stopping so that you can look at the reason.'); return

if __name__ == '__main__': main()
