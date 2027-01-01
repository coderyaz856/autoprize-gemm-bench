// Timing search for the inner loop of a 2x32 paired-product tile, on the machine it runs on.
// usage: search "SPEC" seconds seed [bodies-per-tile]     SPEC: k-step pairs of one loop body, e.g. "Sm Pm Sm Pm Sp Pp Sp Pp"
//   S = two direct steps, P = one Winograd pair; p = plain format (two 32-bit broadcasts per row),
//   m = mixed format (b lanes interleaved, one 64-bit broadcast and one in-lane swap per row).
// Prints core cycles per 16 k-steps (8 step pairs) with everything in L1, and the best body as AT&T assembly.
#include <algorithm>
#include <array>
#include <map>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <sys/mman.h>
#include <vector>
#include <time.h>
#include <x86intrin.h>
using namespace std;
enum Ty { LB, LSS, LSD, SW, ADD, FMA };
struct Op { Ty ty; int dst; int src[2]; int disp; int acc; int vex3; int mem = 0; };          // dst/src: virtual registers, -1 = none
struct Sol { vector<int> at; vector<int> order; vector<char> stage; };             // order: op ids by place, stage: 1 = works for the next turn
static vector<Op> ops; static int nv, strideA, strideB; static vector<int> defop; static vector<vector<int>> useops;
static void build(const string& spec) {
  vector<string> g; string t; for (char c : spec + " ") if (c == ' ') { if (t.size()) g.push_back(t); t.clear(); } else t += c;
  int n = g.size(); strideB = n * 256; strideA = n * 16; nv = 0;
  // leader's A layout per 16 k: direct pairs at 0,8,16,24 (row 1 at +32), Winograd pairs at 64.. (row 1 at +96); other mixes: simple layout
  int s = 0, p = 0; bool lead = true; for (int b = 0; b < n; b += 8) { int c = 0; for (int i = b; i < min(n, b + 8); i++) c += g[i][0] == 'S'; if (c != 4) lead = false; }
  for (int q = 0; q < n; q++) {
    int a0, a1; if (lead) { int k = g[q][0] == 'S' ? s++ : p++; a0 = (k / 4) * 128 + (k % 4) * 8 + (g[q][0] == 'S' ? 0 : 64); a1 = a0 + 32; } else { a0 = q * 16; a1 = a0 + 8; }
    int D[2], E[2]; for (int i = 0; i < 2; i++) { int a = i ? a1 : a0; D[i] = nv++; E[i] = nv++;
      if (g[q][1] == 'm') { ops.push_back({LSD, D[i], {-1,-1}, a, -1, 0}); ops.push_back({SW, E[i], {D[i], -1}, 0, -1, 0}); }
      else { ops.push_back({LSS, D[i], {-1,-1}, a, -1, 0}); ops.push_back({LSS, E[i], {-1,-1}, a + 4, -1, 0}); } }
    for (int j = 0; j < 4; j++) { int x = nv++, y = nv++; ops.push_back({LB, x, {-1,-1}, q * 256 + j * 32, -1, 0}); ops.push_back({LB, y, {-1,-1}, q * 256 + 128 + j * 32, -1, 0});
      for (int i = 0; i < 2; i++) if (g[q][0] == 'S') { ops.push_back({FMA, -1, {D[i], x}, 0, i * 4 + j, 0}); ops.push_back({FMA, -1, {E[i], y}, 0, i * 4 + j, 0}); }
        else { int u = nv++, v = nv++; ops.push_back({ADD, u, {D[i], y}, 0, -1, 0}); ops.push_back({ADD, v, {E[i], x}, 0, -1, 0}); ops.push_back({FMA, -1, {u, v}, 0, i * 4 + j, 0}); } } }
  defop.assign(nv, -1); useops.assign(nv, {}); for (int i = 0; i < (int)ops.size(); i++) { if (ops[i].dst >= 0) defop[ops[i].dst] = i; for (int k : ops[i].src) if (k >= 0) useops[k].push_back(i); }
}
// give the 8 free registers to the cyclic live ranges; false when they do not fit
static vector<int> pref; static int nfold = 0; static vector<int> blockorder;
static bool alloc(const Sol& S, vector<int>& reg) {
  int N = ops.size(); vector<int> b(nv), e(nv); static vector<int> press; press.assign(N, 0);
  for (int v = 0; v < nv; v++) { int d = defop[v]; b[v] = S.at[d] - N * S.stage[d]; e[v] = b[v]; for (int u : useops[v]) { int t = S.at[u] - N * S.stage[u]; if (t <= b[v]) return false; e[v] = max(e[v], t); }
    if (e[v] - b[v] >= N) return false; for (int t = b[v]; t < e[v]; t++) if (++press[((t % N) + N) % N] > 8) return false; }
  // a value may reuse the register of a source that dies in the same instruction, so ranges are [def, last use)
  int cut = min_element(press.begin(), press.end()) - press.begin(); vector<pair<int,int>> q; reg.assign(nv, -1);
  for (int v = 0; v < nv; v++) q.push_back({(((b[v] - cut) % N) + N) % N, v}); sort(q.begin(), q.end());
  int until[8]; for (int& u : until) u = -1; int first[8]; for (int& f : first) f = 1 << 30; vector<pair<int,int>> wrap;
  for (auto& w : q) { int v = w.second, s = w.first, l = e[v] - b[v]; if (s + l > N) wrap.push_back({s, v}); }
  // ranges that cross the cut get registers first
  if (wrap.size() > 8) return false; unsigned used = 0; auto give = [&](pair<int,int>& w, int k) { used |= 1u << k; reg[w.second] = k; first[k] = w.first; until[k] = w.first + (e[w.second] - b[w.second]) - N; };
  if (pref.size()) for (auto& w : wrap) { int k = pref[w.second]; if (k >= 0 && !(used >> k & 1)) give(w, k); }
  for (auto& w : wrap) if (reg[w.second] < 0) { int k = 0; while (used >> k & 1) k++; give(w, k); }
  for (auto& w : q) { int v = w.second, s = w.first, l = e[v] - b[v]; if (reg[v] >= 0) continue; int best = -1;
    for (int r = 0; r < 8; r++) if (until[r] <= s && s + l <= first[r]) if (best < 0 || until[r] > until[best]) best = r;
    if (pref.size() && pref[v] >= 0 && until[pref[v]] <= s && s + l <= first[pref[v]]) best = pref[v]; if (best < 0) return false; reg[v] = best; until[best] = s + l; }
  return true;
}
static Sol fromfile(const char* fn) { FILE* f = fopen(fn, "r"); char l[256]; struct In { char k; int a, b, c, d; }; vector<In> I; strideA = 128; strideB = 2048; nv = 0; int bias = 1024;
  while (fgets(l, 256, f)) { char* p = l; while (*p == ' ' || *p == '\t') p++; int a, b, c; if (sscanf(p, "# strides %d %d", &a, &b) == 2) { strideA = a; strideB = b; bias = 0; continue; } if (!strncmp(p, "{vex3} ", 7)) p += 7; if (sscanf(p, "vmovaps %d(%%rax), %%ymm%d", &a, &b) == 2) I.push_back({'L', 0, 0, b, a}); else if (sscanf(p, "vmovaps (%%rax), %%ymm%d", &b) == 1) I.push_back({'L', 0, 0, b, 0});
    else if (sscanf(p, "vbroadcastss %d(%%rdx), %%ymm%d", &a, &b) == 2) I.push_back({'B', 0, 0, b, a}); else if (sscanf(p, "vbroadcastss (%%rdx), %%ymm%d", &b) == 1) I.push_back({'B', 0, 0, b, 0});
    else if (sscanf(p, "vaddps %d(%%rax), %%ymm%d, %%ymm%d", &a, &b, &c) == 3) I.push_back({'A', -1, b, c, a}); else if (sscanf(p, "vfmadd231ps %d(%%rax), %%ymm%d, %%ymm%d", &a, &b, &c) == 3) I.push_back({'M', -1, b, c, a}); else if (sscanf(p, "vbroadcastsd %d(%%rdx), %%ymm%d", &a, &b) == 2) I.push_back({'D', 0, 0, b, a}); else if (sscanf(p, "vpermilps $177, %%ymm%d, %%ymm%d", &a, &b) == 2) I.push_back({'W', 0, a, b, 0});
    else if (sscanf(p, "vaddps %%ymm%d, %%ymm%d, %%ymm%d", &a, &b, &c) == 3) I.push_back({'A', a, b, c, 0}); else if (sscanf(p, "vfmadd231ps %%ymm%d, %%ymm%d, %%ymm%d", &a, &b, &c) == 3) I.push_back({'M', a, b, c, 0}); }
  fclose(f); int n = I.size(); Sol S; S.at.resize(n); S.stage.assign(n, 0); vector<int> vr(n, -1); pref.clear(); for (int i = 0; i < n; i++) if (I[i].k != 'M') { vr[i] = nv++; pref.push_back(I[i].c); }
  vector<pair<int,int>> link; auto reach = [&](int i, int r) { for (int z = 1; z <= n; z++) { int j = ((i - z) % n + n) % n; if (I[j].k != 'M' && I[j].c == r) { link.push_back({i, j}); return vr[j]; } } return -1; };
  for (int i = 0; i < n; i++) { In& x = I[i]; Op o{x.k == 'L' ? LB : x.k == 'B' ? LSS : x.k == 'D' ? LSD : x.k == 'W' ? SW : x.k == 'A' ? ADD : FMA, vr[i], {-1, -1}, x.k == 'L' ? x.d + bias : x.k == 'B' || x.k == 'D' ? x.d : 0, x.k == 'M' ? x.c - 8 : -1, 0}; if (x.k == 'A' || x.k == 'M') { if (x.a >= 0) o.src[1] = reach(i, x.a); else { o.mem = 1; o.disp = x.d + bias; } o.src[0] = reach(i, x.b); } if (x.k == 'W') o.src[0] = reach(i, x.b); ops.push_back(o); S.order.push_back(i); }
  { vector<int> st(n, -99); vector<vector<pair<int,int>>> G(n); for (auto& w : link) { int d = w.second > w.first; G[w.first].push_back({w.second, d}); G[w.second].push_back({w.first, -d}); }   // def in the turn before: one stage more
    for (int i = 0; i < n; i++) if (st[i] == -99) { vector<int> q{i}; st[i] = 0; int lo = 0; for (size_t z = 0; z < q.size(); z++) for (auto& g : G[q[z]]) if (st[g.first] == -99) { st[g.first] = st[q[z]] + g.second; lo = min(lo, st[g.first]); q.push_back(g.first); } for (int x : q) { st[x] -= lo; if (st[x] > 1) fprintf(stderr, "stage %d\n", st[x]); S.stage[x] = st[x]; } } }
  for (int i = 0; i < n; i++) if (S.stage[i]) if (ops[i].ty == LB || ops[i].mem) ops[i].disp -= strideB * S.stage[i]; else if (ops[i].ty == LSS || ops[i].ty == LSD) ops[i].disp -= strideA * S.stage[i];
  defop.assign(nv, -1); useops.assign(nv, {}); for (int i = 0; i < n; i++) { if (ops[i].dst >= 0) defop[ops[i].dst] = i; for (int k : ops[i].src) if (k >= 0) useops[k].push_back(i); } if (getenv("FRESH")) pref.clear(); return S; }
static void reindex() { defop.assign(nv, -1); useops.assign(nv, {}); for (int i = 0; i < (int)ops.size(); i++) { if (ops[i].dst >= 0) defop[ops[i].dst] = i; for (int k : ops[i].src) if (k >= 0) useops[k].push_back(i); } }
// two turns of the listing as one body
static void twice(Sol& S) { int n = ops.size(), v0 = nv; vector<int> o = S.order; vector<char> st = S.stage; S.order.clear(); S.stage.assign(2 * n, 0);
  for (int i = 0; i < n; i++) { Op x = ops[i]; if (x.dst >= 0) x.dst += v0; for (int& k : x.src) if (k >= 0) k += v0; if (x.ty == LB) x.disp += strideB; if (x.ty == LSS || x.ty == LSD) x.disp += strideA; ops.push_back(x); pref.push_back(0); }
  for (int v = 0; v < v0; v++) pref[v0 + v] = pref[v]; nv = 2 * v0; pref.resize(nv);
  for (int h = 0; h < 2; h++) for (int id : o) { int g = st[id] ? 1 - h : h; S.order.push_back(id + g * n); if (st[id] && h == 1) S.stage[id] = 1; }
  strideA *= 2; strideB *= 2; S.at.resize(2 * n); reindex(); }
// total number of registers missing over the body; big when a value is used before it exists
static int lack(const Sol& S) { int N = ops.size(), bad = 0; static vector<int> press; press.assign(N, 0); for (int v = 0; v < nv; v++) { int d = defop[v]; if (d < 0) continue; int b = S.at[d] - N * S.stage[d], e = b; for (int u : useops[v]) { int t = S.at[u] - N * S.stage[u]; if (t <= b) bad += 20 + b - t; e = max(e, t); } if (e - b >= N) bad += 1000; for (int t = b; t < e; t++) press[((t % N) + N) % N]++; }
  for (int p : press) if (p > 8) bad += p - 8; return bad; }
static int PRF = 142, LL = 7, POL = 6, SQ = 32, DW = 6, NSQ = 64, LDW = 2, XL = 0, FDW = 6, EXT = 3, BRK = 0, MIXP = 0, ST = 0, RD = 0, RTD = 10, FPD = 2, GRP = 0, PRST = 0, NLIM = 999, WLIM = 999, LLIM = 999, PH = 0, WP = 0, WL = 1, DL = 0, WOP = 0, LOP = 0, WA = 0, WODD = 0, WPOS = 1, FG = 3, WX = 0, WB = 0, WPOS2 = 0; static bool simmode = false;
// block start: tokens like "P0a S1u P0b S1v Q2a ...": P = Winograd pair, Q = the same in the mixed format, S = direct pair (T = mixed);
// a/b = its two column halves, u/v = its two steps over all four columns. Column halves alternate, so every sum is touched every 8 products.
static void blocks(const string& spec) { vector<string> g; string t; for (char c : spec.substr(1) + " ") if (c == ' ') { if (t.size()) g.push_back(t); t.clear(); } else t += c;
  int n = 0; map<int, char> kind; for (auto& x : g) { int q = atoi(x.c_str() + 1); kind[q] = x[0]; n = max(n, q + 1); } strideA = n * 16; strideB = n * 256; nv = 0;
  vector<array<array<int, 2>, 2>> A(n), Ao(n); vector<array<array<int, 2>, 4>> X(n), Xo(n); vector<array<array<int, 6>, 8>> W(n);   // register and op numbers
  for (int q = 0; q < n; q++) { bool m = kind[q] == 'Q' || kind[q] == 'T', win = kind[q] == 'P' || kind[q] == 'Q' || kind[q] == 'R'; bool m0 = m; for (int i = 0; i < 2; i++) { m = m0 || (kind[q] == 'R' && (i == 0 || WPOS2)); int D = nv++, E = nv++, a = q * 16 + i * 8; A[q][i] = {D, E}; Ao[q][i] = {(int)ops.size(), (int)ops.size() + 1};
      ops.push_back({m ? LSD : LSS, D, {-1, -1}, a, -1, 0}); ops.push_back({m ? SW : LSS, E, {m ? D : -1, -1}, m ? 0 : a + 4, -1, 0}); }
    for (int j = 0; j < 4; j++) { for (int z = 0; z < 2; z++) { X[q][j][z] = nv++; Xo[q][j][z] = ops.size(); ops.push_back({LB, X[q][j][z], {-1, -1}, q * 256 + z * 128 + j * 32, -1, 0}); }
      for (int i = 0; i < 2; i++) { auto& w = W[q][i * 4 + j]; if (win) { int u = nv++, v = nv++; w[0] = ops.size(); ops.push_back({ADD, u, {A[q][i][0], X[q][j][1]}, 0, -1, 0}); w[1] = ops.size(); ops.push_back({ADD, v, {A[q][i][1], X[q][j][0]}, 0, -1, 0}); w[2] = ops.size(); ops.push_back({FMA, -1, {u, v}, 0, i * 4 + j, 0}); }
        else for (int z = 0; z < 2; z++) { w[z] = ops.size(); ops.push_back({FMA, -1, {A[q][i][z], X[q][j][z]}, 0, i * 4 + j, 0}); } } } }
  nfold = getenv("FOLD") ? atoi(getenv("FOLD")) : 0; vector<char> gone(ops.size(), 0);
  // capital A/B: a column half whose loads are all folded, so it needs two free registers instead of four
  { int h = 0; for (auto& x : g) { int q = atoi(x.c_str() + 1); if (kind[q] != 'P' && kind[q] != 'Q' && kind[q] != 'R') continue; if (x.back() < 'a') for (int j = 2 * h; j < 2 * h + 2; j++) for (int z = 0; z < 2; z++) { nfold++; int r = X[q][j][z]; gone[Xo[q][j][z]] = 1; for (auto& op : ops) for (int e = 0; e < 2; e++) if (op.src[e] == r) { if (e == 0) op.src[0] = op.src[1]; op.src[1] = -1; op.mem = 1; op.disp = ops[Xo[q][j][z]].disp; } } h ^= 1; } if (nfold) goto folded; }
  { vector<pair<int,int>> c; for (int q = 0; q < n; q++) for (int j = 0; j < 4; j++) for (int z = 0; z < 2; z++) c.push_back({Xo[q][j][z], X[q][j][z]}); int m = c.size(); for (int f = 0; f < nfold; f++) { auto w = c[(long)(2 * f + 1) * m / (2 * nfold)]; gone[w.first] = 1; for (auto& op : ops) for (int e = 0; e < 2; e++) if (op.src[e] == w.second) { if (e == 0) op.src[0] = op.src[1]; op.src[1] = -1; op.mem = 1; op.disp = ops[w.first].disp; } } }
  folded:; int h = 0; vector<int>& o = blockorder; o.clear(); vector<int> late;   // swaps wait for even places: odd ones would take a product pipe
  int hold = -1, at = 0, hold2 = -1, at2 = 0; auto put = [&](int id) { if (gone[id]) return; if (hold >= 0 && (int)o.size() == at) { o.push_back(hold); hold = -1; } if (hold2 >= 0 && (int)o.size() == at2) { o.push_back(hold2); hold2 = -1; } if (late.size() && (WODD == 2 || o.size() % 2 == WODD)) { o.push_back(late[0]); late.erase(late.begin()); } o.push_back(id); };
  for (auto& x : g) { int q = atoi(x.c_str() + 1); char e = x.back(); bool m = kind[q] == 'Q' || kind[q] == 'T', win = kind[q] == 'P' || kind[q] == 'Q' || kind[q] == 'R'; if (win) { if (e == 'a' || e == 'A') { if (kind[q] == 'R' && !WPOS) { put(Ao[q][0][0]); put(Ao[q][1][0]); put(Ao[q][1][1]); late.push_back(Ao[q][0][1]); } else if (kind[q] == 'R') { hold = Ao[q][0][1]; at = (int)o.size() + WPOS; put(Ao[q][0][0]); put(Ao[q][1][0]); if (WPOS2) hold2 = Ao[q][1][1], at2 = at - WPOS + WPOS2; else put(Ao[q][1][1]); } else if (m) { put(Ao[q][0][0]); put(Ao[q][1][0]); late.push_back(Ao[q][0][1]); late.push_back(Ao[q][1][1]); } else for (int i = 0; i < 2; i++) for (int z = 0; z < 2; z++) put(Ao[q][i][z]); }
      for (int j = 2 * h; j < 2 * h + 2; j++) { if (e < 'a') { for (int i = 0; i < 2; i++) for (int z = 0; z < 3; z++) put(W[q][i * 4 + j][z]); continue; } put(Xo[q][j][0]); put(Xo[q][j][1]); for (int i = 0; i < 2; i++) { put(W[q][i * 4 + j][0]); put(W[q][i * 4 + j][1]); } put(W[q][j][2]); put(W[q][4 + j][2]); } h ^= 1; }
    else { int z = e == 'v'; if (m && z) { late.push_back(Ao[q][0][1]); late.push_back(Ao[q][1][1]); } else for (int i = 0; i < 2; i++) put(Ao[q][i][z]); for (int c = 0; c < 4; c++) { int j = (2 * h + c) & 3; put(Xo[q][j][z]); for (int i = 0; i < 2; i++) put(W[q][i * 4 + j][z]); } } }
  vector<int> to(ops.size(), -1), rn(nv, -1), o2; vector<Op> no; int nn = 0; for (size_t i = 0; i < ops.size(); i++) if (!gone[i]) { to[i] = no.size(); no.push_back(ops[i]); if (ops[i].dst >= 0) rn[ops[i].dst] = nn++; } for (auto& x : no) { if (x.dst >= 0) x.dst = rn[x.dst]; for (int& k : x.src) if (k >= 0) k = rn[k]; } for (int i : o) o2.push_back(to[i]); ops = no; nv = nn; o = o2; reindex(); }
static uint8_t* code; static int codelen; static bool padded = true;
struct Enc { uint8_t* p;
  void vex(int map, int pp, int R, int X, int B, int vvvv, int force3) { if (map == 1 && B == 0 && !force3) { *p++ = 0xC5; *p++ = (R ? 0 : 0x80) | ((~vvvv & 15) << 3) | 4 | pp; }
    else { *p++ = 0xC4; *p++ = (R ? 0 : 0x80) | 0x40 | (B ? 0 : 0x20) | map; *p++ = ((~vvvv & 15) << 3) | 4 | pp; } }
  void mem(int reg, int base, int disp) { if (disp >= -128 && disp < 128) { *p++ = 0x40 | (reg & 7) << 3 | base; *p++ = disp; } else { *p++ = 0x80 | (reg & 7) << 3 | base; memcpy(p, &disp, 4); p += 4; } }
  void rr(int reg, int rm) { *p++ = 0xC0 | (reg & 7) << 3 | (rm & 7); } };
// WOP: other instructions in place of the swap, for timing tests only: 1 unpcklps 2 movshdup 3 shufps 4 pshufd 5 addps 6 movaps 7 xorps 9 a load
static const int BIASB = 2048 - 128;
static void emit(const Sol& S, const vector<int>& reg, int unroll) {   // void f(b=rdi, a=rsi, n=rdx)
  Enc E{code}; auto by = [&](initializer_list<int> l) { for (int x : l) *E.p++ = x; };
  by({0x48,0x8D,0x87}); int d = BIASB; memcpy(E.p, &d, 4); E.p += 4;           // lea BIASB(%rdi),%rax
  by({0x48,0x89,0xD1}); by({0x48,0x8D,0x56,0x40});                                // mov %rdx,%rcx ; lea 64(%rsi),%rdx
  if (PH) { *E.p++ = 0x66; *E.p++ = 0x90; } else { *E.p++ = 0x90; *E.p++ = 0x90; } while ((uintptr_t)E.p % 64) *E.p++ = 0x90; uint8_t* top = E.p; int N = S.order.size(), X = max(EXT, 1) - 1;
  auto one = [&](int i, uint8_t* at) { uint8_t* keep = E.p; E.p = at;
    if (i >= N) { int w = i - N; if (w == 0) { by({0x48,0x05}); int d = 0; memcpy(E.p, &d, 4); E.p += 4; } else if (w >= 1) { by({0x48,0x81,0xC2}); int d = 0; memcpy(E.p, &d, 4); E.p += 4; } }
    else { int id = S.order[i]; const Op& o = ops[id]; int sB = S.stage[id] ? strideB : 0, sA = S.stage[id] ? strideA : 0; int r = o.dst >= 0 ? reg[o.dst] : 0, a = o.src[0] >= 0 ? reg[o.src[0]] : 0, b = o.src[1] >= 0 ? reg[o.src[1]] : 0;
      switch (o.ty) {
        case LB: E.vex(1, 0, 0, 0, 0, 0, o.vex3); *E.p++ = 0x28; E.mem(r, 0, o.disp - BIASB + sB); break;
        case LSS: E.vex(2, 1, 0, 0, 0, 0, 1); *E.p++ = 0x18; E.mem(r, 2, o.disp - 64 + sA); break;
        case LSD: E.vex(2, 1, 0, 0, 0, 0, 1); *E.p++ = LOP ? 0x18 : 0x19; E.mem(r, 2, o.disp - 64 + sA); break;
        case SW: if (o.mem) { E.vex(3, 1, 0, 0, 0, 0, 1); *E.p++ = 0x04; E.mem(r, 2, o.disp - 64 + sA); *E.p++ = 0xB1; break; } if (WOP) { int x = a, y = b; (void)y; static const int pp[10] = {0, 0, 2, 0, 1, 0, 0, 0, 1, 0}, opc[10] = {0, 0x14, 0x16, 0xC6, 0x70, 0x58, 0x28, 0x57, 0x73, 0}; bool two = WOP == 1 || WOP == 3 || WOP == 5 || WOP == 7;
          if (WOP == 9) { E.vex(2, 1, 0, 0, 0, 0, 1); *E.p++ = 0x18; E.mem(r, 2, 0); break; } E.vex(1, pp[WOP], 0, 0, 0, two ? x : 0, 1); *E.p++ = opc[WOP]; E.rr(r, x); if (WOP == 3 || WOP == 4) *E.p++ = 0xB1; break; }
          E.vex(3, 1, 0, 0, 0, 0, 1); *E.p++ = 0x04; E.rr(r, a); *E.p++ = 0xB1; break;
        case ADD: E.vex(1, 0, 0, 0, 0, a, o.vex3); *E.p++ = 0x58; if (o.mem) E.mem(r, 0, o.disp - BIASB + sB); else E.rr(r, b); break;
        case FMA: E.vex(2, 1, 1, 0, 0, a, 1); *E.p++ = 0xB8; if (o.mem) E.mem(8 + o.acc, 0, o.disp - BIASB + sB); else E.rr(8 + o.acc, b); break; } }
    int len = E.p - at; E.p = keep; return len; };
  if (!padded) for (int i = 0; i < N + X; i++) E.p += one(i, E.p);
  else for (int i = 0; i < N + X; i += 8) { int m = min(8, N + X - i); uint8_t tmp[8][16]; int len[8], sum = 0; for (int k = 0; k < m; k++) sum += len[k] = one(i + k, tmp[k]);
      int spare = m == 8 ? 64 - sum : 0; for (int k = 0; k < m; k++) { int p = spare > 0 ? (spare + m - k - 1) / (m - k) : 0; p = min(p, 15 - len[k]); spare -= p; while (p--) *E.p++ = 0x2E; memcpy(E.p, tmp[k], len[k]); E.p += len[k]; } }
  int d2;
  (void)d2; by({0xFF,0xC9}); by({0x0F,0x85}); d = top - (E.p + 4); memcpy(E.p, &d, 4); E.p += 4; by({0xC5,0xF8,0x77,0xC3}); codelen = E.p - code; (void)unroll;
}
// Model of the Zen 3 back end: 6 ops dispatched per cycle, 2 loads (latency 7), 2 FMA pipes (4), 2 add pipes (3), in-lane shuffles on
// pipes 1 and 2 (1); pipe chosen at dispatch by queue length, oldest ready first; 256 ops and PRF registers in flight, 8 retired per cycle.
static double simulate(const Sol& S, int T = 12, int skip = 4) { int N = S.order.size(); if (N > 400) T = 7, skip = 3; static vector<char> ty, fm; static vector<int> s0, s1, s2; fm.assign(N, 0); s0.assign(N, 0); s1.assign(N, 0); s2.assign(N, 0); ty.resize(N); int last[8]; for (int& l : last) l = -1;
  // sources as distances back in the instruction stream
  for (int i = 0; i < N; i++) { const Op& o = ops[S.order[i]]; if (o.ty == FMA) last[o.acc] = i - N; }
  for (int i = 0; i < N; i++) { int id = S.order[i]; const Op& o = ops[id]; ty[i] = o.ty; fm[i] = o.mem; int t = i - N * S.stage[id]; auto dist = [&](int v) { if (v < 0) return 0; int d = defop[v]; return t - (S.at[d] - N * S.stage[d]); };
    s0[i] = dist(o.src[0]); s1[i] = dist(o.src[1]); if (o.ty == FMA) { s2[i] = i - last[o.acc]; last[o.acc] = i; } }
  int M = N * T; static vector<int> done, ld; done.assign(M, 1 << 30); ld.assign(M, 1 << 30); static int q[4][300]; int qn[4] = {0}; int disp = 0, ret = 0, cyc = 0, mark = 0, tog[3] = {0, 0, 0}, any = 0; static int lq[600]; int ln = 0; static int nq[300]; int nn = 0;
  static vector<char> hint; hint.assign(M, 0); int inl = 0, inn = 0; int rel[2][16] = {{0}}, busy[2] = {0, 0}; static vector<int> when; when.assign(M, 0); unsigned bus[4] = {0, 0, 0, 0}; int allc = PH, nlc = 0; bool hole = false;
  auto choose = [&](int x, const int* c) { int i = x % N, kind = ty[i] == FMA ? 0 : ty[i] == ADD ? 1 : 2; int a = kind == 0 ? 0 : kind == 1 ? 2 : 1, b = a + 1, sa = a & 1, h0 = c[0] + c[2], h1 = c[1] + c[3];   // scheduler 0: pipes 0 and 2, scheduler 1: pipes 1 and 3
    int p; switch (POL) { default: p = c[a] < c[b] ? a : c[b] < c[a] ? b : (tog[kind] ^= 1) ? a : b; break; case 1: p = (tog[kind] ^= 1) ? a : b; break; case 2: case 6: case 7: case 8: case 9: case 14: p = hint[x] == sa ? a : b; if (WP >= 20 && kind == 2) { p = hint[x] ? (WP - 20) % 4 : (WP - 20) / 4; } else if (WP && kind == 2) { switch (WP) { case 1: p = c[1] <= c[3] + WA ? 1 : 3; break; case 12: p = c[1] + c[3] <= c[0] + c[2] + WA ? 1 : 2; break; case 13: p = c[1] <= c[2] + WA ? 1 : 2; break; case 2: p = 1; break; case 3: p = hint[x] ? 1 : 3; break; case 4: p = hint[x] ? 3 : 1; break; case 5: p = 0; break; case 6: p = hint[x] ? 0 : 1; break; case 7: p = (tog[2] ^= 1) ? 1 : 2; break; case 8: p = hint[x] ? 1 : 0; break; case 9: p = 1; break; case 10: p = 0; break; case 11: p = hint[x] ? 1 : 0; break; } } break;
      case 3: { int ha = sa ? h1 : h0, hb = sa ? h0 : h1; p = ha < hb ? a : hb < ha ? b : c[a] <= c[b] ? a : b; break; } case 4: p = c[a] <= c[b] ? a : b; break; case 5: { int ha = sa ? h1 : h0, hb = sa ? h0 : h1; p = c[a] < c[b] ? a : c[b] < c[a] ? b : ha <= hb ? a : b; break; } } return p; };
  while (ret < M) { cyc++; if (cyc > 100000) return 1e9;
    for (int r = 0; r < 8 && ret < disp && done[ret] + RTD <= cyc; r++) { { if (ty[ret % N] <= LSD) inl--; else inn--; } ret++; if (ret == N * skip) mark = cyc; }
    { int k = min(ln, LDW); for (int i = 0; i < k; i++) (fm[lq[i] % N] ? ld : done)[lq[i]] = cyc + LL + (ty[lq[i] % N] == LSD ? DL : 0); for (int i = k; i < ln; i++) lq[i - k] = lq[i]; ln -= k; }
    for (int h = 0; h < 2; h++) { busy[h] -= rel[h][cyc & 15]; rel[h][cyc & 15] = 0; }
    for (int p = 0; p < 4; p++) { bus[p] >>= 1; auto rdyall = [&](int x) { int i = x % N; if (WB && (bus[p] >> (ty[i] == FMA ? 4 : ty[i] == ADD ? 3 : WL) & 1)) return false; auto rdy = [&](int d, int xl) { return !d || x - d < 0 || done[x - d] + xl <= cyc; }; return (!fm[i] || ld[x] <= cyc) && rdy(s0[i], XL) && rdy(s1[i], XL) && rdy(s2[i], 0); };
      int k = 0, w = -1; while (k < qn[p] && !rdyall(q[p][k])) k++; int from = p;
      if (WP >= 9 && WP < 20 && p >= 2) { w = 0; while (w < qn[p - 2] && !(ty[q[p - 2][w] % N] == SW && rdyall(q[p - 2][w]))) w++; if (w < qn[p - 2] && (k == qn[p] || q[p - 2][w] < q[p][k])) from = p - 2, k = w; }
      if (k < qn[from]) { int x = q[from][k], i = x % N; if (WB) bus[p] |= 1u << (ty[i] == FMA ? 4 : ty[i] == ADD ? 3 : WL); done[x] = cyc + (ty[i] == FMA ? 4 : ty[i] == ADD ? 3 : WL); for (int j = k; j + 1 < qn[from]; j++) q[from][j] = q[from][j + 1]; qn[from]--; if (RD) { busy[p & 1]++; rel[p & 1][(cyc + RD) & 15]++; } } }
    
    // from the waiting line into the two schedulers, in order
    { int k = 0; for (; k < nn && k < FDW; k++) { int x = nq[k], p = choose(x, qn); int h = qn[p & 1] + qn[(p & 1) + 2] + busy[p & 1]; if (when[x] + FPD > cyc) break; if (h >= SQ) { if (ST) break; int o = p ^ 1, kind = ty[x % N]; if (kind == SW) o = p == 1 ? 2 : 1; if (qn[o & 1] + qn[(o & 1) + 2] + busy[o & 1] >= SQ) break; p = o; } q[p][qn[p]++] = x; } for (int i = k; i < nn; i++) nq[i - k] = nq[i]; nn -= k; }
    if (GRP && disp < M && disp - ret + DW > min(256, PRF)) continue;
    if (POL == 7) nlc = 0; if (POL == 8) allc = 0;
    int room = DW; if (hole) { hole = false; continue; } if (POL == 14) { int i = disp % N; room = i < FG ? FG - i : 6 - (i - FG) % 6; if (min(256, PRF) - (disp - ret) < min(room, N - i)) continue; }
    for (int k = 0; k < room && disp < M && disp - ret < min(256, PRF); k++) { int i = disp % N; if (ty[i] <= LSD) { if (inl >= LLIM) break; inl++; lq[ln++] = disp; } else { if (nn >= NSQ || inn >= NLIM || nn + qn[0] + qn[1] + qn[2] + qn[3] >= WLIM) break; inn++; hint[disp] = POL == 14 ? (i < FG ? i & 1 : (i - FG) % 6 & 1) ^ (ty[i] == SW ? WX : 0) : POL == 2 || POL == 7 ? nlc & 1 : POL == 9 ? (i % 8) & 1 : allc & 1; nlc++; when[disp] = cyc + 1; nq[nn++] = disp; if (fm[i]) lq[ln++] = disp; } allc++; disp++; if (disp % N == 0) { allc += EXT & 3; k += EXT; if (PRST) allc = 0; if (BRK || POL == 14) { hole = POL == 14 && (N - FG) % 6 + EXT > 6; break; } } } }
  return (double)(cyc - mark) / (T - skip) / (strideB / 256) * 8; }
// the same model, written for speed: fixed groups (POL 14), result buses, folded loads
static double simfast(const Sol& S) { int N = S.order.size(); int T = N > 400 ? 4 : 7, skip = N > 400 ? 2 : 3; static int8_t ty[1024], fm[1024], lat[1024]; static int s0[1024], s1[1024], s2[1024]; static uint8_t hn[1024], room[1024]; int last[8]; for (int& l : last) l = -1;
  for (int i = 0; i < N; i++) { const Op& o = ops[S.order[i]]; if (o.ty == FMA) last[o.acc] = i - N; }
  for (int i = 0; i < N; i++) { int id = S.order[i]; const Op& o = ops[id]; ty[i] = o.ty; fm[i] = o.mem; lat[i] = o.ty == FMA ? 4 : o.ty == ADD ? 3 : WL; int t = i - N * S.stage[id]; auto dist = [&](int v) { if (v < 0) return 0; int d = defop[v]; return t - (S.at[d] - N * S.stage[d]); };
    s0[i] = dist(o.src[0]); s1[i] = dist(o.src[1]); s2[i] = 0; if (o.ty == FMA) { s2[i] = i - last[o.acc]; last[o.acc] = i; } int sl = i < FG ? i & 1 : (i - FG) % 6 & 1; hn[i] = o.ty == FMA ? sl : o.ty == ADD ? 2 + sl : 2 - sl; int r = i < FG ? FG - i : 6 - (i - FG) % 6; room[i] = min(r, N - i); }
  const int M = N * T, INF = 1 << 28; static int done[8192], ld[8192], rt[8192]; static short lq[4096]; int lh = 0, lt = 0; static short q[4][160]; int qn[4] = {0, 0, 0, 0}; unsigned bus[4] = {0, 0, 0, 0}; int disp = 0, ret = 0, cyc = 0, mark = 0, di = 0, win = min(256, PRF); bool hole = false, tail = (N - FG) % 6 + EXT > 6;
  static int wait1[8192];
  while (ret < M) { cyc++; if (cyc > 40000) return 1e9; int lim = cyc - RTD; for (int r = 0; r < 8 && ret < disp && done[ret] <= lim; r++) if (++ret == N * skip) mark = cyc;
    for (int k = 0; k < 2 && lh < lt; k++) { int x = lq[lh++]; if (x < 0) ld[~x] = cyc + LL; else done[x] = cyc + LL; }
    for (int p = 0; p < 4; p++) { bus[p] >>= 1; short* Q = q[p]; int n = qn[p]; for (int k = 0; k < n; k++) { int x = Q[k]; if (rt[x] > cyc) continue; int i = x % N; if (rt[x] < 0) { int a = 0; if (s0[i] && x >= s0[i]) a = done[x - s0[i]]; if (s1[i] && x >= s1[i]) a = max(a, done[x - s1[i]]); if (s2[i] && x >= s2[i]) a = max(a, done[x - s2[i]]); if (fm[i]) a = max(a, ld[x]); if (a >= INF) continue; rt[x] = max(a, wait1[x]); if (rt[x] > cyc) continue; }
        if (WB && (bus[p] >> lat[i] & 1)) continue; bus[p] |= 1u << lat[i]; done[x] = cyc + lat[i]; for (int j = k; j + 1 < n; j++) Q[j] = Q[j + 1]; qn[p] = n - 1; break; } }
    if (disp < M) { if (hole) { hole = false; continue; } int r = room[di]; if (win - (disp - ret) < r) continue; if (qn[0] + qn[1] + qn[2] + qn[3] > 120) continue;
      for (int k = 0; k < r; k++) { int x = disp++, i = di++; done[x] = INF; if (ty[i] <= LSD) lq[lt++] = x; else { rt[x] = -1; wait1[x] = cyc + 1 + FPD; if (fm[i]) { ld[x] = INF; lq[lt++] = ~x; } q[hn[i]][qn[hn[i]]++] = x; } }
      if (di == N) { di = 0; hole = tail; } } }
  return (double)(cyc - mark) / (T - skip) / (strideB / 256) * 8; }
static float *Abuf, *Bbuf; static int turns; static double tsc2core = 1, T0 = 0.35;
static double timeit(int reps, int tries) { auto f = (void (*)(const float*, const float*, long))code; uint64_t best = ~0ull; unsigned x;
  for (int t = 0; t < tries; t++) { uint64_t q = __rdtscp(&x); for (int r = 0; r < reps; r++) f(Bbuf, Abuf + (r & 7) * 256, turns); q = __rdtscp(&x) - q; best = min(best, q); }
  return best * tsc2core / ((double)reps * turns * (strideB / 256) / 8); }
static void calibrate() { uint64_t best = ~0ull; unsigned x; for (int t = 0; t < 2000; t++) { uint64_t q = __rdtscp(&x), v = 3; for (int i = 0; i < 200; i++) __asm__ volatile("imul %0,%0\nimul %0,%0\nimul %0,%0\nimul %0,%0\nimul %0,%0" : "+r"(v)); q = __rdtscp(&x) - q; best = min(best, q); } tsc2core = 3000.0 / best; }
static double model1(const Sol& S) { static int f = getenv("FAST") ? atoi(getenv("FAST")) : 0; return f ? simfast(S) : simulate(S); }
// in the model: the mean over a few nearby chips, so that an order does not lean on one exact window or latency
static double measure(const Sol& S, int reps, int tries) { if (!simmode) return timeit(reps, tries); static int soft = getenv("SOFT") ? atoi(getenv("SOFT")) : 0; double t = model1(S); if (!soft) return t;
  int p = PRF, l = LL; double u = t; PRF = p - 8; LL = l - 1; u += model1(S); PRF = p + 8; LL = l + 1; u += model1(S); if (soft > 1) { PRF = p - 12; LL = l; u += model1(S); PRF = p; LL = l; return u / 4; } PRF = p; LL = l; return u / 3; }
static void place(Sol& S) { for (int i = 0; i < (int)S.order.size(); i++) S.at[S.order[i]] = i; }
static void dump(const Sol& S, const vector<int>& reg, FILE* f) { fprintf(f, "# strides %d %d\n", strideA, strideB); for (int id : S.order) { const Op& o = ops[id]; int s = S.stage[id]; const char* n = s ? "  # next turn" : "";
    int r = o.dst >= 0 ? reg[o.dst] : 0, a = o.src[0] >= 0 ? reg[o.src[0]] : 0, b = o.src[1] >= 0 ? reg[o.src[1]] : 0; const char* v = o.vex3 ? "{vex3} " : "";
    switch (o.ty) { case LB: fprintf(f, "%svmovaps %d(%%rax), %%ymm%d%s\n", v, o.disp + s * strideB, r, n); break; case LSS: fprintf(f, "vbroadcastss %d(%%rdx), %%ymm%d%s\n", o.disp + s * strideA, r, n); break;
      case LSD: fprintf(f, "vbroadcastsd %d(%%rdx), %%ymm%d%s\n", o.disp + s * strideA, r, n); break; case SW: fprintf(f, "vpermilps $177, %%ymm%d, %%ymm%d\n", a, r); break;
      case ADD: if (o.mem) { fprintf(f, "%svaddps %d(%%rax), %%ymm%d, %%ymm%d%s\n", v, o.disp + s * strideB, a, r, n); break; } fprintf(f, "%svaddps %%ymm%d, %%ymm%d, %%ymm%d\n", v, b, a, r); break; case FMA: if (o.mem) { fprintf(f, "vfmadd231ps %d(%%rax), %%ymm%d, %%ymm%d%s\n", o.disp + s * strideB, a, 8 + o.acc, n); break; } fprintf(f, "vfmadd231ps %%ymm%d, %%ymm%d, %%ymm%d\n", b, a, 8 + o.acc); break; } } }
// move ops around until eight registers are enough
template <class UU> static bool repair(Sol& S, UU U) { int N = ops.size();
    int L = lack(S), L0 = L; long it = 0; vector<int> rr; for (; (L || !alloc(S, rr)) && it < 3000000; it++) { int i = U(N), dd = 1 + U(it & 1 ? 6 : 60); if (U(2)) dd = -dd; int j = i + dd, id = S.order[i]; char st = S.stage[id]; if (j < 0) { if (st) continue; j += N; S.stage[id] = 1; } else if (j >= N) { if (!st) continue; j -= N; S.stage[id] = 0; }
      S.order.erase(S.order.begin() + i); S.order.insert(S.order.begin() + j, id); place(S); int q = lack(S); if (q <= L + (U(50) == 0 ? U(3) : 0)) L = q; else { S.order.erase(S.order.begin() + j); S.order.insert(S.order.begin() + i, id); S.stage[id] = st; place(S); } }
    fprintf(stderr, "registers missing: %d, then %d after %ld moves\n", L0, L, it); return L == 0; }
// timing tests only: the i-th broadcast becomes a load that also needs a shuffle pipe
static void onew(int i) { for (int id : blockorder) if (ops[id].ty == LSS && i-- == 0) { ops[id].ty = SW; ops[id].mem = 1; return; } }
static double laid(const string& t, bool soft) { ops.clear(); blocks(t); int N = ops.size(); Sol S; S.at.resize(N); S.stage.assign(N, 0); S.order = blockorder; if ((int)S.order.size() != N) return 99; for (int i = 0; i < N; i++) S.at[S.order[i]] = i; vector<int> r; pref.clear(); if (!alloc(S, r)) return 99; return measure(S, 0, 0); }
struct Lay { vector<int> runs; vector<char> mp, ms, f; };
static string text(const Lay& L) { string o = "#"; int p = 0, s = 0, n = 0; map<int, int> num; auto idx = [&](int k) { auto it = num.find(k); if (it == num.end()) it = num.insert({k, n++}).first; return to_string(it->second); }; bool first = true; auto add = [&](const string& x) { if (!first) o += ' '; first = false; o += x; };
  for (int r : L.runs) { while (r--) { int k = p / 2; char e = "ab"[p % 2]; if (L.f[p]) e -= 32; add(string(L.mp[k] ? "Q" : "P") + idx(2 * k) + e); p++; } int k = s / 2; add(string(L.ms[k] ? "T" : "S") + idx(2 * k + 1) + "uv"[s % 2]); s++; } return o; }
static void layouts(int P, int Sn, double secs, int seed) { mt19937_64 R(seed); auto U = [&](int n) { return (int)(R() % n); }; auto F = [&]() { return (R() >> 11) * 0x1p-53; }; Lay L; L.runs.assign(2 * Sn, 0); for (int i = 0; i < 2 * P; i++) L.runs[(long)i * 2 * Sn / (2 * P)]++; L.mp.assign(P, 0); L.ms.assign(Sn, 0); L.f.assign(2 * P, 0); for (int i = 0; i < P; i += 2) L.mp[i] = 1;
  double cur = laid(text(L), true), best = cur; Lay B = L; long ev = 0; timespec a, b; clock_gettime(CLOCK_MONOTONIC, &a); for (;; ev++) { clock_gettime(CLOCK_MONOTONIC, &b); double el = b.tv_sec - a.tv_sec + 1e-9 * (b.tv_nsec - a.tv_nsec); if (el > secs) break; double T = T0 * (1 - el / secs) + 0.01; Lay Q = L; int m = 1 + U(3);
    while (m--) { int c = U(20); if (c < 7) { int i = U(2 * Sn), j = U(4) ? (i + (U(2) ? 1 : 2 * Sn - 1)) % (2 * Sn) : U(2 * Sn); if (Q.runs[i] && i != j) Q.runs[i]--, Q.runs[j]++; } else if (c < 11) Q.mp[U(P)] ^= 1; else if (c < 15) Q.ms[U(Sn)] ^= 1; else Q.f[U(2 * P)] ^= 1; }
    double v = laid(text(Q), true); if (v < cur + T * -log(F() + 1e-12)) { L = Q; cur = v; if (v < best) best = v, B = Q; } }
  printf("%.2f %s   (%ld layouts)\n", best, text(B).c_str(), ev); }
int main(int c, char** v) { if (string(v[1]) == "layouts") { simmode = true; if (getenv("T0")) T0 = atof(getenv("T0")); { auto g = [](const char* n, int& x) { if (getenv(n)) x = atoi(getenv(n)); }; g("PRF", PRF); g("LL", LL); g("EXT", EXT); g("RTD", RTD); } layouts(atoi(v[2]), atoi(v[3]), atof(v[4]), atoi(v[5])); return 0; } string spec = v[1]; double secs = atof(v[2]); int seed = atoi(v[3]); if (getenv("NOPAD")) padded = false; if (getenv("SIM")) simmode = true; if (getenv("T0")) T0 = atof(getenv("T0")); { auto g = [](const char* n, int& x) { if (getenv(n)) x = atoi(getenv(n)); }; g("PRF", PRF); g("LL", LL); g("POL", POL); g("SQ", SQ); g("DW", DW); g("NSQ", NSQ); g("XL", XL); g("FDW", FDW); g("EXT", EXT); g("ST", ST); g("PH", PH); g("WP", WP); g("WL", WL); g("WODD", WODD); g("WPOS", WPOS); g("WPOS2", WPOS2); g("WB", WB); g("FG", FG); g("WX", WX); g("WA", WA); g("WOP", WOP); g("LOP", LOP); g("DL", DL); g("NLIM", NLIM); g("WLIM", WLIM); g("LLIM", LLIM); g("GRP", GRP); g("PRST", PRST); g("RD", RD); g("RTD", RTD); g("FPD", FPD); g("BRK", BRK); } Sol S0; bool file = spec[0] == '@'; if (file) S0 = fromfile(spec.c_str() + 1); else if (spec[0] == '#') { blocks(spec); if (getenv("ONEW")) onew(atoi(getenv("ONEW"))); } else build(spec); int N = ops.size(); mt19937_64 R(seed); auto U = [&](int n) { return (int)(R() % n); }; auto F = [&]() { return (R() >> 11) * 0x1p-53; };
  code = (uint8_t*)mmap(0, 1 << 20, 7, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); posix_memalign((void**)&Bbuf, 4096, 1 << 16); posix_memalign((void**)&Abuf, 4096, 1 << 16); for (int i = 0; i < 1 << 14; i++) Abuf[i] = Bbuf[i] = 1e-3f * (i % 77);
  Abuf += 1024 + 512; turns = 131072 / strideB; /* 64 turns of 32 k or the like: the pointers stay put, so call overhead is spread thin */ if (!simmode) calibrate();
  Sol S; S.at.resize(N); S.stage.assign(N, 0); for (int i = 0; i < N; i++) S.order.push_back(i);
  if (file) { S = S0; if (getenv("TWICE")) { twice(S); N = ops.size(); } place(S);
    { int want = getenv("MIX") ? atoi(getenv("MIX")) : 0, got = 0; vector<int> cand; for (int i = 0; i < N; i++) if (ops[i].ty == LSS && ops[i].disp % 8 == 0 && !(ops[i].disp & 32)) cand.push_back(ops[i].disp); shuffle(cand.begin(), cand.end(), R);
      for (int a : cand) if (got < want) { got++; for (int row = 0; row < 2; row++) { int d = -1, e = -1; for (int i = 0; i < N; i++) if (ops[i].ty == LSS) { if (ops[i].disp == a + 32 * row) d = i; if (ops[i].disp == a + 32 * row + 4) e = i; }
        auto T = [&](int id) { return S.at[id] - N * S.stage[id]; }; if (T(d) > T(e)) { swap(S.order[S.at[d]], S.order[S.at[e]]); swap(S.stage[d], S.stage[e]); place(S); } ops[d].ty = LSD; ops[e].ty = SW; ops[e].src[0] = ops[d].dst; ops[e].disp = 0; reindex(); } } }
    { int left = getenv("PAIRS") ? atoi(getenv("PAIRS")) : 0; 
    // turn direct step pairs into Winograd pairs: two products become two sums and one product
    vector<int> cand; for (int i = 0; i < N; i++) if ((ops[i].ty == LSS || ops[i].ty == LSD) && ops[i].disp % 8 == 0 && !(ops[i].disp & 32)) { bool dir = true; for (int u : useops[ops[i].dst]) if (ops[u].ty == ADD) dir = false; if (dir) cand.push_back(ops[i].disp); }
    shuffle(cand.begin(), cand.end(), R); while (left-- > 0 && cand.size()) { int a = cand.back(); cand.pop_back(); 
      for (int row = 0; row < 2; row++) { int d = -1, e = -1; for (int i = 0; i < N; i++) { if (ops[i].ty == LSS && ops[i].disp == a + 32 * row) d = ops[i].dst; if (ops[i].ty == LSS && ops[i].disp == a + 32 * row + 4) e = ops[i].dst; if (ops[i].ty == LSD && ops[i].disp == a + 32 * row) { d = ops[i].dst; for (int u : useops[d]) if (ops[u].ty == SW) e = ops[u].dst; } }
        for (int f1 : vector<int>(useops[d])) for (int f2 : vector<int>(useops[e])) if (ops[f1].acc == ops[f2].acc && ops[f1].ty == FMA && ops[f2].ty == FMA) { int x = ops[f1].src[0] == d ? ops[f1].src[1] : ops[f1].src[0], y = ops[f2].src[0] == e ? ops[f2].src[1] : ops[f2].src[0], acc = ops[f1].acc; int u = nv++, w = nv++; pref.push_back(0); pref.push_back(0);
          int late = S.at[f1] - N * S.stage[f1] > S.at[f2] - N * S.stage[f2] ? f1 : f2, early = f1 + f2 - late; ops[early] = Op{ADD, u, {d, y}, 0, -1, 0}; ops[late] = Op{ADD, w, {e, x}, 0, -1, 0}; ops.push_back(Op{FMA, -1, {u, w}, 0, acc, 0}); int M = ops.size() - 1; S.stage.push_back(S.stage[late]); S.at.push_back(0); S.order.insert(S.order.begin() + S.at[late] + 1, M); N = ops.size(); reindex(); place(S); } } }
if (!repair(S, U)) return 1; }
  }
  else
  // legal start: steps in order, each column finished before the next is loaded
  { vector<int> o; vector<char> done(N, 0), have(nv, 0); while ((int)o.size() < N) { int pick = -1; for (int i = 0; i < N && pick < 0; i++) if (!done[i]) { bool ok = true; for (int k : ops[i].src) if (k >= 0 && !have[k]) ok = false; if (ok) pick = i; } done[pick] = 1; if (ops[pick].dst >= 0) have[ops[pick].dst] = 1; o.push_back(pick); } S.order = blockorder.size() ? blockorder : o; }
  place(S); vector<int> reg; if (!alloc(S, reg)) { if (getenv("NOREP") || !repair(S, U) || !alloc(S, reg)) { puts("no legal start"); return 1; } } emit(S, reg, 1); double cur = measure(S, 8, 5), best = cur; Sol B = S; auto bops = ops; uint64_t t0 = __rdtsc(); double hz = 0; { timespec a, b; clock_gettime(CLOCK_MONOTONIC, &a); uint64_t q = __rdtsc(); do clock_gettime(CLOCK_MONOTONIC, &b); while ((b.tv_sec - a.tv_sec) * 1e9 + b.tv_nsec - a.tv_nsec < 2e7); hz = (__rdtsc() - q) / 0.02; }
  // calibration: the same 60 disturbed orders everywhere (seeded), timed here or in the model
  if (getenv("CAL")) { Sol K = S; vector<int> rg; for (int c = 0; c < atoi(getenv("CAL")); c++) { mt19937_64 Z(1000 + c); auto V = [&](int n) { return (int)(Z() % n); }; Sol Q = K; static const int howmany[10] = {0, 2, 5, 10, 20, 40, 80, 150, 300, 800}; int m = getenv("CALM") ? 0 : howmany[c % 10];
      for (int z = 0, g = 0; z < m && g < 200000; g++) { int i = V(N), d = 1 + V(z & 1 ? 6 : 40); if (V(2)) d = -d; int j = i + d, id = Q.order[i]; char st = Q.stage[id]; if (j < 0) { if (st) continue; j += N; Q.stage[id] = 1; } else if (j >= N) { if (!st) continue; j -= N; Q.stage[id] = 0; }
        Q.order.erase(Q.order.begin() + i); Q.order.insert(Q.order.begin() + j, id); place(Q); if (alloc(Q, rg)) z++; else { Q.order.erase(Q.order.begin() + j); Q.order.insert(Q.order.begin() + i, id); Q.stage[id] = st; place(Q); } }
      alloc(Q, rg); double lo = 1e9, hi = 0; for (int rep = 0; rep < (simmode ? 1 : 6); rep++) { if (!simmode) { emit(Q, rg, 1); timeit(4, 2); } double t = measure(Q, 6, 12); lo = min(lo, t); hi = max(hi, t); } printf("CAL %s %d %d %.2f %.2f\n", spec.c_str(), c, m, lo, hi); } return 0; }
  long ev = 0, acc = 0; double start = cur; while (true) { double el = (__rdtsc() - t0) / hz; if (el > secs) break; double fr = el / secs, T = T0 * (1 - fr) * (1 - fr) + 0.01;
    Sol Q = S; auto sops = ops; bool touched = false; auto undo = [&]() { ops = sops; if (touched) reindex(); }; int m = 1 + U(3); for (int z = 0; z < m; z++) { int k = U(20); if (k == 0) { int i = U(N); if (ops[i].ty == LB || ops[i].ty == ADD) ops[i].vex3 ^= 1; } else if (k < 3) { int i = U(N); if (!ops[i].mem && (ops[i].ty == ADD || ops[i].ty == FMA)) swap(ops[i].src[0], ops[i].src[1]); }
      else if (k == 3 && nfold) { // give a folded vector the register of a loaded one, and fold that one instead
        int L = U(N), f = U(N); if (ops[L].ty != LB || !ops[f].mem) continue; int g = -1; for (int i = 0; i < N; i++) if (i != f && ops[i].mem && ops[i].disp == ops[f].disp) g = i; int v = ops[L].dst, da = ops[L].disp, db = ops[f].disp; if (g < 0 || useops[v].size() != 2) continue;
        int t0 = min(Q.at[f] - N * Q.stage[f], Q.at[g] - N * Q.stage[g]); vector<int> us = useops[v]; for (int c : us) { if (ops[c].src[0] == v) swap(ops[c].src[0], ops[c].src[1]); ops[c].src[1] = -1; ops[c].mem = 1; ops[c].disp = da; } for (int c : {f, g}) { ops[c].mem = 0; ops[c].disp = 0; ops[c].src[1] = v; }
        ops[L].disp = db; useops[v] = {f, g}; int p = t0 < 0 ? t0 + N : t0; int from = 0; while (Q.order[from] != L) from++; Q.order.erase(Q.order.begin() + from); if (from < p) p--; Q.order.insert(Q.order.begin() + p, L); Q.stage[L] = t0 < 0; place(Q); touched = true; }
      else if (k >= 4 && k < 11) { int i = U(N), d = 1 + U(k < 8 ? 10 : 60); int j = i + d; if (j >= N) continue; if (k < 5 && ops[Q.order[i]].ty == ops[Q.order[j]].ty) continue; swap(Q.order[i], Q.order[j]); }   // swap two, everyone else keeps their parity
      else if (k >= 15) { int i = U(N - 1), d = 1 + U(20); d = 2 * (1 + U(12)); if (U(2)) d = -d; int j = i + d; if (j < 0 || j > N - 2) continue; int a = Q.order[i], b = Q.order[i + 1]; Q.order.erase(Q.order.begin() + i, Q.order.begin() + i + 2); Q.order.insert(Q.order.begin() + j, b); Q.order.insert(Q.order.begin() + j, a); }
      else { int i = U(N), d = 1 + U(k < 11 ? 6 : 40); if (U(2)) d = -d; int j = i + d; int id = Q.order[i]; if (j < 0) { if (Q.stage[id] == 1) continue; j += N; Q.stage[id] = 1; } else if (j >= N) { if (Q.stage[id] == 0) continue; j -= N; Q.stage[id] = 0; }
        Q.order.erase(Q.order.begin() + i); Q.order.insert(Q.order.begin() + j, id); } }
    place(Q); vector<int> rg; bool ok = true; for (int i = 0; i < N && ok; i++) if (Q.stage[i] && ops[i].ty == FMA) ok = true; if (!alloc(Q, rg)) { undo(); continue; }
    emit(Q, rg, 1); double t = measure(Q, 3, 5); ev++; if (t < cur + T * -log(F() + 1e-12) * 0.3) { S = Q; cur = t; acc++; if (t < best) { double u = measure(Q, 8, 10); if (!simmode && u < best - 0.05) u = max(u, measure(Q, 8, 10)); if (u < best) { best = u; B = Q; bops = ops; } } } else undo();
    if (ev % 20000 == 0) { auto k = ops; ops = bops; reindex(); alloc(B, rg); emit(B, rg, 1); best = measure(B, 8, 14); ops = k; reindex(); } }
  ops = bops; reindex(); alloc(B, reg); emit(B, reg, 1); double fin = measure(B, 30, 30); printf("%s %-48s start %.2f best %.2f cycles per 16 k   (%ld timed, clock ratio %.3f, %d bytes)\n", padded ? "pad" : "raw", (spec + (getenv("TWICE") ? " TWICE" : "") + (getenv("PAIRS") ? string(" PAIRS ") + getenv("PAIRS") : "") + (getenv("MIX") ? string(" MIX ") + getenv("MIX") : "")).c_str(), start, fin, ev, tsc2core, codelen);
  if (c > 4) { FILE* f = fopen(v[4], "w"); dump(B, reg, f); fclose(f); } return 0; }
