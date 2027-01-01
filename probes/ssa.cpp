// ssa: kernels for N x N x N products with odd N (two vectors per row, zeros in the spare lanes) as a graph of operations; schedules are searched on the chip.
// usage: ssa N GROUPS PAIRS WIDE SECONDS SEED [leader.so] [start.txt]      GROUPS like 4,4,4,1; PAIRS per group like 4,4,4,0; WIDE 1: one 8 byte broadcast per pair
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <map>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>
#include <x86intrin.h>
using namespace std;
enum T { BC32, BC64, LD, MLD, ST, ADD, SUB, MUL, FMA, FMS, PIL, P2F, PAL, BLD, STX, PSUB, CGT, POR, KSET, STS, FNM, SHPD, MSH, PTEST, SHPS, ZERO, FMX, MSL, NTYPES };
static_assert(NTYPES == 28, "one name per operation type");
struct Op { T t; int d = -1, a = -1, b = -1, c = -1; int base = -1, off = 0; int imm = 0; bool mem = false; vector<int> dep; int g = -1, ix = -1; }; // d = result value; a, b, c sources; mem: source b in memory
static vector<Op> P; static int NV; static int N, W; static vector<int> gs, gp, gend; static bool imported = false, grouped = false; static int framex = 0;
enum { bA, bB, bC, bP, bK }; // address spaces: A, B, C, stack, constants
static int val() { return NV++; }
static int add(Op o) { P.push_back(o); return P.back().d; }
static int ld(int base, int off, T t = LD) { Op o{t}; o.d = val(); o.base = base; o.off = off; o.mem = true; return add(o); }
static map<int, int> stored; // stack offset -> op that writes it
static void st(int v, int base, int off) { Op o{ST}; o.a = v; o.base = base; o.off = off; P.push_back(o); if (base == bP) stored[off] = P.size() - 1; }
static int bin(T t, int a, int b) { Op o{t}; o.d = val(); o.a = a; o.b = b; return add(o); }
static int binm(T t, int a, int base, int off) { Op o{t}; o.d = val(); o.a = a; o.mem = true; o.base = base; o.off = off; if (base == bP) o.dep.push_back(stored[off]); return add(o); }
static int fma(T t, int acc, int a, int b) { Op o{t}; o.d = val(); o.a = a; o.b = b; o.c = acc; return add(o); } // acc + a*b (FMA) or a*b - acc (FMS)
static int fmam(int acc, int a, int base, int off) { Op o{FMA}; o.d = val(); o.a = a; o.mem = true; o.base = base; o.off = off; o.c = acc; if (base == bP) o.dep.push_back(stored[off]); return add(o); }
static int sh(T t, int a, int b, int imm) { Op o{t}; o.d = val(); o.a = a; o.b = b; o.imm = imm; return add(o); }
static int ldp(int off) { Op o{LD}; o.d = val(); o.base = bP; o.off = off; o.mem = true; o.dep.push_back(stored[off]); return add(o); }
static void build() {
  P.clear(); NV = 0; stored.clear(); gend.clear(); auto A = [&](int i, int k) { return 4 * (N * i + k); }; auto Bo = [&](int k, int v) { return 4 * (N * k + 8 * v); }; auto C = [&](int i, int v) { return 4 * (N * i + 8 * v); }; auto Po = [&](int k, int v) { return 64 * k + 32 * v; };
  int pm = *max_element(gp.begin(), gp.end()); vector<vector<int>> bv(N, vector<int>(2, -1)); int eta[2] = {-1, -1}; int mask = ld(bK, 0); vector<vector<int>> uw(N, vector<int>(2, -1)); int S = -1, SL = -1; bool seen = false; const int EO = 64 * N;
  // B rows: loaded, the pair rows mixed for the wide form, kept on the stack; eta on the way
  auto load_plain = [&](int k) { for (int v = 0; v < 2; v++) { int x; if (v) { Op o{MLD}; o.d = val(); o.a = mask; o.base = bB; o.off = Bo(k, 1); o.mem = true; x = add(o); } else x = ld(bB, Bo(k, 0)); bv[k][v] = x; } };
  auto get_pair = [&](int j) { int k1 = 2 * j, k2 = k1 + 1; load_plain(k1); load_plain(k2); for (int v = 0; v < 2; v++) { int b1 = bv[k1][v], b2 = bv[k2][v]; if (W) { int u = sh(BLD, b2, b1, 0xAA), w = sh(BLD, b1, b2, 0xAA); uw[k1][v] = u; uw[k2][v] = w; } else { uw[k1][v] = b1; uw[k2][v] = b2; } st(uw[k1][v], bP, Po(k1, v)); st(uw[k2][v], bP, Po(k2, v)); eta[v] = j ? fma(FMA, eta[v], uw[k1][v], uw[k2][v]) : bin(MUL, uw[k1][v], uw[k2][v]); } };
  auto get_plain = [&](int k) { load_plain(k); for (int v = 0; v < 2; v++) st(bv[k][v], bP, Po(k, v)); };
  // which steps are pairs differs between groups only in their number: groups with fewer pairs take pair rows as plain steps, which the wide form cannot do; so all groups with pairs use pm pairs, the others none
  int row = 0; bool first = true;
  for (int j = 0; j < pm; j++) get_pair(j); st(eta[0], bP, EO); st(eta[1], bP, EO + 32); for (int k = 2 * pm; k < N; k++) get_plain(k);
  for (size_t g = 0; g < gs.size(); g++) { const size_t from = P.size(); int R = gs[g], p = gp[g]; vector<vector<int>> acc(R, vector<int>(2, -1)); 
    auto plain = [&](int k) { bool have = false; (void)first; int b[2]; bool memf = R == 1;
      for (int v = 0; v < 2; v++) b[v] = have ? bv[k][v] : memf ? -1 : ldp(Po(k, v));
      for (int r = 0; r < R; r++) { int a = ld(bA, A(row + r, k), BC32); for (int v = 0; v < 2; v++) { int& q = acc[r][v]; if (b[v] < 0) q = q < 0 ? binm(MUL, a, bP, Po(k, v)) : fmam(q, a, bP, Po(k, v)); else q = q < 0 ? bin(MUL, a, b[v]) : fma(FMA, q, a, b[v]); } } };
    auto pair = [&](int j) { int k1 = 2 * j, k2 = k1 + 1; int x[2], y[2]; for (int v = 0; v < 2; v++) x[v] = ldp(Po(k1, v)), y[v] = ldp(Po(k2, v)); int e[2] = {-1, -1}; if (acc[0][0] < 0) e[0] = ldp(EO), e[1] = ldp(EO + 32);
      for (int r = 0; r < R; r++) { int a, s; if (W) { a = ld(bA, A(row + r, k1), BC64); s = sh(PIL, a, -1, 0xB1); } else { s = ld(bA, A(row + r, k1), BC32); a = ld(bA, A(row + r, k2), BC32); }
        for (int v = 0; v < 2; v++) { int D = bin(ADD, a, x[v]), E = bin(ADD, s, y[v]); acc[r][v] = acc[r][v] < 0 ? fma(FMS, e[v], D, E) : fma(FMA, acc[r][v], D, E); } } };
    // pairs and plain steps in turns
    if (!p) { for (int k = 0; k < N; k++) { if (W && k < 2 * pm) { // mixed rows: undo by a blend
            if (k & 1) continue; int k2 = k + 1; if (R == 1) { for (int v = 0; v < 2; v++) { // one row: the two products of a mixed pair with a broadcast pair: sum a1*b1 + a2*b2 = (a2 a1 ..)*U' ..: U = (b2 b1 b2 ..), W = (b1 b2 b1 ..): a1*b1 + a2*b2 = s1*W + s2*U with s1 = (a1 a2 ..), s2 = (a2 a1 ..)
                  } int a = ld(bA, A(row, k), BC64), s = sh(PIL, a, -1, 0xB1); for (int v = 0; v < 2; v++) { int& q = acc[0][v]; q = q < 0 ? binm(MUL, a, bP, Po(k2, v)) : fmam(q, a, bP, Po(k2, v)); q = fmam(q, s, bP, Po(k, v)); } }
            else { int x[2], y[2]; for (int v = 0; v < 2; v++) x[v] = ldp(Po(k, v)), y[v] = ldp(Po(k2, v)); for (int r = 0; r < R; r++) { int a = ld(bA, A(row + r, k), BC64), s = sh(PIL, a, -1, 0xB1); for (int v = 0; v < 2; v++) { int& q = acc[r][v]; q = q < 0 ? bin(MUL, a, y[v]) : fma(FMA, q, a, y[v]); q = fma(FMA, q, s, x[v]); } } } }
          else plain(k); } }
    else { int k = 2 * pm, j = 0; int nk = N - 2 * pm; double due = 0; while (j < pm || k < N) { if (j < pm) pair(j++); due += (double)nk / pm; while (k < N && (due >= 1 - 1e-9 || j == pm)) { plain(k++); due -= 1; } } }
    first = false; int s0 = S; S = -1; (void)s0; const int SO = 64 * N + 64;
    for (int r = 0; r < R; r++) { int i = row + r, r0 = acc[r][0], r1 = acc[r][1]; if (p) { int x = sh(P2F, r1, r1, 0x11); x = sh(PIL, x, -1, 0xFF); r0 = bin(SUB, r0, x); r1 = bin(SUB, r1, x); S = S < 0 ? bin(MUL, x, x) : fma(FMA, S, x, x); }
      st(r0, bC, C(i, 0)); if (i < N - 1) st(r1, bC, C(i, 1)); else { int t = sh(P2F, r0, r1, 0x21); t = sh(PAL, r1, t, 4 * (N - 12)); st(t, bC, 4 * (N * i + N - 8)); } }
    if (p) { if (seen) S = binm(ADD, S, bP, SO); seen = true; bool more = false; for (size_t h = g + 1; h < gs.size(); h++) more |= gp[h] > 0; if (more) st(S, bP, SO); else SL = S; }
    for (size_t i = from; i < P.size(); i++) P[i].g = g, P[i].ix = i - from; gend.push_back(P.size() - from);
    row += R; }
  S = SL;
  // guard on squares: see genodd.py
  int e0 = ldp(EO), e1 = ldp(EO + 32); int E = bin(MUL, e0, e0); E = fma(FMA, E, e1, e1); int d = bin(PSUB, E, S); int hi = binm(CGT, d, bK, 32); int big = binm(CGT, S, bK, 64); int nl = ld(bK, 96); int lo = bin(CGT, nl, d); lo = bin(POR, lo, big); { Op o{KSET}; o.a = hi; o.b = lo; P.push_back(o); }
  // stores to C that overlap keep their order
  for (size_t i = 0; i < P.size(); i++) if (P[i].base == bB || P[i].base == bC) P.back().dep.push_back(i); // KSET takes over esi and edx
  int last = -1; vector<pair<int, int>> cs; for (size_t i = 0; i < P.size(); i++) if (P[i].t == ST && P[i].base == bC) { for (auto& q : cs) if (abs(q.first - P[i].off) < 32) P[i].dep.push_back(q.second); cs.push_back({P[i].off, (int)i}); } (void)last;
}
// rolling rows: SL slots, every slot has its own row; all active rows take the same step of B at the same time, the steps go round in a cycle, a slot whose row has had all steps starts the next row at once
static string pat; static vector<int> offs; static int memy = 0, inpl = 1; // memy: bits of the pairs whose second row is read from memory (bit 30: also after the first cycle); inpl: full vectors of B are read in place
static int fmsm(int D, int E, int off) { Op o{FMS}; o.d = val(); o.a = D; o.b = E; o.mem = true; o.base = bP; o.off = off; o.dep.push_back(stored[off]); return add(o); } // D * E - memory
static void build_roll() {
  P.clear(); NV = 0; stored.clear(); gend.clear(); const int VN = (N + 7) / 8, tail = N - 8 * (VN - 1), SLN = offs.size(); auto A = [&](int i, int k) { return 4 * (N * i + k); }; auto Bo = [&](int k, int v) { return 4 * (N * k + 8 * v); }; auto C = [&](int i, int v) { return 4 * (N * i + 8 * v); }; auto Po = [&](int k, int v) { return 32 * (VN * k + v); };
  const int EO = 32 * VN * N, GO = EO + 32 * VN; auto inb = [&](int v) { return inpl && (v < VN - 1 || tail == 8); }; auto getp = [&](int k, int v) { return inb(v) ? ld(bB, Bo(k, v)) : ldp(Po(k, v)); }; auto addm = [&](int a, int k, int v) { return inb(v) ? binm(ADD, a, bB, Bo(k, v)) : binm(ADD, a, bP, Po(k, v)); }; vector<pair<bool, int>> Un; int np = 0, nk = 0; for (char ch : pat) np += ch == 'P'; { int j = 0, k = 2 * np; for (char ch : pat) if (ch == 'P') Un.push_back({true, j++}); else Un.push_back({false, k++}); nk = k; } if (nk != N) { puts("pattern does not cover the steps"); exit(2); } const int c = Un.size();
  int mask = VN > 2 ? -1 : ld(bK, 0); vector<int> eta(VN, -1); int lastp = -1; for (int u = 0; u < c; u++) if (Un[u].first) lastp = u; int S = -1; vector<int> gst;
  struct Row { int i = -1, done = 0; bool late = false; vector<int> acc; }; vector<Row> sl(SLN); int next = 0, left = N; bool seen = false; int curg = 0, base = 0; auto tag = [&](size_t from, int g, int ix0) { for (size_t i = from; i < P.size(); i++) P[i].g = g, P[i].ix = ix0 + (i - from); };
  const bool remask = VN > 2; auto getb = [&](int k, int v) { if (remask && v == VN - 1 && tail < 8) mask = ld(bK, 0); if (v < VN - 1 || tail == 8) return ld(bB, Bo(k, v)); Op o{MLD}; o.d = val(); o.a = mask; o.base = bB; o.off = Bo(k, v); o.mem = true; return add(o); };
  for (int u = 0; left > 0; u++) { auto [isp, id] = Un[u % c]; const int g = u / c, k1 = isp ? 2 * id : id, k2 = k1 + 1; size_t from = P.size(); vector<int> x(VN), y(VN, -1), e(VN, -1); bool starts = false; for (int s = 0; s < SLN; s++) if (sl[s].i < 0 && u >= offs[s] && next < N) { sl[s] = Row{next++, 0, u <= lastp, vector<int>(VN, -1)}; if (!sl[s].late) starts = true; }
    if (u < c) { for (int v = 0; v < VN; v++) { x[v] = getb(k1, v); if (!inb(v)) st(x[v], bP, Po(k1, v)); if (isp) { y[v] = getb(k2, v); if (!inb(v)) st(y[v], bP, Po(k2, v)); eta[v] = eta[v] < 0 ? bin(MUL, x[v], y[v]) : fma(FMA, eta[v], x[v], y[v]); if (memy >> id & 1) y[v] = -1; } } if (u == lastp) for (int v = 0; v < VN; v++) st(eta[v], bP, EO + 32 * v); }
    else for (int v = 0; v < VN; v++) { x[v] = getp(k1, v); if (isp && !((memy >> 30 & 1) && (memy >> id & 1))) y[v] = getp(k2, v); }
    tag(from, g, u % c * 1000); 
    for (int s = 0; s < SLN; s++) { Row& r = sl[s]; if (r.i < 0) continue; from = P.size(); bool fresh = r.done == 0;
      if (isp) { int s1 = ld(bA, A(r.i, k1), BC32), a2 = ld(bA, A(r.i, k2), BC32); for (int v = 0; v < VN; v++) { int D = bin(ADD, a2, x[v]), E = y[v] < 0 ? addm(s1, k2, v) : bin(ADD, s1, y[v]); r.acc[v] = fresh ? (r.late ? bin(MUL, D, E) : fmsm(D, E, EO + 32 * v)) : fma(FMA, r.acc[v], D, E); } }
      else { int a = ld(bA, A(r.i, k1), BC32); for (int v = 0; v < VN; v++) { if (!fresh) r.acc[v] = fma(FMA, r.acc[v], a, x[v]); else if (r.late) r.acc[v] = bin(MUL, a, x[v]); else { int e0 = ldp(EO + 32 * v); Op o{FMS}; o.d = val(); o.a = a; o.b = x[v]; o.c = e0; r.acc[v] = add(o); } } }
      r.done++; tag(from, g, u % c * 1000 + 100 * (s + 1));
      if (r.done == c) { from = P.size(); int L = r.acc[VN - 1], X = sh(P2F, L, L, 0x11); X = sh(PIL, X, -1, 0xFF); left--; { Op o{STS}; o.a = X; o.base = bP; o.off = GO + 4 * r.i; P.push_back(o); gst.push_back(P.size() - 1); }
        for (int v = 0; v < VN; v++) { int q = X; if (r.late) q = binm(ADD, X, bP, EO + 32 * v); r.acc[v] = bin(SUB, r.acc[v], q); } int i = r.i; for (int v = 0; v < VN - 1; v++) st(r.acc[v], bC, C(i, v));
        if (i < N - 1 || tail == 8) st(r.acc[VN - 1], bC, C(i, VN - 1)); else { int t = sh(P2F, r.acc[VN - 2], r.acc[VN - 1], 0x21); if (tail < 4) t = sh(PAL, t, r.acc[VN - 2], 4 * tail); else if (tail > 4) t = sh(PAL, r.acc[VN - 1], t, 4 * (tail - 4)); st(t, bC, 4 * (N * i + N - 8)); }
        r.i = -1; tag(from, g, u % c * 1000 + 100 * (s + 1) + 50); } } }
  { auto g8 = [&](int off) { Op o{LD}; o.d = val(); o.base = bP; o.off = off; o.mem = true; o.dep = gst; o.imm = 1; return add(o); }; for (int k = 0; k < N; k += 8) { int o = min(k, max(0, N - 8)); int q = g8(GO + 4 * o); S = S < 0 ? bin(MUL, q, q) : fma(FMA, S, q, q); } int t = sh(P2F, S, S, 0x01); S = bin(ADD, S, t); t = sh(PIL, S, -1, 0x4E); S = bin(ADD, S, t); t = sh(PIL, S, -1, 0xB1); S = bin(ADD, S, t); } int E = -1; for (int v = 0; v < VN; v++) { int e0 = ldp(EO + 32 * v); E = v ? fma(FMA, E, e0, e0) : bin(MUL, e0, e0); } int d = bin(PSUB, E, S); int hi = binm(CGT, d, bK, 32); int big = binm(CGT, S, bK, 64); int nl = ld(bK, 96); int lo = bin(CGT, nl, d); lo = bin(POR, lo, big); { Op o{KSET}; o.a = hi; o.b = lo; P.push_back(o); }
  for (size_t i = 0; i < P.size(); i++) if (P[i].base == bB || P[i].base == bC) P.back().dep.push_back(i); vector<pair<int, int>> cs; for (size_t i = 0; i < P.size(); i++) if (P[i].t == ST && P[i].base == bC) { for (auto& q : cs) if (abs(q.first - P[i].off) < 32) P[i].dep.push_back(q.second); cs.push_back({P[i].off, (int)i}); }
  (void)curg; (void)base; }
// a graph from a file: count, then lines TYPE d a b c base offset imm mem, in a first order that fits the registers
static void build_file(const char* name) { static const char* nm[] = {"BC32", "BC64", "LD", "MLD", "ST", "ADD", "SUB", "MUL", "FMA", "FMS", "PIL", "P2F", "PAL", "BLD", "STX", "PSUB", "CGT", "POR", "KSET", "STS", "FNM", "SHPD", "MSH", "PTEST", "SHPS", "ZERO", "FMX", "MSL"}; const int NT = 28;
  ifstream f(name); string h; getline(f, h); int n = atoi(h.c_str()); bool tags = h.find('T') != string::npos; imported = true; map<int, int> id; auto v = [&](int x) { if (x < 0) return -1; if (!id.count(x)) id[x] = NV++; return id[x]; };
  for (int i = 0; i < n; i++) { string t; int d, a, b, c, base, off, imm, mem; f >> t >> d >> a >> b >> c >> base >> off >> imm >> mem; int k = 0; while (k < NT && t != nm[k]) k++; if (k == NT) { puts("unknown operation"); exit(1); } Op o{(T)k}; o.a = v(a); o.b = v(b); o.c = v(c); o.d = v(d); o.base = base; o.off = off; o.imm = imm; o.mem = mem; if (tags) { f >> o.g >> o.ix; if (o.g >= 0) grouped = true; } if (base == bP) framex = max(framex, off + 32);
    P.push_back(o); }
  auto size = [](const Op& o) { return o.t == BC32 || o.t == STS ? 4 : o.t == BC64 ? 8 : 32; };
  for (size_t i = 0; i < P.size(); i++) if (P[i].base == bC || P[i].base == bP) for (size_t j = 0; j < i; j++) if (P[j].base == P[i].base && (P[i].t == ST || P[j].t == ST) && P[j].off < P[i].off + size(P[i]) && P[i].off < P[j].off + size(P[j])) P[i].dep.push_back(j); }
// ---- encoding
struct Code { vector<uint8_t> b; void u8(int x) { b.push_back(x); } void u32(int x) { for (int i = 0; i < 4; i++) u8(x >> (8 * i)); } };
static const int AB = 3; // bases of 256 bytes
struct Mem { int reg, disp; };
static Mem addr(int base, int off) { static const int ra[3] = {7, 8, 9}, rp[3] = {1, 10, 11}; if (base == bA) { int k = min(off / 256, 2); return {ra[k], off - 256 * k - 128}; } if (base == bP) { int k = min(off / 256, 2); return {rp[k], off - 256 * k - 128}; } if (base == bB) return {6, off}; if (base == bC) return {2, off}; return {0, off}; }
static int longer = 0; // 1: three byte prefix where two would do, 2: four byte displacement: same instruction, other length
static vector<char> pads, bestpads; // per operation
static void vex(Code& c, int map, int pp, int w, int L, int op, int reg, int vvvv, int rm, bool mem, int base, int off, int imm = -1) {
  int R = reg >> 3 & 1, B; Mem m{0, 0}; if (mem) { m = addr(base, off); B = m.reg >> 3 & 1; } else B = rm >> 3 & 1; int v = vvvv < 0 ? 15 : (~vvvv & 15);
  if (map == 1 && !w && !B && !(longer & 1)) { c.u8(0xC5); c.u8((!R) << 7 | v << 3 | L << 2 | pp); } else { c.u8(0xC4); c.u8((!R) << 7 | 1 << 6 | (!B) << 5 | map); c.u8(w << 7 | v << 3 | L << 2 | pp); }
  c.u8(op); if (!mem) c.u8(0xC0 | (reg & 7) << 3 | (rm & 7)); else { bool s = m.disp >= -128 && m.disp < 128 && !(longer & 2); bool z = m.disp == 0 && (m.reg & 7) != 5 && !(longer & 2); c.u8((z ? 0 : s ? 0x40 : 0x80) | (reg & 7) << 3 | (m.reg & 7)); if ((m.reg & 7) == 4) c.u8(0x24); if (!z) { if (s) c.u8(m.disp); else c.u32(m.disp); } }
  if (imm >= 0) c.u8(imm); }
static bool alloc(const vector<int>& o, vector<int>& reg, int pol, vector<int>* pos = nullptr) { // registers in order; false when 16 are not enough
  static vector<int> last; last.assign(NV, -1); for (size_t i = 0; i < o.size(); i++) { const Op& q = P[o[i]]; for (int x : {q.a, q.b, q.c}) if (x >= 0) last[x] = i; }
  reg.assign(NV, -1); int freeAt[16]; int own[16]; for (int i = 0; i < 16; i++) freeAt[i] = -100 + i, own[i] = -1;
  for (size_t i = 0; i < o.size(); i++) { const Op& q = P[o[i]]; for (int x : {q.a, q.b, q.c}) if (x >= 0 && last[x] == (int)i && reg[x] >= 0 && own[reg[x]] == x) { own[reg[x]] = -1; freeAt[reg[x]] = i; }
    if (q.d < 0) continue; if (q.t == FMA || q.t == FNM) { int r = reg[q.c]; if (last[q.c] != (int)i) return false; if (own[r] != -1) return false; reg[q.d] = r; own[r] = q.d; continue; }
    if (q.t == FMS || q.t == FMX) { int r = -1; for (int x : {q.a, q.b, q.c}) if (x >= 0 && last[x] == (int)i && own[reg[x]] == -1) { r = reg[x]; break; } if (r < 0) return false; reg[q.d] = r; own[r] = q.d; continue; }
    int best = -1; for (int r = 0; r < 16; r++) if (own[r] < 0) { if (best < 0) { best = r; continue; } if (pol == 1 && freeAt[r] < freeAt[best]) best = r; if (pol == 2 && freeAt[r] > freeAt[best]) best = r; } if (best < 0) return false; reg[q.d] = best; own[best] = q.d; }
  return true; }
static vector<int> at; // where each operation's bytes start
static bool emit0(const vector<int>& o, int pol, Code& c, string* txt = nullptr) { at.clear(); static vector<int> R; if (!alloc(o, R, pol)) return false; char s[200]; static const char* bn[5] = {"A", "B", "C", "P", "K"};
  if (pads.size() != P.size()) pads.assign(P.size(), 0);
  for (int id : o) { longer = pads[id]; at.push_back(c.b.size()); const Op& q = P[id]; auto r = [&](int v) { return v < 0 ? -1 : R[v]; }; int d = r(q.d), a = r(q.a), b = r(q.b); auto say = [&](const char* m, const string& ops) { if (txt) { snprintf(s, sizeof s, "%s %s\n", m, ops.c_str()); *txt += s; } }; auto y = [&](int x) { return "%ymm" + to_string(x); }; auto M = [&]() { return string(bn[q.base]) + "(" + to_string(q.off) + ")"; };
    auto rm = [&](const char* m, int map, int pp, int op, int imm = -1) { vex(c, map, pp, 0, 1, op, d, a, b, q.mem, q.base, q.off, imm); say(m, (imm >= 0 ? "$" + to_string(imm) + "," : "") + (q.mem ? M() : y(b)) + "," + y(a) + "," + y(d)); };
    switch (q.t) { case BC32: vex(c, 2, 1, 0, 1, 0x18, d, -1, 0, true, q.base, q.off); say("vbroadcastss", M() + "," + y(d)); break; case BC64: vex(c, 2, 1, 0, 1, 0x19, d, -1, 0, true, q.base, q.off); say("vbroadcastsd", M() + "," + y(d)); break;
      case LD: { bool al = q.base >= bP && !q.imm && !(q.off & 31); vex(c, 1, 0, 0, 1, al ? 0x28 : 0x10, d, -1, 0, true, q.base, q.off); say(al ? "vmovaps" : "vmovups", M() + "," + y(d)); break; } case MLD: vex(c, 2, 1, 0, 1, 0x2C, d, a, 0, true, q.base, q.off); say("vmaskmovps", M() + "," + y(a) + "," + y(d)); break;
      case ST: { bool al = q.base >= bP && !(q.off & 31); vex(c, 1, 0, 0, 1, al ? 0x29 : 0x11, a, -1, 0, true, q.base, q.off); say(al ? "vmovaps" : "vmovups", y(a) + "," + M()); break; }
      case ADD: { int A = a, B = b; if (!q.mem && B > 7 && A < 8) swap(A, B); vex(c, 1, 0, 0, 1, 0x58, d, A, B, q.mem, q.base, q.off); say("vaddps", (q.mem ? M() : y(B)) + "," + y(A) + "," + y(d)); break; } case SUB: rm("vsubps", 1, 0, 0x5C); break;
      case MUL: { int A = a, B = b; if (!q.mem && B > 7 && A < 8) swap(A, B); vex(c, 1, 0, 0, 1, 0x59, d, A, B, q.mem, q.base, q.off); say("vmulps", (q.mem ? M() : y(B)) + "," + y(A) + "," + y(d)); break; }
      case FMA: vex(c, 2, 1, 0, 1, 0xB8, d, a, b, q.mem, q.base, q.off); say("vfmadd231ps", (q.mem ? M() : y(b)) + "," + y(a) + "," + y(d)); break;
      case FNM: vex(c, 2, 1, 0, 1, 0xBC, d, a, b, q.mem, q.base, q.off); say("vfnmadd231ps", (q.mem ? M() : y(b)) + "," + y(a) + "," + y(d)); break;
      case SHPD: rm("vshufpd", 1, 1, 0xC6, q.imm); break; case SHPS: rm("vshufps", 1, 0, 0xC6, q.imm); break; case ZERO: vex(c, 1, 0, 0, 0, 0x57, d, d & 7, d & 7, false, 0, 0); say("vxorps", "%xmm" + to_string(d & 7) + ",%xmm" + to_string(d & 7) + ",%xmm" + to_string(d)); break; case MSH: vex(c, 1, 2, 0, 1, 0x16, d, -1, a, false, 0, 0); say("vmovshdup", y(a) + "," + y(d)); break;
      case PTEST: vex(c, 2, 1, 0, 1, 0x17, a, -1, 0, true, q.base, q.off); say("vptest", M() + "," + y(a)); break;
      case FMX: { int o = d == a ? b : a; vex(c, 2, 1, 0, 1, 0xA8, d, o, 0, true, q.base, q.off); say("vfmadd213ps", M() + "," + y(o) + "," + y(d)); break; } case MSL: vex(c, 1, 2, 0, 1, 0x12, d, -1, a, q.mem, q.base, q.off); say("vmovsldup", (q.mem ? M() : y(a)) + "," + y(d)); break;
      case STS: vex(c, 1, 2, 0, 0, 0x11, a, -1, 0, true, q.base, q.off); say("vmovss", "%xmm" + to_string(a) + "," + M()); break;
      case FMS: { if (q.mem) { vex(c, 2, 1, 0, 1, 0xAA, d, d == a ? b : a, 0, true, q.base, q.off); say("vfmsub213ps", M() + "," + y(d == a ? b : a) + "," + y(d)); break; } if (d == r(q.c)) { vex(c, 2, 1, 0, 1, 0xBA, d, a, b, false, 0, 0); say("vfmsub231ps", y(b) + "," + y(a) + "," + y(d)); break; } int other = d == a ? b : a; vex(c, 2, 1, 0, 1, 0xAA, d, other, r(q.c), false, 0, 0); say("vfmsub213ps", y(r(q.c)) + "," + y(other) + "," + y(d)); break; }
      case PIL: vex(c, 3, 1, 0, 1, 0x04, d, -1, a, false, 0, 0, q.imm); say("vpermilps", "$" + to_string(q.imm) + "," + y(a) + "," + y(d)); break; case P2F: rm("vperm2f128", 3, 1, 0x06, q.imm); break; case PAL: rm("vpalignr", 3, 1, 0x0F, q.imm); break; case BLD: rm("vblendps", 3, 1, 0x0C, q.imm); break;
      case PSUB: rm("vpsubd", 1, 1, 0xFA); break; case CGT: rm("vpcmpgtd", 1, 1, 0x66); break; case POR: rm("vpor", 1, 1, 0xEB); break;
      case KSET: // vmovmskps hi -> r8d is taken by A: use esi (B is done) and edx
        vex(c, 1, 0, 0, 1, 0x50, 6, -1, a, false, 0, 0); vex(c, 1, 0, 0, 1, 0x50, 2, -1, b, false, 0, 0); say("vmovmskps", y(a) + ",%esi"); say("vmovmskps", y(b) + ",%edx"); break; default: abort(); } }
  longer = 0; return true; }
// layout: the chip keeps decoded instructions in packs of up to 8 that belong to one 64 byte block and hands out one pack per cycle; so every block gets exactly PER instructions, made longer by three byte prefixes, four byte displacements and (harmless) segment prefixes
static int PER = 0; static vector<char> segs;
static bool emit(const vector<int>& o, int pol, Code& c, string* txt = nullptr) { if (!PER) return emit0(o, pol, c, txt);
  static vector<char> zero, all; const int n = o.size(); zero.assign(P.size(), 0); vector<int> l[4]; for (int f = 0; f < 4; f++) { Code t; pads.assign(P.size(), f); if (!emit0(o, pol, t)) return false; l[f].resize(n); for (int i = 0; i < n; i++) l[f][i] = (i + 1 < n ? at[i + 1] : (int)t.b.size()) - at[i]; }
  pads.assign(P.size(), 0); segs.assign(P.size(), 0); vector<int> tail(n, 0); // bytes of padding after a block that cannot be filled
  for (int i = 0; i < n;) { int k = 0, sum = 0; while (i + k < n && k < PER && sum + l[0][i + k] <= 64) sum += l[0][i + k], k++; int need = 64 - sum; if (i + k >= n) break;
    for (int j = i; j < i + k && need > 0; j++) { int g = l[2][j] - l[0][j]; if (g > 0 && g <= need) pads[o[j]] |= 2, need -= g; }
    for (int j = i; j < i + k && need > 0; j++) { int g = l[1][j] - l[0][j]; if (g > 0 && g <= need) pads[o[j]] |= 1, need -= g; }
    for (int r = 0; r < 3; r++) for (int j = i; j < i + k && need > 0; j++) segs[o[j]]++, need--;
    if (need > 0) return false; i += k; }
  Code t; if (!emit0(o, pol, t, txt)) return false; for (int i = 0; i < n; i++) { for (int r = 0; r < segs[o[i]]; r++) c.u8(0x3E); int e = i + 1 < n ? at[i + 1] : t.b.size(); c.b.insert(c.b.end(), t.b.begin() + at[i], t.b.begin() + e); } return true; }
alignas(64) static uint32_t K[32]; static void* slowp; static long slows;
extern "C" void slowf(const float*, const float*, float*) { slows++; }
static void consts() { if (imported) { for (int i = 0; i < 8; i++) K[i] = 0x39000000, K[8 + i] = 0x78000000; return; } for (int i = 0; i < 8; i++) { K[i] = i < (N % 8 ? N % 8 : 8) ? ~0u : 0; K[8 + i] = 28u << 23; K[16 + i] = (127u + 110) << 23; K[24 + i] = -(28 << 23); } }
static uint8_t* wrap(uint8_t* w, const Code& body) { // whole function around the vector part
  Code c; auto by = [&](initializer_list<int> l) { for (int x : l) c.u8(x); };
  if (imported) { const int fr = (max(32 * ((N + 7) / 8) * (N + 1), framex) + 191) & ~63; by({0x4C, 0x8D, 0x9C, 0x24}); c.u32(-fr); by({0x49, 0x83, 0xE3, 0xC0, 0x49, 0x8D, 0x8B}); c.u32(128); by({0x4D, 0x8D, 0x93}); c.u32(384); by({0x4D, 0x8D, 0x9B}); c.u32(640); by({0x48, 0x81, 0xEC}); c.u32(fr + 64); by({0x48, 0xB8}); uint64_t k = (uint64_t)K; for (int i = 0; i < 8; i++) c.u8(k >> (8 * i)); by({0x4C, 0x8D, 0x87}); c.u32(384); by({0x4C, 0x8D, 0x8F}); c.u32(640); by({0x48, 0x83, 0xEF, 0x80}); if (PER) while (((uintptr_t)w + c.b.size()) & 63) { static const uint8_t nn[9] = {0x66, 0x0F, 0x1F, 0x84, 0, 0, 0, 0, 0}; int r = 64 - (((uintptr_t)w + c.b.size()) & 63); if (r >= 9) for (int i = 0; i < 9; i++) c.u8(nn[i]); else { for (int i = 1; i < r; i++) c.u8(0x66); c.u8(0x90); } } c.b.insert(c.b.end(), body.b.begin(), body.b.end()); by({0x48, 0x8D, 0xA4, 0x24}); c.u32(fr + 64); by({0xC5, 0xF8, 0x77, 0x75, 0x01, 0xC3, 0x48, 0xB8}); k = (uint64_t)slowp; for (int i = 0; i < 8; i++) c.u8(k >> (8 * i)); by({0xFF, 0xE0}); memcpy(w, c.b.data(), c.b.size()); return w; } int fr = 32 * ((N + 7) / 8) * (N + 1) + 4 * N + 96;
  by({0x48, 0xB8}); uint64_t k = (uint64_t)K; for (int i = 0; i < 8; i++) c.u8(k >> (8 * i));          // mov K, rax
  by({0x4C, 0x8D, 0x9C, 0x24}); c.u32(-fr); by({0x49, 0x83, 0xE3, 0xC0});                               // lea -fr(rsp), r11 ; and -64, r11   (below the stack pointer: kept there by a sub below)
  by({0x49, 0x8D, 0x8B}); c.u32(128); by({0x4D, 0x8D, 0x93}); c.u32(384); by({0x4D, 0x8D, 0x9B}); c.u32(640); // rcx = r11+128, r10 = r11+384, r11 += 640
  by({0x4C, 0x8D, 0x87}); c.u32(384); by({0x4C, 0x8D, 0x8F}); c.u32(640); by({0x48, 0x83, 0xEF, 0x80});  // r8 = rdi+384, r9 = rdi+640, rdi += 128
  by({0x48, 0x81, 0xEC}); c.u32(fr + 64);                                                                // sub rsp
  c.b.insert(c.b.end(), body.b.begin(), body.b.end());
  by({0x48, 0x81, 0xC4}); c.u32(fr + 64); by({0xC5, 0xF8, 0x77});                                          // add rsp ; vzeroupper
  by({0xC1, 0xE2, 0x08, 0x01, 0xF2, 0x81, 0xFA, 0xFF, 0, 0, 0, 0x73, 0x01, 0xC3});                       // shl 8, edx ; add esi, edx ; cmp 255, edx ; jae +1 ; ret
  by({0x48, 0xB8}); k = (uint64_t)slowp; for (int i = 0; i < 8; i++) c.u8(k >> (8 * i)); by({0xFF, 0xE0}); // mov slow, rax ; jmp rax
  memcpy(w, c.b.data(), c.b.size()); return w; }
typedef void (*F)(const float*, const float*, float*, int, int, int);
static float *pool; struct Pl { float *a, *b, *c; }; static vector<Pl> pl; static double TS = 1;
static double timeit(F f, int reps, int calls, const Pl& p) { uint64_t best = ~0ull; for (int r = 0; r < reps; r++) { uint64_t t = __rdtsc(); for (int i = 0; i < calls; i++) f(p.a, p.b, p.c, N, N, N); t = __rdtsc() - t; best = min(best, t); } return (double)best / calls * TS; }
static double score(F f, int reps = 4, int calls = 40) { double s = 0; f(pl[0].a, pl[0].b, pl[0].c, N, N, N); for (auto& p : pl) { for (int i = 0; i < 6; i++) f(p.a, p.b, p.c, N, N, N); s += timeit(f, reps, calls, p); } return s / pl.size(); }
static mt19937_64 G; static int U(int k) { return G() % k; } static double E() { return (G() >> 11) * 0x1p-53; }
static vector<vector<int>> pred; static vector<int> where;
static bool okorder(const vector<int>& o) { where.assign(P.size(), 0); for (size_t i = 0; i < o.size(); i++) where[o[i]] = i; for (size_t i = 0; i < P.size(); i++) for (int p : pred[i]) if (where[p] >= where[i]) return false; return true; }
// the same move in every group of equal shape: operation ix goes behind (or in front of) its d-th neighbour of the same group
static bool tmove(vector<int>& q) { static vector<int> G_; G_.clear(); int pick = -1; for (int z = 0; z < 50; z++) { pick = U(P.size()); if (P[pick].g >= 0) break; } if (P[pick].g < 0) return false; int gm = 0; for (auto& x : P) gm = max(gm, x.g); int g0 = P[pick].g;
  if (pat.size()) { if (g0 == 0) return false; for (int g = 1; g <= gm; g++) G_.push_back(g); } else for (size_t g = 0; g < gs.size(); g++) if (gs[g] == gs[g0] && gp[g] == gp[g0]) G_.push_back(g);
  int moves = 1 + U(2); for (int mv = 0; mv < moves; mv++) { int ix = P[pick].ix, len = U(4) ? 1 : 1 + U(5), d = 1 + U(U(3) ? 8 : 40); bool up = U(2); if (mv) { do pick = U(P.size()); while (P[pick].g != g0); ix = P[pick].ix; }
    for (int g : G_) { vector<int> own, pos; for (size_t i = 0; i < q.size(); i++) if (P[q[i]].g == g) own.push_back(q[i]), pos.push_back(i); int k = 0; while (k < (int)own.size() && P[own[k]].ix != ix) k++; if (k == (int)own.size()) { if (pat.size()) continue; return false; } int L = len; if (k + L > (int)own.size()) L = own.size() - k;
      int from = pos[k], cnt = L; vector<int> b(own.begin() + k, own.begin() + k + L); set<int> bs(b.begin(), b.end()); vector<int> rest; rest.reserve(q.size()); int cut = 0; for (size_t i = 0; i < q.size(); i++) { if ((int)i == from) cut = rest.size(); if (!bs.count(q[i])) rest.push_back(q[i]); }
      int left = d, j = cut; if (up) { while (left && j > 0) { int x = rest[j - 1]; bool bad = false; for (int y : b) for (int p : pred[y]) if (p == x) bad = true; if (bad) break; j--; if (P[x].g == g) left--; } }
      else { while (left && j < (int)rest.size()) { int x = rest[j]; bool bad = false; for (int p : pred[x]) if (bs.count(p)) bad = true; if (bad) break; j++; if (P[x].g == g) left--; } }
      if (left == d && j == cut) { if (pat.size()) continue; return false; } rest.insert(rest.begin() + j, b.begin(), b.end()); q = rest; (void)cnt; } }
  return okorder(q); }
// one class of operations in all groups at once, over anything that stands in between, so that the seams between groups move too
static vector<vector<int>> cls; static int GM = 0;
static bool gmove(vector<int>& q) { if (cls.empty()) { int mx = 0; for (auto& x : P) GM = max(GM, x.g), mx = max(mx, x.ix); cls.assign(mx + 1, vector<int>(GM + 1, -1)); for (size_t i = 0; i < P.size(); i++) if (P[i].g >= 0) cls[P[i].ix][P[i].g] = i; }
  int ix; do ix = U(cls.size()); while (cls[ix][GM] < 0); int d = 1 + U(U(3) ? 10 : U(3) ? 40 : 120); bool up = U(2); where.assign(P.size(), 0); for (size_t i = 0; i < q.size(); i++) where[q[i]] = i; bool any = false;
  static vector<vector<int>> succ; if (succ.empty()) { succ.assign(P.size(), {}); for (size_t i = 0; i < P.size(); i++) for (int p : pred[i]) succ[p].push_back(i); }
  for (int g = 0; g <= GM; g++) { int id = cls[ix][g]; if (id < 0) continue; int at = where[id], to; if (up) { to = max(0, at - d); for (int p : pred[id]) to = max(to, where[p] + 1); for (int j = at; j > to; j--) q[j] = q[j - 1], where[q[j]] = j; } else { to = min((int)q.size() - 1, at + d); for (int p : succ[id]) to = min(to, where[p] - 1); for (int j = at; j < to; j++) q[j] = q[j + 1], where[q[j]] = j; } q[to] = id; where[id] = to; any |= to != at; }
  return any; }
#include <signal.h>
#include <ucontext.h>
static uint8_t* XX; static void onsegv(int n, siginfo_t* si, void* u) { auto* g = ((ucontext_t*)u)->uc_mcontext.gregs; printf("signal %d at %llx (code page offset %lld) address %p rdi %llx rsi %llx rdx %llx rcx %llx rsp %llx r11 %llx rax %llx\n", n, g[REG_RIP], (long long)g[REG_RIP] - (long long)XX, si->si_addr, g[REG_RDI], g[REG_RSI], g[REG_RDX], g[REG_RCX], g[REG_RSP], g[REG_R11], g[REG_RAX]); uint8_t* q = (uint8_t*)g[REG_RIP]; for (int i = -24; i < 16; i++) printf("%s%02x", i ? " " : " | ", q[i]); puts(""); fflush(stdout); _exit(3); }
int main(int c, char** v) { { struct sigaction a = {}; a.sa_sigaction = onsegv; a.sa_flags = SA_SIGINFO; for (int x : {SIGSEGV, SIGILL, SIGBUS, SIGFPE}) sigaction(x, &a, 0); } N = atoi(v[1]); auto list = [](string s) { vector<int> r; stringstream q(s); string x; while (getline(q, x, ',')) r.push_back(stoi(x)); return r; }; if (v[2][0] == '@') imported = true; else if (v[3][0] == 'P' || v[3][0] == 'k') pat = v[3], offs = list(v[2]); else gs = list(v[2]), gp = list(v[3]); W = atoi(v[4]); double secs = atof(v[5]); G.seed(atoi(v[6])); slowp = (void*)slowf; if (getenv("MEMY")) memy = atoi(getenv("MEMY")); if (getenv("INPL")) inpl = atoi(getenv("INPL")); if (getenv("PER")) PER = atoi(getenv("PER")); consts(); if (imported) build_file(v[2] + 1); else if (pat.size()) build_roll(); else build();
  pred.assign(P.size(), {}); { vector<int> def(NV, -1); for (size_t i = 0; i < P.size(); i++) { for (int x : {P[i].a, P[i].b, P[i].c}) if (x >= 0) pred[i].push_back(def[x]); for (int d : P[i].dep) pred[i].push_back(d); if (P[i].d >= 0) def[P[i].d] = i; } // an accumulator's old value is used up by its next step: other readers of it do not exist
  }
  { auto t0 = chrono::steady_clock::now(); uint64_t a = __rdtsc(); usleep(50000); double s = chrono::duration<double>(chrono::steady_clock::now() - t0).count(); double tsc = (__rdtsc() - a) / s; volatile uint64_t x = 1; auto lat = [&]() { uint64_t t = __rdtsc(); uint64_t y = 1; for (int i = 0; i < 2000000; i++) __asm__("imul %0,%0" : "+r"(y)); x = y; return (__rdtsc() - t) / 6e6; }; lat(); TS = 1 / min(lat(), min(lat(), lat())); (void)tsc; }
  int cnt[NTYPES] = {0}, loads = 0; // one counter per operation type (was 20 for 28 types) for (auto& q : P) { cnt[q.t]++; loads += q.mem; } printf("ops %zu loads %d fma+mul %d add %d shuffles %d stores %d\n", P.size(), loads, cnt[FMA] + cnt[FMS] + cnt[MUL], cnt[ADD] + cnt[SUB], cnt[PIL] + cnt[P2F] + cnt[PAL] + cnt[BLD], cnt[ST]);
  pool = (float*)mmap(0, 1 << 20, 3, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); for (int i = 0; i < 1 << 18; i++) pool[i] = 2 * E() - 1; for (int i = 0; i < 6; i++) { float* q = pool + 40960 * i; pl.push_back({q + 16 * U(64), q + 8192 + 16 * U(64), q + 16384 + 16 * U(64)}); }
  uint8_t* X = (uint8_t*)mmap(0, 1 << 21, 7, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); XX = X; vector<int> cur(P.size()); for (size_t i = 0; i < P.size(); i++) cur[i] = i; int pol = 1;
  if (c > 8) { ifstream f(v[8]); f >> pol; vector<int> o; int x; while (f >> x) o.push_back(x); f.clear(); string ps; f >> ps; if (ps.size() && ps[0] == 'p') ps = ps.substr(1); if (ps.size() == P.size()) { pads.assign(P.size(), 0); for (size_t i = 0; i < P.size(); i++) pads[i] = ps[i] - '0'; } if (o.size() == P.size()) cur = o; else puts("start file does not fit"); }
  Code cd; for (int p = 0; p < 3 && !emit(cur, pol, cd); p++) { cd.b.clear(); pol = p; } if (cd.b.empty()) { // name the first place where registers run out
    vector<int> last(NV, -1); for (size_t i = 0; i < P.size(); i++) for (int x : {P[i].a, P[i].b, P[i].c}) if (x >= 0) last[x] = i; int live = 0, mx = 0; map<pair<int,int>, int> w; for (size_t i = 0; i < P.size(); i++) { set<int> dead; for (int x : {P[i].a, P[i].b, P[i].c}) if (x >= 0 && last[x] == (int)i) dead.insert(x); live -= dead.size(); if (P[i].d >= 0) live++; auto& q = w[{P[i].g, P[i].ix / 1000}]; q = max(q, live); } printf("does not fit into 16 registers; most in use per cycle and step:"); for (auto& q : w) if (q.second > 14) printf(" %d.%d:%d", q.first.first, q.first.second, q.second); puts(""); return 2; }
  int slot = 0; auto place = [&](const Code& k) { slot = (slot + 1) % 32; return (F)wrap(X + slot * 32768, k); };
  F fref = 0; const bool ref = getenv("REFCHK"); vector<float> rc(N * N + 16); auto check = [&](F f) { double worst = 0; if (ref) { for (int t = 0; t < 12; t++) { const Pl& p = pl[t % pl.size()]; for (int i = 0; i < N * N; i++) p.a[i] = 2 * E() - 1, p.b[i] = 2 * E() - 1, p.c[i] = 0; fref(p.a, p.b, p.c, N, N, N); for (int i = 0; i < N * N; i++) rc[i] = p.c[i], p.c[i] = 0; f(p.a, p.b, p.c, N, N, N); for (int i = 0; i < N * N; i++) { const double d = fabs((double)rc[i] - p.c[i]); if (!std::isfinite(d)) worst = INFINITY; else if (d > worst) worst = d; } } return worst; } for (int t = 0; t < 200; t++) { const Pl& p = pl[t % pl.size()]; for (int i = 0; i < N * N; i++) p.a[i] = 2 * E() - 1, p.b[i] = 2 * E() - 1; for (int i = -8; i < N * N + 8; i++) p.c[i] = -77; f(p.a, p.b, p.c, N, N, N); for (int i = 1; i <= 8; i++) if (p.c[-i] != -77 || p.c[N * N + i - 1] != -77) worst = 1e6; for (int i = 0; i < N; i++) for (int j = 0; j < N; j++) { double s = 0; for (int k = 0; k < N; k++) s += (double)p.a[N * i + k] * p.b[N * k + j]; { const double d = fabs(s - p.c[N * i + j]); if (!std::isfinite(d)) worst = INFINITY; else if (d > worst) worst = d; } } } return worst; };
  F f0 = place(cd); if (ref) fref = (F)wrap(X + 32 * 32768, cd); double e = check(f0); printf("start: %.1f cycles, %zu bytes, worst error %.2e, slow path %ld\n", score(f0, 30, 100), cd.b.size(), e, slows); F lead = 0; if (c > 7 && string(v[7]) != "-") { void* h = dlopen(v[7], RTLD_NOW); lead = (F)dlsym(h, "challenge_gemm"); printf("leader: %.1f cycles\n", score(lead, 30, 100)); } const bool bad0 = !(e <= 1e-4); if (bad0 || secs <= 0) return bad0; // fails closed: a NaN error counts as a failure
  double tc = score(f0); vector<int> best = cur; int bp = pol; double tb = tc; auto T0 = chrono::steady_clock::now(); long n = 0, acc = 0; double el = 0, say = 0; F fcur = f0; 
  while ((el = chrono::duration<double>(chrono::steady_clock::now() - T0).count()) < secs) { double temp = 0.012 * pow(1 - el / secs, 2) + 0.0002; vector<int> q = cur; int qp = U(60) == 0 ? U(3) : pol; int m = 1 + U(3); 
    bool tm = grouped ? U(8) > 0 : imported ? false : el < secs * 0.6 ? U(4) : !U(4); vector<char> oldp = pads; if (tm && grouped) { if (!PER && U(4) == 0) { int f = 1 + U(3); for (int z = 0; z < f; z++) { int ix = U(max(1, (int)cls.size())); if (cls.empty()) break; int v = -1; for (int id : cls[ix]) if (id >= 0) { if (v < 0) v = pads[id] ? 0 : 1 + U(2); pads[id] = v; } } } else { int f = 1 + U(3), k = 0; for (int z = 0; z < f; z++) k += gmove(q); if (!k) continue; } m = 0; } else if (tm) { if (!tmove(q)) continue; m = 0; }
    for (int z = 0; z < m; z++) { int kind = U(10), i = U(q.size()), len = kind < 7 ? 1 : 1 + U(6), d = U(3) ? 1 + U(12) : 1 + U(60); if (U(2)) d = -d; if (i + len > (int)q.size()) continue; vector<int> b(q.begin() + i, q.begin() + i + len); int j = i; where.assign(P.size(), -1); set<int> bs(b.begin(), b.end());
      if (d > 0) { while (d-- && j + len < (int)q.size()) { int x = q[j + len]; bool bad = false; for (int p : pred[x]) if (bs.count(p)) bad = true; if (bad) break; q[j] = x; j++; for (int k = 0; k < len; k++) q[j + k] = b[k]; } }
      else { d = -d; while (d-- && j > 0) { int x = q[j - 1]; bool bad = false; for (int k : b) for (int p : pred[k]) if (p == x) bad = true; if (bad) break; j--; for (int k = 0; k < len; k++) q[j + k] = b[k]; q[j + len] = x; } } }
    if (!PER && !tm && U(3) == 0) { if (U(3)) q = cur; int f = 1 + U(3); for (int z = 0; z < f; z++) { int i = U(P.size()); pads[i] = pads[i] ? 0 : 1 + U(2); } }
    if (q == cur && qp == pol && pads == oldp) continue; Code k; if (!emit(q, qp, k)) { pads = oldp; continue; } bool kept = false; n++; F f = place(k); double t = score(f, 3, 30); double lim = tc * (1 + temp * -log(E() + 1e-12) * 0.35); if (t < lim) { double t2 = score(f, 3, 30); t = (t + t2) / 2; double t3 = (tc + score(fcur, 3, 30)) / 2; tc = t3; if (t < t3 * (1 + temp * 0.35)) { cur = q; pol = qp; tc = t; acc++; kept = true; uint8_t* keep = X + 40 * 0 + (31 * 32768); (void)keep; fcur = f; slot = (slot + 1) % 32; if (t < tb) { double t4 = score(f, 6, 40); if (t4 < tb) { tb = t4; best = q; bp = qp; bestpads = pads; } } } }
    if (!kept) pads = oldp;
    { Code kc; emit(cur, pol, kc); if (n % 24 == 0) fcur = place(kc); } if (el > say) { say += secs / 10; printf("%5.0f s  %8ld tried %7ld taken  now %.1f best %.1f\n", el, n, acc, tc, tb); fflush(stdout); } }
  if (bestpads.size()) pads = bestpads; Code kb; string tx; emit(best, bp, kb, &tx); F fb = place(kb); double e2 = check(fb); printf("best: %.1f cycles, worst error %.2e, %zu bytes", score(fb, 60, 200), e2, kb.b.size()); if (lead) printf(", leader %.1f", score(lead, 60, 200)); if (!(e2 <= 1e-4)) { puts("\nREJECTED: the best order fails the accuracy check, no order printed"); return 1; } printf("\nORDER %d", bp); for (int x : best) printf(" %d", x); printf(" p"); for (char x : pads) putchar('0' + x); puts(""); return 0; }
