// whole.cpp: reorders the instructions of all tile functions of an entry at once; eight versions of each run in turns inside real products and are timed call by call.
// Timing versions of a tile against each other inside whole calls follows tcb_dna and SohaibAli9 (MIT).
// usage: whole DIR seconds seed T0 [folder with start orders]
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <sys/mman.h>
#include <vector>
#include <x86intrin.h>
using namespace std;
enum { H = 128, PBUF = 68368, PANEL = 4240, SAQ = H * H + 176, RT = 4 * 4272, DN = 8 * 4272 };
struct Acc { int res; char kind; };                        // res: 0..15 register, others memory; kind r, w, c (adds into an accumulator)
struct Ins { int off, len; string t; vector<Acc> a; };
struct Block { string name; int copies, n; vector<vector<Ins>> c; vector<int> ord; vector<char> off; }; // off: a prefetch switched off (a filler of the same length)
static map<string, int> memid;
static int gpr(string x) { static const char* N[16] = {"ax", "bx", "cx", "dx", "si", "di", "bp", "sp", "8", "9", "10", "11", "12", "13", "14", "15"}; if (x[0] == 'r' || x[0] == 'e') x = x.substr(1); while (x.size() && (x.back() == 'd' && isdigit(x[0]))) x.pop_back(); for (int i = 0; i < 16; i++) if (x == N[i]) return 100 + i; fprintf(stderr, "register %s\n", x.c_str()); exit(1); }
static vector<Acc> access(const string& t) { vector<Acc> r; string op = t.substr(0, t.find(' ')); if (op.rfind("nop", 0) == 0) return r; string rest = t.substr(t.find(' ') + 1); vector<string> o; string cur; int d = 0; for (char ch : rest) { if (ch == '(') d++; if (ch == ')') d--; if (ch == ',' && !d) { o.push_back(cur); cur.clear(); } else if (ch != ' ') cur += ch; } o.push_back(cur);
  vector<int> v; for (auto& x : o) { if (x.find('(') != string::npos) { for (size_t p = x.find('%'); p != string::npos; p = x.find('%', p + 1)) { size_t q = p + 1; while (q < x.size() && isalnum(x[q])) q++; r.push_back({gpr(x.substr(p + 1, q - p - 1)), 'r'}); } auto it = memid.find(x); if (it == memid.end()) it = memid.insert({x, 1000 + (int)memid.size()}).first; v.push_back(it->second); } else if (x[0] == '$') v.push_back(-1); else if (x[2] == 'm' && x[3] == 'm') v.push_back(atoi(x.c_str() + 4)); else v.push_back(gpr(x.substr(1))); }
  if (op.rfind("prefetch", 0) == 0) return r;   // only tied to its address registers
  int dst = v.back(); auto rd = [&](int k) { if (v[k] >= 0) r.push_back({v[k], 'r'}); };
  if (op == "lea") r.push_back({dst, 'w'});
  else if (op == "mov") { rd(0); r.push_back({dst, 'w'}); }
  else if (op == "add") { rd(0); rd(1); r.push_back({dst, 'w'}); }
  else if (op == "vmovaps" || op == "vmovups" || op == "vmovntps" || op == "vbroadcastss") { rd(0); r.push_back({dst, 'w'}); }
  else if (op == "vxorps") r.push_back({dst, 'w'});
  else if (op.rfind("vfmadd231", 0) == 0) { rd(0); rd(1); r.push_back({dst, 'c'}); }
  else if (op == "vaddps" && v[1] == dst && v[0] != dst && dst >= 8) { rd(0); r.push_back({dst, 'c'}); }
  else if (op == "vaddps" || op == "vsubps" || op == "vmulps") { rd(0); rd(1); r.push_back({dst, 'w'}); }
  else { fprintf(stderr, "unknown instruction %s\n", t.c_str()); exit(1); }
  return r; }
static bool clash(const Ins& p, const Ins& q) { for (auto& x : p.a) for (auto& y : q.a) if (x.res == y.res && !(x.kind == 'r' && y.kind == 'r') && !(x.kind == 'c' && y.kind == 'c')) return true; return false; }
struct Gen { vector<int> o[3]; vector<char> off[3]; int place = 0; };
struct Tile { string fn; int id; long fsize, foff; vector<Block> bl; vector<uint8_t> orig; Gen first, inc, c[8]; double sum[8] = {0}; long n[8] = {0}; vector<double> base; vector<int> pfs; int phase = 0, fav = 0, group = 0; bool rare = false; long steps = 0, taken = 0; uint8_t* room; };
struct Group { vector<int> who; Gen c[8]; double sum[8] = {0}; long n[8] = {0}; int phase = 0; long steps = 0, taken = 0; }; // tiles whose H and G blocks are the same (SHARE=1): these are searched together, Z and the place tile by tile
static void **TT_code; static int* TT_s; static unsigned* TT_r; static uint32_t (*TT_t)[8192]; static uint8_t (*TT_c)[8192], (*TT_p)[8];
static mt19937_64 G; static int U(int k) { return (int)(G() % k); } static double E() { return (G() >> 11) * 0x1p-53; }
static const uint8_t NOPS[10][9] = {{}, {0x90}, {0x66,0x90}, {0x0f,0x1f,0}, {0x0f,0x1f,0x40,0}, {0x0f,0x1f,0x44,0,0}, {0x66,0x0f,0x1f,0x44,0,0}, {0x0f,0x1f,0x80,0,0,0,0}, {0x0f,0x1f,0x84,0,0,0,0,0}, {0x66,0x0f,0x1f,0x84,0,0,0,0,0}};
static void put(Tile& t, int slot, const Gen& g) { uint8_t* code = t.room + slot * 8192 + 64 * g.place; memcpy(code, t.orig.data(), t.fsize); for (int b = 0; b < 3; b++) for (auto& c : t.bl[b].c) { int p = c[0].off; for (int i : g.o[b]) { memcpy(code + p, g.off[b][i] ? NOPS[c[i].len] : t.orig.data() + c[i].off, c[i].len); p += c[i].len; } } TT_code[t.id * 8 + slot] = code; }
static bool shift(const Block& b, vector<int>& o, int i, int d) { int id = o[i], j = i + d; if (j < 0 || j >= b.n || !d) return false; int s = d > 0 ? 1 : -1; for (int p = i + s; p != j + s; p += s) for (auto& c : b.c) if (clash(c[id], c[o[p]])) return false; o.erase(o.begin() + i); o.insert(o.begin() + j, id); return true; }
static int only = -1; // 0: only H and G, 1: only Z and the place
static Gen mutate(const Tile& t, const Gen& g) { for (;;) { Gen q = g; int m = 1 + U(4), done = 0; if (only != 0 && U(16) == 0) q.place = U(64), done++; for (int z = 0; z < 60 && done < m; z++) { int w = U(5) < 2 ? 1 : 2; if (U(40) == 0) w = 0; if (only == 0) w = U(30) ? 1 : 0; if (only == 1) w = 2; const Block& b = t.bl[w]; vector<int>& o = q.o[w]; if (w == 2 && t.pfs.size() && U(10) == 0) { q.off[2][t.pfs[U(t.pfs.size())]] ^= 1; done++; } else if (U(3)) { int d = 1 + U(U(2) ? 3 : 12); done += shift(b, o, U(b.n), U(2) ? d : -d); } else { int i = U(b.n), d = 1 + U(8); if (i + d >= b.n) continue; vector<int> k = o; if (shift(b, o, i, d) && (d == 1 || shift(b, o, i + d - 1, -(d - 1)))) done++; else o = k; } } if (done) return q; } }
static void clear(Tile& t) { for (int i = 0; i < 8; i++) t.sum[i] = t.n[i] = 0; }
static void fresh(Tile& t) { t.phase = 0; clear(t); put(t, 0, t.inc); for (int i = 1; i < 8; i++) { t.c[i] = mutate(t, t.inc); put(t, i, t.c[i]); } }
static void save(const Tile& t, FILE* f) { for (int b = 0; b < 3; b++) { fprintf(f, "%s %d", t.bl[b].name.c_str(), t.bl[b].n); for (int x : t.inc.o[b]) fprintf(f, " %d", t.inc.off[b][x] ? -x - 1 : x + 1); fprintf(f, ";"); } fprintf(f, "P 1 %d;", t.inc.place + 1); }
int main(int argc, char** v) { string dir = v[1]; double secs = atof(v[2]); G.seed(atoi(v[3])); double T0 = atof(v[4]); string od = argc > 5 ? v[5] : "-";
  void* h = dlopen((dir + "/whole.so").c_str(), RTLD_NOW); if (!h) { puts(dlerror()); return 1; } typedef void (*Fn)(const float*, const float*, float*, int, int, int); Fn f = (Fn)dlsym(h, "challenge_gemm");
  TT_code = (void**)dlsym(h, "TT_code"); TT_s = (int*)dlsym(h, "TT_s"); TT_r = (unsigned*)dlsym(h, "TT_r"); TT_t = (uint32_t(*)[8192])dlsym(h, "TT_t"); TT_c = (uint8_t(*)[8192])dlsym(h, "TT_c"); TT_p = (uint8_t(*)[8])dlsym(h, "TT_p");
  ifstream nf(dir + "/names.txt"); int n0, NT; nf >> n0 >> NT; vector<Tile> t(NT); uint8_t* room = (uint8_t*)mmap(0, 6 << 20, 7, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); room = (uint8_t*)(((uintptr_t)room + (2 << 20) - 1) & -(2l << 20)); madvise(room, 2 << 20, MADV_HUGEPAGE);
  for (int i = 0; i < NT; i++) { Tile& a = t[i]; a.id = i; nf >> a.fn; a.room = room + i * 8 * 8192; ifstream in(dir + "/" + a.fn + ".lst"); string w; long coff; in >> w >> a.foff >> coff >> a.fsize; string name; int copies, n; memid.clear();
    while (in >> name >> copies >> n) { Block b; b.name = name; b.copies = copies; b.n = n; for (int c = 0; c < copies; c++) { vector<Ins> x; for (int k = 0; k < n; k++) { Ins q; in >> q.off >> q.len; getline(in, q.t); q.t = q.t.substr(1); q.a = access(q.t); x.push_back(q); } b.c.push_back(x); } a.bl.push_back(b); }
    uint8_t* entry = (uint8_t*)f - coff + a.foff; a.orig.assign(entry, entry + a.fsize); a.first.place = ((uintptr_t)entry & 4095) >> 6; for (int b = 0; b < 3; b++) { for (int k = 0; k < a.bl[b].n; k++) a.first.o[b].push_back(k); a.first.off[b].assign(a.bl[b].n, 0); } for (int k = 0; k < a.bl[2].n; k++) if (a.bl[2].c[0][k].t.rfind("prefetch", 0) == 0) a.pfs.push_back(k);
    a.inc = a.first; ifstream g(od + "/" + a.fn + ".ord"); string nm; int k; while (g >> nm >> k) { vector<int> o(k); for (auto& x : o) g >> x; if (nm == "P") a.inc.place = o[0] - 1; for (int b = 0; b < 3; b++) if (a.bl[b].name == nm && a.bl[b].n == k) for (int z = 0; z < k; z++) { a.inc.off[b][abs(o[z]) - 1] = o[z] < 0; a.inc.o[b][z] = abs(o[z]) - 1; } } }
  const bool GR = getenv("SHARE"); vector<Group> gs; { map<string, int> gi; for (auto& a : t) { string k; for (int b = 0; b < 2; b++) for (auto& c : a.bl[b].c) for (int i = 0; i < a.bl[b].n; i++) k.append((char*)a.orig.data() + c[i].off, c[i].len); /* same code: one group */ if (!gi.count(k)) gi[k] = gs.size(), gs.push_back({}); a.group = gi[k]; gs[gi[k]].who.push_back(a.id); } if (GR) for (auto& g : gs) for (int w : g.who) for (int b = 0; b < 2; b++) t[w].inc.o[b] = t[g.who[0]].inc.o[b]; }
  double ratio; { double best = 1e18; for (int z = 0; z < 3000; z++) { unsigned x; uint64_t y = 3, q = __rdtscp(&x); for (int i = 0; i < 200; i++) __asm__ volatile("imul %0,%0\nimul %0,%0\nimul %0,%0\nimul %0,%0\nimul %0,%0" : "+r"(y)); q = __rdtscp(&x) - q; best = min(best, (double)q); } ratio = 3000 / best; }
  const long N = (long)n0 * n0; const int more = n0 >= 1024 ? 1 : n0 >= 512 ? 6 : 24; auto mem = [&]() { void* p = mmap(0, 4 * N + (4 << 20), 3, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); p = (void*)(((uintptr_t)p + (2 << 20) - 1) & -(2l << 20)); madvise(p, 4 * N, MADV_HUGEPAGE); return (float*)p; }; float *A = mem(), *B = mem(), *C = mem(); for (long i = 0; i < N; i++) A[i] = E() * 2 - 1, B[i] = E() * 2 - 1;
  auto run = [&]() { for (int i = 0; i < NT; i++) { TT_s[i] = 0; TT_r[i] = U(8); int p[8]; for (int k = 0; k < 8; k++) p[k] = k; shuffle(p, p + 8, G); for (int k = 0; k < 8; k++) TT_p[i][k] = p[k]; } unsigned x; uint64_t q = __rdtscp(&x); f(A, B, C, n0, n0, n0); return (double)(__rdtscp(&x) - q); };
  auto all = [&](bool now) { for (auto& a : t) for (int k = 0; k < 8; k++) put(a, k, now ? a.inc : a.first); };
  all(false); run(); vector<float> want(C, C + N); auto differ = [&]() { double e = 0; for (long i = 0; i < N; i++) e = max(e, (double)fabsf(C[i] - want[i])); return e; };
  { vector<vector<vector<double>>> w(NT); for (int z = 0; z < 24 * more; z++) { run(); for (int i = 0; i < NT; i++) { w[i].resize(TT_s[i]); for (int s = 0; s < TT_s[i]; s++) w[i][s].push_back(TT_t[i][s]); } } for (int i = 0; i < NT; i++) for (auto& x : w[i]) { sort(x.begin(), x.end()); t[i].base.push_back(x[x.size() / 2]); } }
  auto rate = [&](const char* what) { vector<double> a, b; vector<double> ta(NT), tb(NT); const int R = 60 * more; for (int z = 0; z < R; z++) { all(false); double q = run(); a.push_back(q); for (int i = 0; i < NT; i++) for (int s = 0; s < TT_s[i]; s++) ta[i] += min((double)TT_t[i][s], 1.06 * t[i].base[s]); all(true); double r = run(); b.push_back(r); for (int i = 0; i < NT; i++) for (int s = 0; s < TT_s[i]; s++) tb[i] += min((double)TT_t[i][s], 1.06 * t[i].base[s]); } vector<double> r; for (int z = 0; z < R; z++) r.push_back(a[z] / b[z]); sort(r.begin(), r.end()); sort(a.begin(), a.end()); sort(b.begin(), b.end());
    printf("%s: whole product against the start %.4f (median of pairs), %.4f (medians)\n", what, r[R / 2], a[R / 2] / b[R / 2]); for (int i = 0; i < NT; i++) if (t[i].base.size()) { double tiles = (double)R * t[i].base.size() * (n0 == 1024 && i < 2 ? 63 : 64); printf("%s   %-13s %4zu calls  %.1f to %.1f cycles per tile\n", what, t[i].fn.c_str(), t[i].base.size(), ta[i] * ratio / tiles, tb[i] * ratio / tiles); } fflush(stdout); };
  if (od != "-") rate("saved orders"); for (auto& a : t) if (a.base.size()) for (int z = 0; GR && z < 1; z++) if (n0 == 1024 && (a.fn.substr(a.fn.size() - 2) == "5a" || a.fn.substr(a.fn.size() - 2) == "3a")) a.rare = true; // keep the entry's own Z
  auto gfresh = [&](Group& g) { g.phase = 0; for (int k = 0; k < 8; k++) g.sum[k] = g.n[k] = 0; const Tile& r = t[g.who[0]]; for (int k = 0; k < 8; k++) { Gen q = k ? mutate(r, r.inc) : r.inc; g.c[k] = q; for (int w : g.who) { Gen x = t[w].inc; x.o[0] = q.o[0]; x.o[1] = q.o[1]; put(t[w], k, x); clear(t[w]); } } };
  int mode = 1; if (GR) only = 1; for (auto& a : t) fresh(a); long prod = 0; double flip = 0; timespec x0, x1; clock_gettime(CLOCK_MONOTONIC, &x0); double el = 0;
  while (secs > 0) { clock_gettime(CLOCK_MONOTONIC, &x1); el = x1.tv_sec - x0.tv_sec + 1e-9 * (x1.tv_nsec - x0.tv_nsec); if (el > secs) break; double T = T0 * (1 - el / secs); if (GR && el > flip + max(4.0, 0.012 * secs)) { flip = el; mode ^= 1; only = mode; if (mode) for (auto& a : t) fresh(a); else for (auto& g : gs) gfresh(g); } run(); prod++;
    for (int i = 0; i < NT; i++) { Tile& a = t[i]; if (a.base.empty()) continue; for (int s = 0; s < TT_s[i]; s++) { double r = TT_t[i][s] / a.base[s]; if (r < 1.06) { a.sum[TT_c[i][s]] += r; a.n[TT_c[i][s]]++; } a.base[s] += 0.01 * (min((double)TT_t[i][s], 1.06 * a.base[s]) - a.base[s]); }
      if (GR && !mode) continue; if (GR && a.rare) { continue; }
      if (a.phase == 0) { long lo = 1 << 30; for (int k = 0; k < 8; k++) lo = min(lo, a.n[k]); if (lo < 24) continue; int b = 1; for (int k = 2; k < 8; k++) if (a.sum[k] / a.n[k] < a.sum[b] / a.n[b]) b = k; if (a.sum[b] / a.n[b] < a.sum[0] / a.n[0] + T) { a.phase = 1; a.fav = b; Gen g = a.c[b]; a.c[1] = g; for (int k = 0; k < 8; k++) put(a, k, k & 1 ? g : a.inc); clear(a); } else { a.steps++; fresh(a); } }
      else { double so = 0, sn = 0; long no = 0, nn = 0; for (int k = 0; k < 8; k++) if (k & 1) sn += a.sum[k], nn += a.n[k]; else so += a.sum[k], no += a.n[k]; if (min(no, nn) < 160) continue; a.steps++; if (sn / nn < so / no + T * -log(E() + 1e-12) * 0.3 - 0.0002 * (el > secs * 0.5)) { a.inc = a.c[1]; a.taken++; } fresh(a); } }
    if (GR && !mode) for (auto& g : gs) { for (int k = 0; k < 8; k++) g.sum[k] = g.n[k] = 0; long lo = 1 << 30; for (int w : g.who) for (int k = 0; k < 8; k++) g.sum[k] += t[w].sum[k], g.n[k] += t[w].n[k]; for (int k = 0; k < 8; k++) lo = min(lo, g.n[k]); if (!g.n[0]) continue;
      if (g.phase == 0) { if (lo < 24) continue; int b = 1; for (int k = 2; k < 8; k++) if (g.sum[k] / g.n[k] < g.sum[b] / g.n[b]) b = k; g.steps++; if (g.sum[b] / g.n[b] < g.sum[0] / g.n[0] + T) { g.phase = 1; Gen q = g.c[b]; g.c[1] = q; for (int w : g.who) { for (int k = 0; k < 8; k++) { Gen x = t[w].inc; if (k & 1) x.o[0] = q.o[0], x.o[1] = q.o[1]; put(t[w], k, x); } clear(t[w]); } } else gfresh(g); }
      else { if (lo < 60) continue; double so = 0, sn = 0; long no = 0, nn = 0; for (int k = 0; k < 8; k++) if (k & 1) sn += g.sum[k], nn += g.n[k]; else so += g.sum[k], no += g.n[k]; if (sn / nn < so / no + T * -log(E() + 1e-12) * 0.3 - 0.0002 * (el > secs * 0.5)) { g.taken++; for (int w : g.who) t[w].inc.o[0] = g.c[1].o[0], t[w].inc.o[1] = g.c[1].o[1]; } gfresh(g); } } }
  if (GR) for (auto& g : gs) printf("group of %s: steps %ld taken %ld\n", t[g.who[0]].fn.c_str(), g.steps, g.taken); all(true); run(); printf("largest change of the result %.1e, %ld products\n", differ(), prod); rate("found"); for (auto& a : t) if (a.base.size()) { printf("%s steps %ld taken %ld place %d prefetches off", a.fn.c_str(), a.steps, a.taken, a.inc.place); int no = 0; for (char x : a.inc.off[2]) no += x; printf(" %d of %zu\n", no, a.pfs.size()); }
  for (auto& a : t) if (a.base.size()) { printf("ORD b %s ", a.fn.c_str()); save(a, stdout); puts(""); } return 0; }
