// insitu.cpp: reorders the instructions of one tile function of a 1024 entry and times it as the 256 leaf calls it: B panel in L1, A, C and partial results from L2.
// usage: insitu DIR FUNC seconds seed T0 [start.ord] [best.ord]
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
static vector<Block> bl; static string fn; static long fsize, foff, coff;
static map<string, int> memid;
static vector<Acc> access(const string& t) { vector<Acc> r; string op = t.substr(0, t.find(' ')); if (op.rfind("prefetch", 0) == 0 || op == "nop") return r; string rest = t.substr(t.find(' ') + 1); vector<string> o; string cur; int d = 0; for (char ch : rest) { if (ch == '(') d++; if (ch == ')') d--; if (ch == ',' && !d) { o.push_back(cur); cur.clear(); } else if (ch != ' ') cur += ch; } o.push_back(cur);
  auto id = [&](const string& x) { if (x[0] == '%') return atoi(x.c_str() + 4); auto it = memid.find(x); if (it == memid.end()) it = memid.insert({x, 16 + (int)memid.size()}).first; return it->second; };
  vector<int> v; for (auto& x : o) v.push_back(id(x)); int dst = v.back();
  if (op == "vmovaps" || op == "vbroadcastss") { r = {{v[0], 'r'}, {dst, 'w'}}; }
  else if (op == "vxorps") r = {{dst, 'w'}};
  else if (op.rfind("vfmadd231", 0) == 0) { r = {{v[0], 'r'}, {v[1], 'r'}, {dst, 'c'}}; }
  else if (op == "vaddps" && v[1] == dst && v[0] != dst && dst >= 8) r = {{v[0], 'r'}, {dst, 'c'}};
  else { r = {{v[0], 'r'}, {v[1], 'r'}, {dst, 'w'}}; }
  return r; }
static bool clash(const Ins& p, const Ins& q) { for (auto& x : p.a) for (auto& y : q.a) if (x.res == y.res && !(x.kind == 'r' && y.kind == 'r') && !(x.kind == 'c' && y.kind == 'c')) return true; return false; }
static uint8_t *code, *orig; static void* entry;
static const uint8_t NOPS[10][9] = {{}, {0x90}, {0x66,0x90}, {0x0f,0x1f,0}, {0x0f,0x1f,0x40,0}, {0x0f,0x1f,0x44,0,0}, {0x66,0x0f,0x1f,0x44,0,0}, {0x0f,0x1f,0x80,0,0,0,0}, {0x0f,0x1f,0x84,0,0,0,0,0}, {0x66,0x0f,0x1f,0x84,0,0,0,0,0}};
static void emit(const Block& b) { for (auto& c : b.c) { int p = c[0].off; for (int i : b.ord) { memcpy(code + p, b.off[i] ? NOPS[c[i].len] : orig + c[i].off, c[i].len); p += c[i].len; } } }
static float *A, *B, *C, *Z, *R_, *O, *S2, *XI, *NE; static double ratio = 1; static int kind; static double tiles;
typedef void (*F1)(const float*, const float*, float*, const float*, int, const float*, const float*, unsigned long);
typedef void (*F2)(const float*, const float*, float*, float*, const float*, int, const float*, const float*, unsigned long);
typedef void (*F3)(const float*, const float*, float*, const float*, int, const float*, const float*, unsigned long, const float*, const float*, float*);
typedef void (*F4)(const float*, const float*, float*, float*, const float*, int, const float*, const float*, unsigned long, const float*, const float*, float*);
static inline long cp(int k) { return k * 4272; }
static void run(void* f) { tiles = 0;
  if (kind < 2) for (int s = 0; s < 4; s++) { float *a = A + s * SAQ, *b = B + 4 * s * PANEL, *c = C + (s >> 1) * DN + (s & 1) * RT; for (int k = 3; k >= 0; --k) { const float* nx = k ? b + (k - 1) * PANEL : B + 4 * ((s + 1) & 3) * PANEL + 3 * PANEL; tiles += 63; if (kind == 0) ((F1)f)(b + k * PANEL, NE, c + cp(k) + 64, nx, 32, a + 2 * H, XI + 2, 63); else ((F2)f)(b + k * PANEL, NE, c + cp(k) + 64, A + ((s + 1) & 3) * SAQ + (3 - k) * 63 * 128, nx, 32, a + 2 * H, XI + 2, 63); } }
  else if (kind == 2 || kind == 3) for (int s = 0; s < 4; s++) { float *a = A + s * SAQ, *b = B + 4 * s * PANEL; long q = (s >> 1) * DN + (s & 1) * RT; for (int k = 0; k < 4; ++k) { const float* nx = k < 3 ? b + (k + 1) * PANEL : B + 4 * ((s + 1) & 3) * PANEL; tiles += 64; if (kind == 2) ((F1)f)(b + k * PANEL, NE, C + q + cp(k), nx, 32, a, XI, 64); else ((F3)f)(b + k * PANEL, NE, C + q + cp(k), nx, 32, a, XI, 64, Z + q + cp(k), R_ + q + cp(k), O + q + cp(k)); } }
  else for (int k = 3; k >= 0; --k) { float* b = B + 4 * PANEL; tiles += 64; const float* nx = k ? b + (k - 1) * PANEL : B + 12 * PANEL; if (kind == 4) ((F2)f)(b + k * PANEL, NE, C + cp(k), C + DN + cp(k), nx, 32, S2, XI, 64); else ((F4)f)(b + k * PANEL, NE, C + cp(k), C + DN + cp(k), nx, 32, S2, XI, 64, Z + DN + RT + cp(k), R_ + DN + RT + cp(k), O + DN + RT + cp(k)); } }
static double once(void* f, int reps) { double best = 1e18; for (int i = 0; i < reps; i++) { unsigned x; uint64_t q = __rdtscp(&x); run(f); q = __rdtscp(&x) - q; best = min(best, (double)q); } return best * ratio / tiles; }
static void fill(unsigned seed) { mt19937 g(seed); auto u = [&](float* p, long n, float s) { for (long i = 0; i < n; i++) p[i] = s * ((int)(g() % 2001) - 1000) * 1e-3f; }; u(A, PBUF, 1e-2f); u(B, PBUF, 1e-2f); u(C, PBUF, 1e-3f); u(Z, PBUF, 1e-3f); u(R_, PBUF, 1e-3f); u(O, PBUF, 1e-3f); u(S2, H * H + 64, 1e-2f); u(XI, H + 8, 1e-3f); u(NE, 64, 1e-3f); }
static double differ() { static vector<float> c0, o0; fill(7); run(entry); c0.assign(C, C + PBUF); o0.assign(O, O + PBUF); fill(7); run(code); double e = 0; for (long i = 0; i < PBUF; i++) e = max(e, (double)max(fabsf(C[i] - c0[i]), fabsf(O[i] - o0[i]))); return e / 1e-3; }
int main(int argc, char** v) { string dir = v[1]; fn = v[2]; double secs = atof(v[3]); mt19937_64 G(atoi(v[4])); double T0 = atof(v[5]);
  ifstream in(dir + "/" + fn + ".lst"); string w; in >> w >> foff >> coff >> fsize; string name; int copies, n; while (in >> name >> copies >> n) { Block b; b.name = name; b.copies = copies; b.n = n; for (int c = 0; c < copies; c++) { vector<Ins> x; for (int i = 0; i < n; i++) { Ins q; in >> q.off >> q.len; getline(in, q.t); q.t = q.t.substr(1); q.a = access(q.t); x.push_back(q); } b.c.push_back(x); } for (int i = 0; i < n; i++) b.ord.push_back(i); b.off.assign(n, 0); bl.push_back(b); }
  void* h = dlopen((dir + "/tiles.so").c_str(), RTLD_NOW); if (!h) { puts(dlerror()); return 1; } entry = (uint8_t*)dlsym(h, "challenge_gemm") - coff + foff; orig = (uint8_t*)malloc(fsize); memcpy(orig, entry, fsize);
  uint8_t* m = (uint8_t*)mmap(0, 1 << 16, 7, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); code = m + ((uintptr_t)entry & 4095); memcpy(code, orig, fsize);
  uint8_t* pool = (uint8_t*)mmap(0, 32 << 20, 3, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); pool = (uint8_t*)(((uintptr_t)pool + (2 << 20) - 1) & -(2l << 20)); madvise(pool, 16 << 20, MADV_HUGEPAGE); memset(pool, 0, 16 << 20); long at = 0; auto take = [&](long fl) { float* p = (float*)(pool + at); at += (fl * 4 + 4096 + 1024 * 7 + 63) & -64l; return p; };
  XI = take(H + 72); NE = take(128); S2 = take(H * H + 64); A = take(PBUF); B = take(PBUF); C = take(PBUF); Z = take(PBUF); R_ = take(PBUF); O = take(PBUF);
  kind = fn == "p128_store" ? 0 : fn == "p128_store_q" ? 1 : fn == "p128_addU0" ? 2 : fn.rfind("p128_add", 0) == 0 ? 3 : fn == "p128_u3U0" ? 4 : 5;
  { double best = 1e18; for (int t = 0; t < 3000; t++) { unsigned x; uint64_t y = 3, q = __rdtscp(&x); for (int i = 0; i < 200; i++) __asm__ volatile("imul %0,%0\nimul %0,%0\nimul %0,%0\nimul %0,%0\nimul %0,%0" : "+r"(y)); q = __rdtscp(&x) - q; best = min(best, (double)q); } ratio = 3000 / best; }
  if (argc > 6 && string(v[6]) != "-") { ifstream f(v[6]); string nm; int k; while (f >> nm >> k) for (auto& b : bl) if (b.name == nm) { vector<int> o(k); for (auto& x : o) f >> x; if (k == b.n) for (int i = 0; i < k; i++) { b.off[abs(o[i]) - 1] = o[i] < 0; b.ord[i] = abs(o[i]) - 1; } } }
  auto legal = [&](const Block& b) { vector<int> pos(b.n); for (int i = 0; i < b.n; i++) pos[b.ord[i]] = i; for (int i = 0; i < b.n; i++) for (int j = i + 1; j < b.n; j++) if (pos[j] < pos[i]) for (auto& c : b.c) if (clash(c[i], c[j])) return false; return true; };
  for (auto& b : bl) { if (!legal(b)) { printf("illegal start in %s\n", b.name.c_str()); return 1; } emit(b); }
  double e0 = differ(); fill(1); double base = 1e9, cur = 1e9; for (int i = 0; i < 40; i++) { base = min(base, once(entry, 2)); cur = min(cur, once(code, 2)); }
  double start = cur, best = cur; vector<vector<int>> bo; vector<vector<char>> bf; for (auto& b : bl) bo.push_back(b.ord), bf.push_back(b.off); vector<int> pfs; for (int i = 0; i < bl[2].n; i++) if (bl[2].c[0][i].t.rfind("prefetch", 0) == 0) pfs.push_back(i); long ev = 0, acc = 0; timespec a, z; clock_gettime(CLOCK_MONOTONIC, &a); auto U = [&](int k) { return (int)(G() % k); }; auto E = [&]() { return (G() >> 11) * 0x1p-53; };
  auto movable = [&](Block& b, int i, int d) { int id = b.ord[i], j = i + d; if (j < 0 || j >= b.n) return false; int s = d > 0 ? 1 : -1; for (int p = i + s; p != j + s; p += s) for (auto& c : b.c) if (clash(c[id], c[b.ord[p]])) return false; b.ord.erase(b.ord.begin() + i); b.ord.insert(b.ord.begin() + j, id); return true; };
  while (secs > 0) { clock_gettime(CLOCK_MONOTONIC, &z); double el = z.tv_sec - a.tv_sec + 1e-9 * (z.tv_nsec - a.tv_nsec); if (el > secs) break; double T = T0 * (1 - el / secs) * (1 - el / secs) + 0.02;
    int which = U(5) < 2 ? 1 : 2; if (U(40) == 0) which = 0; Block& b = bl[which]; vector<int> keep = b.ord; vector<char> koff = b.off; int m = 1 + U(3), done = 0; if (which == 2 && pfs.size() && U(12) == 0) { b.off[pfs[U(pfs.size())]] ^= 1; done = 1; if (U(2)) m = 1; } for (int t = 0; t < 30 && done < m; t++) { if (U(3)) { int d = 1 + U(U(2) ? 3 : 12); done += movable(b, U(b.n), U(2) ? d : -d); } else { int i = U(b.n), d = 1 + U(8); if (i + d >= b.n) continue; vector<int> k2 = b.ord; if (movable(b, i, d) && (d == 1 || movable(b, i + d - 1, -(d - 1)))) done++; else b.ord = k2; } }
    if (!done) { b.ord = keep; continue; } emit(b); once(code, 1); double t = once(code, 2); ev++; if (t < cur + T * -log(E() + 1e-12) * 0.5) { cur = t; acc++; if (t < best) { double u = max(t, once(code, 4)); if (u < best) { best = u; for (size_t k = 0; k < bl.size(); k++) bo[k] = bl[k].ord, bf[k] = bl[k].off; } } } else { b.ord = keep; b.off = koff; emit(b); }
    if (ev % 3000 == 0) { vector<vector<int>> now; vector<vector<char>> nf; for (auto& q : bl) now.push_back(q.ord), nf.push_back(q.off); for (size_t k = 0; k < bl.size(); k++) { bl[k].ord = bo[k]; bl[k].off = bf[k]; emit(bl[k]); } best = once(code, 12); if (U(3) == 0) cur = best; else { for (size_t k = 0; k < bl.size(); k++) { bl[k].ord = now[k]; bl[k].off = nf[k]; emit(bl[k]); } cur = once(code, 6); } } }
  for (size_t k = 0; k < bl.size(); k++) { bl[k].ord = bo[k]; bl[k].off = bf[k]; emit(bl[k]); if (!legal(bl[k])) puts("illegal result"); }
  double e1 = differ(); fill(1); double b2 = 1e9, f2 = 1e9; vector<double> r; for (int i = 0; i < 60; i++) { double x = once(entry, 3), y = once(code, 3); b2 = min(b2, x); f2 = min(f2, y); r.push_back(y / x); } sort(r.begin(), r.end());
  int no = 0; for (char x : bf[2]) no += x; printf("%s seed %s T0 %.2f: entry %.1f, start %.1f, best %.1f; again entry %.1f ours %.1f cycles per tile, median ratio %.4f, %d of %d prefetches off (%ld timed, %ld taken, diff %.1e %.1e, clock %.3f)\n", fn.c_str(), v[4], T0, base, start, best, b2, f2, r[30], no, (int)pfs.size(), ev, acc, e0, e1, ratio);
  if (argc > 7) { ofstream f(v[7]); for (auto& b : bl) { f << b.name << ' ' << b.n; for (int x : b.ord) f << ' ' << (b.off[x] ? -x - 1 : x + 1); f << '\n'; } }
  return 0; }
