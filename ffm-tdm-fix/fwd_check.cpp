// Launch an AITER gfx1250 bf16 FMHA forward .co (batch or varlen ABI, no torch) with the host
// launchers' KernelArgs / grid, and compare against an fp64 CPU reference.
// usage: fwd_check <batch|varlen> <co> <symbol> <Dq> <Dv> <opt> <causal> <H> <S0> [S1 ...]
//   batch : one sequence of S0 tokens per head (bshd, B=1), as asm_fmha_fwd_with_sink.cu
//   varlen: sequences S0..Sn-1 packed [token, head, dim], cu_seqlens = prefix sums, as asm_fmha_fwd_with_sink_varlen.cu
// env SINK = value of the per-head sink buffer (default 0; -1e30 = no effect, for kernels built with ENABLE_SINK).
// Prints: err=<max abs err vs fp64 reference> bad=<elements with err >= 0.1> hash=<FNV-1a of the output bytes>
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <vector>
#include <cmath>
#include <algorithm>
#include <string>
#define CK(x) do{hipError_t e=(x); if(e){printf("%s:%d %s\n",__FILE__,__LINE__,hipGetErrorString(e)); exit(2);}}while(0)
#pragma pack(push,1)
struct BatchArgs {
  void* d_addr; const void* q_addr; const void* k_addr; const void* v_addr; void* lse_addr;
  float scalar; int q_seq_len, q_seqs, q_ts, q_hs, q_bas, gqa, k_seqs, k_hs, k_bas, opt, lse,
  kv_seq_len, q_head_num, v_seqs, v_hs, v_bas, d_seqs, d_hs, d_bas, lse_hs; void* sink_addr;
};
struct VarlenArgs {
  void* d_addr; const void* q_addr; const void* k_addr; const void* v_addr; void* lse_addr;
  const void* qseq_addr; const void* kseq_addr; float scalar; int gqa, q_head_num, opt, lse, max_q_len; void* sink_addr;
  int q_hs, k_hs, v_hs, d_hs, q_seqs, k_seqs, v_seqs, d_seqs;  // only sent for D192x128 (120 B)
};
#pragma pack(pop)
static uint16_t bfrnd(float f) { uint32_t u; memcpy(&u, &f, 4); return u >> 16; }
static double bf2d(uint16_t h) { uint32_t u = (uint32_t)h << 16; float f; memcpy(&f, &u, 4); return f; }
static std::vector<uint16_t> fill(size_t n, uint32_t seed) {
  std::vector<uint16_t> h(n);
  for (size_t i = 0; i < n; i++) h[i] = bfrnd((((i + seed) * 2654435761u) % 2001) / 1000.f - 1.f);
  return h;
}
int main(int argc, char** argv) {
  bool varlen = !strcmp(argv[1], "varlen");
  const char* co = argv[2]; const char* sym = argv[3];
  int Dq = atoi(argv[4]), Dv = atoi(argv[5]), opt = atoi(argv[6]), causal = atoi(argv[7]), H = atoi(argv[8]);
  std::vector<int> L; for (int i = 9; i < argc; i++) L.push_back(atoi(argv[i]));
  if (!varlen) L.resize(1);
  int B = L.size(), total = 0, maxq = 0; std::vector<int> cu(1, 0);
  for (int l : L) { total += l; maxq = std::max(maxq, l); cu.push_back(total); }
  size_t nq = (size_t)total * H * Dq, nv = (size_t)total * H * Dv;
  auto hq = fill(nq, 1), hk = fill(nq, 7), hv = fill(nv, 13);
  void *q, *k, *v, *o, *lse, *sink, *dcu;
  CK(hipMalloc(&q, nq * 2)); CK(hipMalloc(&k, nq * 2)); CK(hipMalloc(&v, nv * 2)); CK(hipMalloc(&o, nv * 2));
  CK(hipMemset(o, 0, nv * 2));
  CK(hipMalloc(&lse, (size_t)H * total * 4)); CK(hipMalloc(&sink, 4096)); { float sv = getenv("SINK") ? atof(getenv("SINK")) : 0.f; std::vector<float> sh(1024, sv); CK(hipMemcpy(sink, sh.data(), 4096, hipMemcpyHostToDevice)); }
  CK(hipMalloc(&dcu, (B + 1) * 4)); CK(hipMemcpy(dcu, cu.data(), (B + 1) * 4, hipMemcpyHostToDevice));
  CK(hipMemcpy(q, hq.data(), nq * 2, hipMemcpyHostToDevice)); CK(hipMemcpy(k, hk.data(), nq * 2, hipMemcpyHostToDevice));
  CK(hipMemcpy(v, hv.data(), nv * 2, hipMemcpyHostToDevice));
  float scale = 1.f / sqrtf((float)Dq);
  hipModule_t m; hipFunction_t f;
  CK(hipModuleLoad(&m, co)); CK(hipModuleGetFunction(&f, m, sym));
  int gdx, gdy, gdz = 1; bool remap = opt & 4; void* kargs; size_t asz;
  BatchArgs ba; VarlenArgs va; memset(&ba, 0, sizeof ba); memset(&va, 0, sizeof va);
  if (!varlen) {
    int S = L[0], seq = H * Dq * 2, hs = Dq * 2, bas = S * seq;
    ba.d_addr = o; ba.q_addr = q; ba.k_addr = k; ba.v_addr = v; ba.lse_addr = lse; ba.scalar = scale;
    ba.q_seq_len = S; ba.q_seqs = seq; ba.q_ts = 128 * seq; ba.q_hs = hs; ba.q_bas = bas; ba.gqa = 1;
    ba.k_seqs = seq; ba.k_hs = hs; ba.k_bas = bas; ba.opt = opt; ba.lse = 1; ba.kv_seq_len = S; ba.q_head_num = H;
    ba.v_seqs = seq; ba.v_hs = hs; ba.v_bas = bas; ba.d_seqs = seq; ba.d_hs = hs; ba.d_bas = bas; ba.lse_hs = S * 4; ba.sink_addr = sink;
    int tiles = (S + 127) / 128; gdx = (opt & 2) ? (tiles + 1) / 2 : tiles; gdy = H; kargs = &ba; asz = sizeof ba;
  } else {
    va.d_addr = o; va.q_addr = q; va.k_addr = k; va.v_addr = v; va.lse_addr = lse; va.qseq_addr = dcu; va.kseq_addr = dcu;
    va.scalar = scale; va.gqa = 1; va.q_head_num = H; va.opt = opt; va.lse = 1; va.max_q_len = maxq; va.sink_addr = sink;
    bool strided = Dq == 192;
    va.q_hs = Dq * 2; va.k_hs = Dq * 2; va.v_hs = Dv * 2; va.d_hs = Dv * 2;
    va.q_seqs = H * Dq * 2; va.k_seqs = H * Dq * 2; va.v_seqs = H * Dv * 2; va.d_seqs = H * Dv * 2;
    int tiles = (maxq + 127) / 128; gdx = (opt & 2) ? (tiles + 1) / 2 : tiles;
    if (strided && !(opt & 4) && gdx % 2 == 0 && (long)maxq * B != total) gdx++;  // launch_width_odd
    gdy = H; gdz = B; kargs = &va; asz = strided ? sizeof va : offsetof(VarlenArgs, q_hs);
  }
  void* cfg[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, kargs, HIP_LAUNCH_PARAM_BUFFER_SIZE, &asz, HIP_LAUNCH_PARAM_END};
  printf("launch grid %d %d %d args %zu B opt=%d\n", remap ? gdy : gdx, remap ? gdx : gdy, gdz, asz, opt); fflush(stdout);
  CK(hipModuleLaunchKernel(f, remap ? gdy : gdx, remap ? gdx : gdy, gdz, 128, 1, 1, 0, 0, nullptr, cfg));
  CK(hipDeviceSynchronize());
  std::vector<uint16_t> r(nv); CK(hipMemcpy(r.data(), o, nv * 2, hipMemcpyDeviceToHost));
  uint64_t hash = 1469598103934665603ull; for (auto x : r) { hash ^= x & 0xff; hash *= 1099511628211ull; hash ^= x >> 8; hash *= 1099511628211ull; }
  double maxerr = 0; long bad = 0, nan = 0;
  for (int b = 0; b < B; b++) { int S = L[b], base = cu[b];
    for (int hh = 0; hh < H; hh++) for (int i = 0; i < S; i++) {
      std::vector<double> sc(S); double mx = -1e30;
      for (int j = 0; j < S; j++) { if (causal && j > i) { sc[j] = -1e30; continue; } double a = 0;
        for (int d = 0; d < Dq; d++) a += bf2d(hq[((size_t)(base + i) * H + hh) * Dq + d]) * bf2d(hk[((size_t)(base + j) * H + hh) * Dq + d]);
        sc[j] = a * (double)scale; mx = std::max(mx, sc[j]); }
      double den = 0; for (int j = 0; j < S; j++) { sc[j] = sc[j] <= -1e29 ? 0 : exp(sc[j] - mx); den += sc[j]; }
      for (int d = 0; d < Dv; d++) { double a = 0; for (int j = 0; j < S; j++) a += sc[j] * bf2d(hv[((size_t)(base + j) * H + hh) * Dv + d]);
        double got = bf2d(r[((size_t)(base + i) * H + hh) * Dv + d]); double e = fabs(a / den - got);
        if (got != got) nan++; if (!(e < 0.1)) bad++; if (e == e) maxerr = std::max(maxerr, e); } } }
  printf("err=%g bad=%ld nan=%ld hash=%016llx\n", maxerr, bad, nan, (unsigned long long)hash);
}
