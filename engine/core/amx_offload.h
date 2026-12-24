// Frankenstein Fabric 4b: Raw Apple Silicon AMX_FMA16 (op=15) 3rd-Fabric Concurrent Prefill Engine for DankAttn.
// Piggybacks on DankAttn's existing encode_mm_in_ane / encode_mm_out_ane MTLSharedEvent window so
// GPU (Metal 4 NAX) + ANE (h17g) + CPU P-cores (AMX_FMA16) execute simultaneously with ZERO extra CB flushes
// and ZERO GPU pack/unpack kernels (reads/writes unified shared MTLBuffers directly!).
#pragma once
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <arm_neon.h>
#import <dispatch/dispatch.h>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sys/sysctl.h>
#include <vector>
#include "ane_offload.h"
#include "pack.h"

namespace dankattn {

struct AmxOffload {
  static constexpr uint32_t BANK_IN = 0;
  static constexpr uint32_t BANK_OUT = 1;
  static constexpr uint32_t NUM_BANKS = 2;

#define DANK_AMX_PTR_ROW_FLAGS(ptr, row, flags) \
  (((uint64_t)(ptr)) + (((uint64_t)((row) + (flags) * 64ULL)) << 56))
  static inline void hw_set()            { __asm__ volatile(".word 0x00201220" ::: "memory"); }
  static inline void hw_clr()            { __asm__ volatile(".word 0x00201221" ::: "memory"); }
  static inline void hw_ldx(uint64_t v)  { register uint64_t x0 __asm__("x0") = v; __asm__ volatile(".word 0x00201000" :: "r"(x0) : "memory"); }
  static inline void hw_ldy(uint64_t v)  { register uint64_t x0 __asm__("x0") = v; __asm__ volatile(".word 0x00201020" :: "r"(x0) : "memory"); }
  static inline void hw_stz(uint64_t v)  { register uint64_t x0 __asm__("x0") = v; __asm__ volatile(".word 0x002010a0" :: "r"(x0) : "memory"); }
  static inline void hw_fma16(uint64_t v){ register uint64_t x0 __asm__("x0") = v; __asm__ volatile(".word 0x002011e0" :: "r"(x0) : "memory"); }

  static uint32_t detect_perf_cores() {
    if (const char* env = getenv("DANKATTN_AMX_THREADS")) {
      int v = atoi(env);
      if (v >= 1 && v <= 64) return uint32_t(v);
    }
    uint32_t n = 0;
    size_t sz = sizeof(n);
    if (sysctlbyname("hw.perflevel0.physicalcpu", &n, &sz, NULL, 0) == 0 && n >= 2 && n <= 32) return n;
    return 8;
  }

  static void* alloc_aligned(size_t nbytes) {
    size_t sz = (nbytes + 16383u) & ~size_t(16383u);
    void* p = nullptr;
    if (posix_memalign(&p, 16384u, sz) != 0) return nullptr;
    memset(p, 0, sz);
    return p;
  }

  static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = uint32_t(b) << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
  }

  // Pack row-major [N, K] FP16 -> AMX-64 panels [N/64, K, 64] FP16
  static void pack_weight_f16_to_amx64(const __fp16* src, __fp16* dst, uint32_t N, uint32_t K) {
    const uint32_t nNB = N >> 6u;
    dispatch_apply(nNB, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t bn) {
      __fp16* panel = dst + bn * size_t(K) * 64u;
      const uint32_t rBase = uint32_t(bn) * 64u;
      for (uint32_t k = 0; k < K; k += 8u) {
        for (uint32_t r = 0; r < 64u; r += 8u) {
          float16x8_t r0 = vld1q_f16(src + size_t(rBase + r + 0) * K + k);
          float16x8_t r1 = vld1q_f16(src + size_t(rBase + r + 1) * K + k);
          float16x8_t r2 = vld1q_f16(src + size_t(rBase + r + 2) * K + k);
          float16x8_t r3 = vld1q_f16(src + size_t(rBase + r + 3) * K + k);
          float16x8_t r4 = vld1q_f16(src + size_t(rBase + r + 4) * K + k);
          float16x8_t r5 = vld1q_f16(src + size_t(rBase + r + 5) * K + k);
          float16x8_t r6 = vld1q_f16(src + size_t(rBase + r + 6) * K + k);
          float16x8_t r7 = vld1q_f16(src + size_t(rBase + r + 7) * K + k);
          float16x8_t t0 = vtrn1q_f16(r0, r1), t1 = vtrn2q_f16(r0, r1);
          float16x8_t t2 = vtrn1q_f16(r2, r3), t3 = vtrn2q_f16(r2, r3);
          float16x8_t t4 = vtrn1q_f16(r4, r5), t5 = vtrn2q_f16(r4, r5);
          float16x8_t t6 = vtrn1q_f16(r6, r7), t7 = vtrn2q_f16(r6, r7);
          uint32x4_t u0 = vtrn1q_u32(vreinterpretq_u32_f16(t0), vreinterpretq_u32_f16(t2));
          uint32x4_t u1 = vtrn2q_u32(vreinterpretq_u32_f16(t0), vreinterpretq_u32_f16(t2));
          uint32x4_t u2 = vtrn1q_u32(vreinterpretq_u32_f16(t1), vreinterpretq_u32_f16(t3));
          uint32x4_t u3 = vtrn2q_u32(vreinterpretq_u32_f16(t1), vreinterpretq_u32_f16(t3));
          uint32x4_t u4 = vtrn1q_u32(vreinterpretq_u32_f16(t4), vreinterpretq_u32_f16(t6));
          uint32x4_t u5 = vtrn2q_u32(vreinterpretq_u32_f16(t4), vreinterpretq_u32_f16(t6));
          uint32x4_t u6 = vtrn1q_u32(vreinterpretq_u32_f16(t5), vreinterpretq_u32_f16(t7));
          uint32x4_t u7 = vtrn2q_u32(vreinterpretq_u32_f16(t5), vreinterpretq_u32_f16(t7));
          vst1q_f16(panel + size_t(k + 0) * 64u + r, vreinterpretq_f16_u64(vtrn1q_u64(vreinterpretq_u64_u32(u0), vreinterpretq_u64_u32(u4))));
          vst1q_f16(panel + size_t(k + 4) * 64u + r, vreinterpretq_f16_u64(vtrn2q_u64(vreinterpretq_u64_u32(u0), vreinterpretq_u64_u32(u4))));
          vst1q_f16(panel + size_t(k + 2) * 64u + r, vreinterpretq_f16_u64(vtrn1q_u64(vreinterpretq_u64_u32(u1), vreinterpretq_u64_u32(u5))));
          vst1q_f16(panel + size_t(k + 6) * 64u + r, vreinterpretq_f16_u64(vtrn2q_u64(vreinterpretq_u64_u32(u1), vreinterpretq_u64_u32(u5))));
          vst1q_f16(panel + size_t(k + 1) * 64u + r, vreinterpretq_f16_u64(vtrn1q_u64(vreinterpretq_u64_u32(u2), vreinterpretq_u64_u32(u6))));
          vst1q_f16(panel + size_t(k + 5) * 64u + r, vreinterpretq_f16_u64(vtrn2q_u64(vreinterpretq_u64_u32(u2), vreinterpretq_u64_u32(u6))));
          vst1q_f16(panel + size_t(k + 3) * 64u + r, vreinterpretq_f16_u64(vtrn1q_u64(vreinterpretq_u64_u32(u3), vreinterpretq_u64_u32(u7))));
          vst1q_f16(panel + size_t(k + 7) * 64u + r, vreinterpretq_f16_u64(vtrn2q_u64(vreinterpretq_u64_u32(u3), vreinterpretq_u64_u32(u7))));
        }
      }
    });
  }

  // Multi-core NEON FP32 row-major [B, K] -> AMX-32 panels [B/32, K, 32] FP16 (B multiple of 32)
  static void pack_f32_to_amx32(const float* src, __fp16* dst, uint32_t B, uint32_t K) {
    const uint32_t nMB = B >> 5u;
    dispatch_apply(nMB, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t bm) {
      __fp16* panel = dst + bm * size_t(K) * 32u;
      const uint32_t rBase = uint32_t(bm) * 32u;
      for (uint32_t k = 0; k < K; k += 8u) {
        for (uint32_t r = 0; r < 32u; r += 8u) {
          float16x8_t rows[8];
          for (uint32_t j = 0; j < 8u; ++j) {
            const float* sr = src + size_t(rBase + r + j) * K + k;
            rows[j] = vcombine_f16(vcvt_f16_f32(vld1q_f32(sr)), vcvt_f16_f32(vld1q_f32(sr + 4)));
          }
          float16x8_t t0 = vtrn1q_f16(rows[0], rows[1]), t1 = vtrn2q_f16(rows[0], rows[1]);
          float16x8_t t2 = vtrn1q_f16(rows[2], rows[3]), t3 = vtrn2q_f16(rows[2], rows[3]);
          float16x8_t t4 = vtrn1q_f16(rows[4], rows[5]), t5 = vtrn2q_f16(rows[4], rows[5]);
          float16x8_t t6 = vtrn1q_f16(rows[6], rows[7]), t7 = vtrn2q_f16(rows[6], rows[7]);
          uint32x4_t u0 = vtrn1q_u32(vreinterpretq_u32_f16(t0), vreinterpretq_u32_f16(t2));
          uint32x4_t u1 = vtrn2q_u32(vreinterpretq_u32_f16(t0), vreinterpretq_u32_f16(t2));
          uint32x4_t u2 = vtrn1q_u32(vreinterpretq_u32_f16(t1), vreinterpretq_u32_f16(t3));
          uint32x4_t u3 = vtrn2q_u32(vreinterpretq_u32_f16(t1), vreinterpretq_u32_f16(t3));
          uint32x4_t u4 = vtrn1q_u32(vreinterpretq_u32_f16(t4), vreinterpretq_u32_f16(t6));
          uint32x4_t u5 = vtrn2q_u32(vreinterpretq_u32_f16(t4), vreinterpretq_u32_f16(t6));
          uint32x4_t u6 = vtrn1q_u32(vreinterpretq_u32_f16(t5), vreinterpretq_u32_f16(t7));
          uint32x4_t u7 = vtrn2q_u32(vreinterpretq_u32_f16(t5), vreinterpretq_u32_f16(t7));
          vst1q_f16(panel + size_t(k + 0) * 32u + r, vreinterpretq_f16_u64(vtrn1q_u64(vreinterpretq_u64_u32(u0), vreinterpretq_u64_u32(u4))));
          vst1q_f16(panel + size_t(k + 4) * 32u + r, vreinterpretq_f16_u64(vtrn2q_u64(vreinterpretq_u64_u32(u0), vreinterpretq_u64_u32(u4))));
          vst1q_f16(panel + size_t(k + 2) * 32u + r, vreinterpretq_f16_u64(vtrn1q_u64(vreinterpretq_u64_u32(u1), vreinterpretq_u64_u32(u5))));
          vst1q_f16(panel + size_t(k + 6) * 32u + r, vreinterpretq_f16_u64(vtrn2q_u64(vreinterpretq_u64_u32(u1), vreinterpretq_u64_u32(u5))));
          vst1q_f16(panel + size_t(k + 1) * 32u + r, vreinterpretq_f16_u64(vtrn1q_u64(vreinterpretq_u64_u32(u2), vreinterpretq_u64_u32(u6))));
          vst1q_f16(panel + size_t(k + 5) * 32u + r, vreinterpretq_f16_u64(vtrn2q_u64(vreinterpretq_u64_u32(u2), vreinterpretq_u64_u32(u6))));
          vst1q_f16(panel + size_t(k + 3) * 32u + r, vreinterpretq_f16_u64(vtrn1q_u64(vreinterpretq_u64_u32(u3), vreinterpretq_u64_u32(u7))));
          vst1q_f16(panel + size_t(k + 7) * 32u + r, vreinterpretq_f16_u64(vtrn2q_u64(vreinterpretq_u64_u32(u3), vreinterpretq_u64_u32(u7))));
        }
      }
    });
  }

  // Multi-core DankAttn 16x32 frag-layout (BF16 or FP16) [M, K] rows [row0 .. row0+B) -> AMX-32 panels [B/32, K, 32] FP16
  // Handles both 16-aligned and unaligned row0 (stitches across adjacent 16-row frag blocks cleanly).
  static void pack_frag_to_amx32(const uint16_t* src, __fp16* dst, uint32_t row0, uint32_t B, uint32_t K, bool is_fp16) {
    const uint32_t nMB = B >> 5u;
    const uint32_t kBlks = K >> 5u;
    const uint32_t rem = row0 & 15u;
    dispatch_apply(nMB, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t bm) {
      __fp16* panel = dst + bm * size_t(K) * 32u;
      for (uint32_t half16 = 0; half16 < 2u; ++half16) {
        const uint32_t rb = (row0 >> 4u) + uint32_t(bm) * 2u + half16;
        const uint32_t rOff = half16 * 16u;
        for (uint32_t kb = 0; kb < kBlks; ++kb) {
          const uint16_t* blk0 = src + (size_t(rb) * kBlks + kb) * 512u;
          const uint16_t* blk1 = rem ? (src + (size_t(rb + 1u) * kBlks + kb) * 512u) : nullptr;
          const uint32_t kBase = kb * 32u;
          for (uint32_t tid = 0; tid < 128u; ++tid) {
            const uint32_t l = tid >> 2u;
            const uint32_t q = tid & 3u;
            const uint32_t mm = ((l >> 1u) & 3u) | (((l >> 4u) & 1u) << 2u) | ((q & 1u) << 3u);
            const uint32_t kk = ((l & 1u) << 2u) | (((l >> 3u) & 1u) << 3u) | ((q >> 1u) << 4u);
            const uint16_t* v4;
            uint32_t dm;
            if (rem == 0u) {
              v4 = blk0 + tid * 4u;
              dm = mm;
            } else if (mm >= rem) {
              v4 = blk0 + tid * 4u;
              dm = mm - rem;
            } else {
              v4 = blk1 + tid * 4u;
              dm = 16u - rem + mm;
            }
            if (is_fp16) {
              const __fp16* h4 = (const __fp16*)v4;
              panel[size_t(kBase + kk + 0u) * 32u + rOff + dm] = h4[0];
              panel[size_t(kBase + kk + 1u) * 32u + rOff + dm] = h4[1];
              panel[size_t(kBase + kk + 2u) * 32u + rOff + dm] = h4[2];
              panel[size_t(kBase + kk + 3u) * 32u + rOff + dm] = h4[3];
            } else {
              panel[size_t(kBase + kk + 0u) * 32u + rOff + dm] = (__fp16)bf16_to_f32(v4[0]);
              panel[size_t(kBase + kk + 1u) * 32u + rOff + dm] = (__fp16)bf16_to_f32(v4[1]);
              panel[size_t(kBase + kk + 2u) * 32u + rOff + dm] = (__fp16)bf16_to_f32(v4[2]);
              panel[size_t(kBase + kk + 3u) * 32u + rOff + dm] = (__fp16)bf16_to_f32(v4[3]);
            }
          }
        }
      }
    });
  }

  static inline void run_panel_32x64(const __fp16* ap, const __fp16* bp, uint32_t K, float acc[32][64]) {
    const uint64_t OP_SKIPZ = (1ULL << 27);
    __attribute__((aligned(128))) __fp16 zBuf[64][32];
    memset(acc, 0, sizeof(float) * 32u * 64u);
    for (uint32_t kb = 0; kb < K; kb += 512u) {
      const uint32_t kEnd = (kb + 512u < K) ? (kb + 512u) : K;
      for (uint32_t k = kb; k < kEnd; k += 4u) {
        hw_ldy(DANK_AMX_PTR_ROW_FLAGS(ap + size_t(k + 0) * 32u, 0, 1));
        hw_ldy(DANK_AMX_PTR_ROW_FLAGS(ap + size_t(k + 2) * 32u, 2, 1));
        hw_ldx(DANK_AMX_PTR_ROW_FLAGS(bp + size_t(k + 0) * 64u, 0, 1));
        hw_ldx(DANK_AMX_PTR_ROW_FLAGS(bp + size_t(k + 1) * 64u, 2, 1));
        hw_ldx(DANK_AMX_PTR_ROW_FLAGS(bp + size_t(k + 2) * 64u, 4, 1));
        hw_ldx(DANK_AMX_PTR_ROW_FLAGS(bp + size_t(k + 3) * 64u, 6, 1));
        const uint64_t f0 = (k == kb) ? OP_SKIPZ : 0ULL;
        hw_fma16(f0 | (0ULL << 20) | (  0ULL << 10) | (  0ULL << 0));
        hw_fma16(f0 | (1ULL << 20) | ( 64ULL << 10) | (  0ULL << 0));
        hw_fma16(     (0ULL << 20) | (128ULL << 10) | ( 64ULL << 0));
        hw_fma16(     (1ULL << 20) | (192ULL << 10) | ( 64ULL << 0));
        hw_fma16(     (0ULL << 20) | (256ULL << 10) | (128ULL << 0));
        hw_fma16(     (1ULL << 20) | (320ULL << 10) | (128ULL << 0));
        hw_fma16(     (0ULL << 20) | (384ULL << 10) | (192ULL << 0));
        hw_fma16(     (1ULL << 20) | (448ULL << 10) | (192ULL << 0));
      }
      for (int r = 0; r < 64; ++r) hw_stz(DANK_AMX_PTR_ROW_FLAGS(zBuf[r], r, 0));
      for (int r = 0; r < 32; ++r) {
        const __fp16* eRow = zBuf[r * 2 + 0];
        const __fp16* oRow = zBuf[r * 2 + 1];
        float* dst = acc[r];
        for (int c = 0; c < 32; c += 8) {
          vst1q_f32(dst + c + 0,      vaddq_f32(vld1q_f32(dst + c + 0),      vcvt_f32_f16(vld1_f16(eRow + c + 0))));
          vst1q_f32(dst + c + 4,      vaddq_f32(vld1q_f32(dst + c + 4),      vcvt_f32_f16(vld1_f16(eRow + c + 4))));
          vst1q_f32(dst + 32 + c + 0, vaddq_f32(vld1q_f32(dst + 32 + c + 0), vcvt_f32_f16(vld1_f16(oRow + c + 0))));
          vst1q_f32(dst + 32 + c + 4, vaddq_f32(vld1q_f32(dst + 32 + c + 4), vcvt_f32_f16(vld1_f16(oRow + c + 4))));
        }
      }
    }
  }

  struct LayerW {
    uint32_t K = 0, N = 0;
    __fp16* wp = nullptr;
    bool ready = false;
  };

  bool enabled = false;
  uint32_t rows_in = 0;   // rows stolen from GPU for mm.in (multiple of 32, e.g. 256)
  uint32_t rows_out = 0;  // rows stolen from GPU for mm.out (multiple of 32, e.g. 256)
  uint32_t n_workers = 8;
  uint32_t max_k = 0;
  uint32_t max_rows = 0;
  __fp16* xp_scratch = nullptr;

  id<MTLSharedEvent> done_ev = nil;
  dispatch_queue_t ev_q = nil;
  MTLSharedEventListener* listener = nil;
  uint64_t seq = 0;

  std::vector<LayerW> bank[NUM_BANKS];
  std::atomic<uint64_t> eval_count[NUM_BANKS] = {};
  std::atomic<uint64_t> eval_us_total[NUM_BANKS] = {};

  bool init(id<MTLDevice> dev, const std::vector<const Lin*>& w_in, uint32_t r_in,
            const std::vector<const Lin*>& w_out, uint32_t r_out) {
    rows_in = (r_in / 32u) * 32u;
    rows_out = (r_out / 32u) * 32u;
    if (rows_in == 0 && rows_out == 0) return false;
    n_workers = detect_perf_cores();
    done_ev = [dev newSharedEvent];
    done_ev.signaledValue = 0;
    ev_q = dispatch_queue_create("dankattn.amx.offload", DISPATCH_QUEUE_SERIAL);
    listener = [[MTLSharedEventListener alloc] initWithDispatchQueue:ev_q];
    if (!done_ev || !listener) return false;

    auto t0 = std::chrono::steady_clock::now();
    size_t total_bytes = 0;
    auto stage_bank = [&](uint32_t bid, const std::vector<const Lin*>& ws, uint32_t rows) {
      if (!rows || ws.empty()) return 0u;
      bank[bid].resize(ws.size());
      uint32_t ok = 0;
      for (size_t li = 0; li < ws.size(); ++li) {
        const Lin* w = ws[li];
        if (!w || (w->K & 7u) != 0 || (w->N & 63u) != 0) continue;
        std::vector<__fp16> fp16_w;
        if (!AneOffload::dequant_lin_fp16(*w, fp16_w)) continue;
        const size_t bytes = size_t(w->N) * size_t(w->K) * sizeof(__fp16);
        __fp16* packed = (__fp16*)alloc_aligned(bytes);
        if (!packed) continue;
        pack_weight_f16_to_amx64(fp16_w.data(), packed, w->N, w->K);
        bank[bid][li] = {w->K, w->N, packed, true};
        max_k = std::max(max_k, w->K);
        max_rows = std::max(max_rows, rows);
        total_bytes += bytes;
        ok++;
      }
      return ok;
    };

    const uint32_t ok_in = stage_bank(BANK_IN, w_in, rows_in);
    const uint32_t ok_out = stage_bank(BANK_OUT, w_out, rows_out);
    if (!ok_in && !ok_out) return false;
    xp_scratch = (__fp16*)alloc_aligned(size_t(max_rows) * size_t(max_k) * sizeof(__fp16));
    if (!xp_scratch) return false;

    enabled = true;
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    fprintf(stderr, "dankattn: AMX_FMA16 3rd-fabric ready (%u P-cores, in=%u[M=%u] out=%u[M=%u], %.0f MB packed in %.0f ms)\n",
            n_workers, ok_in, rows_in, ok_out, rows_out, double(total_bytes) / (1024.0 * 1024.0), ms);
    return true;
  }

  uint32_t rows_for(uint32_t bid, uint32_t li, uint32_t avail_gpu_rows) const {
    if (!enabled || bid >= NUM_BANKS) return 0;
    const uint32_t r = (bid == BANK_IN) ? rows_in : rows_out;
    if (!r || li >= bank[bid].size() || !bank[bid][li].ready) return 0;
    // Always keep >= 1024 rows on GPU so Metal NAX stays well-saturated
    if (avail_gpu_rows < r + 1024u) return 0;
    return r;
  }

  void submit_f32(id<MTLSharedEvent> req_ev, uint64_t wait_val, uint64_t done_val,
                  uint32_t bid, uint32_t li, const float* x_row0, float* y_row0, uint32_t rows) {
    const LayerW& lw = bank[bid][li];
    const __fp16* wp = lw.wp;
    const uint32_t K = lw.K, N = lw.N, nW = n_workers;
    __fp16* xp = xp_scratch;
    id<MTLSharedEvent> dev_done = done_ev;
    std::atomic<uint64_t>* ec = &eval_count[bid];
    std::atomic<uint64_t>* eu = &eval_us_total[bid];

    [req_ev notifyListener:listener atValue:wait_val block:^(id<MTLSharedEvent>, uint64_t) {
      auto t0 = std::chrono::steady_clock::now();
      pack_f32_to_amx32(x_row0, xp, rows, K);
      const uint32_t nMB = rows >> 5u;
      const uint32_t nNB = N >> 6u;
      const uint32_t workers = (nW < nNB) ? nW : nNB;
      dispatch_apply(workers, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t wid) {
        const uint32_t bn0 = uint32_t((wid * nNB) / workers);
        const uint32_t bn1 = uint32_t(((wid + 1u) * nNB) / workers);
        __attribute__((aligned(128))) float acc[32][64];
        hw_set();
        for (uint32_t bn = bn0; bn < bn1; ++bn) {
          const __fp16* bp = wp + size_t(bn) * size_t(K) * 64u;
          for (uint32_t bm = 0; bm < nMB; ++bm) {
            const __fp16* ap = xp + size_t(bm) * size_t(K) * 32u;
            run_panel_32x64(ap, bp, K, acc);
            for (uint32_t r = 0; r < 32u; ++r) {
              memcpy(y_row0 + size_t(bm * 32u + r) * size_t(N) + size_t(bn) * 64u, acc[r], 64u * sizeof(float));
            }
          }
        }
        hw_clr();
      });
      auto t1 = std::chrono::steady_clock::now();
      ec->fetch_add(1, std::memory_order_relaxed);
      eu->fetch_add(uint64_t(std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count()), std::memory_order_relaxed);
      dev_done.signaledValue = done_val;
    }];
  }

  void submit_frag(id<MTLSharedEvent> req_ev, uint64_t wait_val, uint64_t done_val,
                   uint32_t bid, uint32_t li, const uint16_t* of_base, uint32_t row0,
                   float* y_row0, uint32_t rows, bool is_fp16) {
    const LayerW& lw = bank[bid][li];
    const __fp16* wp = lw.wp;
    const uint32_t K = lw.K, N = lw.N, nW = n_workers;
    __fp16* xp = xp_scratch;
    id<MTLSharedEvent> dev_done = done_ev;
    std::atomic<uint64_t>* ec = &eval_count[bid];
    std::atomic<uint64_t>* eu = &eval_us_total[bid];

    [req_ev notifyListener:listener atValue:wait_val block:^(id<MTLSharedEvent>, uint64_t) {
      auto t0 = std::chrono::steady_clock::now();
      pack_frag_to_amx32(of_base, xp, row0, rows, K, is_fp16);
      const uint32_t nMB = rows >> 5u;
      const uint32_t nNB = N >> 6u;
      const uint32_t workers = (nW < nNB) ? nW : nNB;
      dispatch_apply(workers, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t wid) {
        const uint32_t bn0 = uint32_t((wid * nNB) / workers);
        const uint32_t bn1 = uint32_t(((wid + 1u) * nNB) / workers);
        __attribute__((aligned(128))) float acc[32][64];
        hw_set();
        for (uint32_t bn = bn0; bn < bn1; ++bn) {
          const __fp16* bp = wp + size_t(bn) * size_t(K) * 64u;
          for (uint32_t bm = 0; bm < nMB; ++bm) {
            const __fp16* ap = xp + size_t(bm) * size_t(K) * 32u;
            run_panel_32x64(ap, bp, K, acc);
            for (uint32_t r = 0; r < 32u; ++r) {
              memcpy(y_row0 + size_t(bm * 32u + r) * size_t(N) + size_t(bn) * 64u, acc[r], 64u * sizeof(float));
            }
          }
        }
        hw_clr();
      });
      auto t1 = std::chrono::steady_clock::now();
      ec->fetch_add(1, std::memory_order_relaxed);
      eu->fetch_add(uint64_t(std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count()), std::memory_order_relaxed);
      dev_done.signaledValue = done_val;
    }];
  }

  void teardown() {
    if (ev_q) dispatch_sync(ev_q, ^{});
    const char* names[NUM_BANKS] = {"in", "out"};
    for (uint32_t b = 0; b < NUM_BANKS; ++b) {
      const uint64_t ec = eval_count[b].load();
      if (ec > 0) {
        fprintf(stderr, "dankattn: AMX[%s] stats: %llu calls, avg %.2f ms (total %.1f ms)\n",
                names[b], (unsigned long long)ec, double(eval_us_total[b].load()) / double(ec) / 1000.0,
                double(eval_us_total[b].load()) / 1000.0);
      }
      for (auto& lw : bank[b]) {
        if (lw.wp) { free(lw.wp); lw.wp = nullptr; }
      }
      bank[b].clear();
    }
    if (xp_scratch) { free(xp_scratch); xp_scratch = nullptr; }
    listener = nil;
    done_ev = nil;
    ev_q = nil;
    enabled = false;
  }

  ~AmxOffload() { teardown(); }
};

}  // namespace dankattn
