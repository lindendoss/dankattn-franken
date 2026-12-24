// Zero-copy IOSurface <-> Metal FP16 planar pack/unpack kernels for ANE parallel prefill offload.
// ANE baked 1x1 conv uses planar [1, C, 1, M_ane] FP16 layout (64-byte row aligned when M_ane % 32 == 0).
#include <metal_stdlib>
using namespace metal;

#include "common.metal"

struct AnePackArgs {
  uint row0;   // starting row in the full [M, C] buffer (M_gpu)
  uint M_ane;  // number of rows offloaded to ANE (multiple of 32)
  uint C;      // channel width (K for pack, N for unpack, multiple of 32)
};

// Vectorized 32x32 float4 -> half4 transpose: row-major FP32 [M, K] -> planar FP16 [K, M_ane] IOSurface.
// Grid: ((M_ane + 31) / 32, (K + 31) / 32, 1), TG: (8, 32, 1)
kernel void ane_pack_f32_to_planar_f16(device const float4* src [[buffer(0)]],
                                       device half4* dst [[buffer(1)]],
                                       constant AnePackArgs& a [[buffer(2)]],
                                       uint2 tg [[threadgroup_position_in_grid]],
                                       uint2 lid [[thread_position_in_threadgroup]]) {
  threadgroup half tile[32][33];
  const uint m0 = tg.x * 32u, k0 = tg.y * 32u;
  const uint M4 = a.M_ane >> 2, C4 = a.C >> 2;
  const uint m_in = m0 + lid.y;
  const uint k_in4 = (k0 >> 2) + lid.x;
  if (m_in < a.M_ane && k_in4 < C4) {
    const float4 v = src[size_t(a.row0 + m_in) * C4 + k_in4];
    tile[lid.y][lid.x * 4u + 0u] = half(v.x);
    tile[lid.y][lid.x * 4u + 1u] = half(v.y);
    tile[lid.y][lid.x * 4u + 2u] = half(v.z);
    tile[lid.y][lid.x * 4u + 3u] = half(v.w);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint k_out = k0 + lid.y;
  const uint m_out4 = (m0 >> 2) + lid.x;
  if (k_out < a.C && m_out4 < M4) {
    dst[size_t(k_out) * M4 + m_out4] = half4(
        tile[lid.x * 4u + 0u][lid.y],
        tile[lid.x * 4u + 1u][lid.y],
        tile[lid.x * 4u + 2u][lid.y],
        tile[lid.x * 4u + 3u][lid.y]);
  }
}

// Vectorized 16x32 frag-layout BF16/FP16 [M, K] -> planar FP16 [K, M_ane] IOSurface buffer.
// Each TG (128 threads) loads one exact 16x32 register-direct frag block as 128 coalesced act4_t loads
// and writes 128 coalesced half4 planar outputs (zero scattered frag_off loads!).
// Grid: ((M_ane + 15) / 16, (K + 31) / 32, 1), TG: (128, 1, 1)
kernel void ane_pack_frag_to_planar_f16(device const act4_t* src [[buffer(0)]],
                                        device half4* dst [[buffer(1)]],
                                        constant AnePackArgs& a [[buffer(2)]],
                                        uint2 tg [[threadgroup_position_in_grid]],
                                        uint tid [[thread_index_in_threadgroup]]) {
  threadgroup half tile[16][33];
  const uint m0 = tg.x * 16u, k0 = tg.y * 32u;
  if (m0 < a.M_ane && k0 < a.C) {
    const uint abs_row = a.row0 + m0;
    const uint row_blk = abs_row >> 4;
    const uint rem = abs_row & 15u;
    const uint k_blk = k0 >> 5;
    const size_t k_stride = size_t(a.C >> 5) * 128u;
    const uint l = tid >> 2;
    const uint q = tid & 3u;
    const uint mm = ((l >> 1) & 3u) | (((l >> 4) & 1u) << 2) | ((q & 1u) << 3);
    const uint kk = ((l & 1u) << 2) | (((l >> 3) & 1u) << 3) | ((q >> 1) << 4);
    const size_t blk0 = size_t(row_blk) * k_stride + size_t(k_blk) * 128u;
    if (rem == 0u) {
      const act4_t v = src[blk0 + tid];
      tile[mm][kk + 0u] = half(float(v.x));
      tile[mm][kk + 1u] = half(float(v.y));
      tile[mm][kk + 2u] = half(float(v.z));
      tile[mm][kk + 3u] = half(float(v.w));
    } else {
      if (mm >= rem) {
        const act4_t v0 = src[blk0 + tid];
        const uint dm = mm - rem;
        tile[dm][kk + 0u] = half(float(v0.x));
        tile[dm][kk + 1u] = half(float(v0.y));
        tile[dm][kk + 2u] = half(float(v0.z));
        tile[dm][kk + 3u] = half(float(v0.w));
      } else {
        const act4_t v1 = src[blk0 + k_stride + tid];
        const uint dm = 16u - rem + mm;
        tile[dm][kk + 0u] = half(float(v1.x));
        tile[dm][kk + 1u] = half(float(v1.y));
        tile[dm][kk + 2u] = half(float(v1.z));
        tile[dm][kk + 3u] = half(float(v1.w));
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint k_sub = tid >> 2;
  const uint m4_sub = tid & 3u;
  const uint k_out = k0 + k_sub;
  const uint m_out4 = (m0 >> 2) + m4_sub;
  if (k_out < a.C && m_out4 < (a.M_ane >> 2)) {
    dst[size_t(k_out) * (a.M_ane >> 2) + m_out4] = half4(
        tile[m4_sub * 4u + 0u][k_sub],
        tile[m4_sub * 4u + 1u][k_sub],
        tile[m4_sub * 4u + 2u][k_sub],
        tile[m4_sub * 4u + 3u][k_sub]);
  }
}

// Vectorized 32x32 half4 -> float4 transpose: planar FP16 [N, M_ane] IOSurface -> row-major FP32 [M, N].
// Grid: ((N + 31) / 32, (M_ane + 31) / 32, 1), TG: (8, 32, 1)
kernel void ane_unpack_planar_f16_to_f32(device const half4* src [[buffer(0)]],
                                         device float4* dst [[buffer(1)]],
                                         constant AnePackArgs& a [[buffer(2)]],
                                         uint2 tg [[threadgroup_position_in_grid]],
                                         uint2 lid [[thread_position_in_threadgroup]]) {
  threadgroup half tile[32][33];
  const uint n0 = tg.x * 32u, m0 = tg.y * 32u;
  const uint M4 = a.M_ane >> 2, C4 = a.C >> 2;
  const uint n_in = n0 + lid.y;
  const uint m_in4 = (m0 >> 2) + lid.x;
  if (n_in < a.C && m_in4 < M4) {
    const half4 v = src[size_t(n_in) * M4 + m_in4];
    tile[lid.y][lid.x * 4u + 0u] = v.x;
    tile[lid.y][lid.x * 4u + 1u] = v.y;
    tile[lid.y][lid.x * 4u + 2u] = v.z;
    tile[lid.y][lid.x * 4u + 3u] = v.w;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint m_out = m0 + lid.y;
  const uint n_out4 = (n0 >> 2) + lid.x;
  if (m_out < a.M_ane && n_out4 < C4) {
    dst[size_t(a.row0 + m_out) * C4 + n_out4] = float4(
        float(tile[lid.x * 4u + 0u][lid.y]),
        float(tile[lid.x * 4u + 1u][lid.y]),
        float(tile[lid.x * 4u + 2u][lid.y]),
        float(tile[lid.x * 4u + 3u][lid.y]));
  }
}

struct AneUpMixArgs {
  uint row0;   // M_gpu
  uint M_ane;  // rows offloaded to ANE (multiple of 16)
  uint H;      // 2048
  uint HC;     // 4
  uint flags;  // bit0: write x, bit1: write xf, bit2: write planar_dst
};

// Fused HC up epilogue for ANE output: reads sigmoid(mw) [HC*H, M_ane] planar FP16 + hn [M, HC*H] (BF16/FP32),
// computes x = mean_s(sig(mw_s) * hn_s), and writes any combination of x (FP32), xf (frag), and planar FP16 IOSurface
// (feeding mm.in / shared_ffn directly with ZERO separate pack dispatch!).
// Grid: (H / 32, M_ane / 16, 1), TG: (128, 1, 1)
kernel void ane_up_mix_planar_f16(device const half4* mw_sig [[buffer(0)]],
#if defined(HN_BF16) && HN_BF16 == 1
                                  device const bfloat4* hn [[buffer(1)]],
#else
                                  device const float4* hn [[buffer(1)]],
#endif
                                  device float4* x_out [[buffer(2)]],
                                  device act4_t* xf_out [[buffer(3)]],
                                  device half4* planar_out [[buffer(4)]],
                                  constant AneUpMixArgs& a [[buffer(5)]],
                                  uint2 tg [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]]) {
  threadgroup half t_mw[32][17];
  const uint c0 = tg.x * 32u, m0 = tg.y * 16u;
  if (c0 >= a.H || m0 >= a.M_ane) return;
  const uint M4 = a.M_ane >> 2;
  const uint H4 = a.H >> 2;
  const uint W4 = (a.H * a.HC) >> 2;
  const uint c_in = tid >> 2;     // 0..31
  const uint m_in4 = tid & 3u;    // 0..3
  const uint m_loc = tid >> 3;    // 0..15
  const uint c_vec = tid & 7u;    // 0..7
  const size_t hn_row_base = size_t(a.row0 + m0 + m_loc) * W4 + (c0 >> 2) + c_vec;

  float4 acc = float4(0.0f);
  for (uint s = 0; s < a.HC; s++) {
    const half4 v = mw_sig[size_t(s * a.H + c0 + c_in) * M4 + (m0 >> 2) + m_in4];
    t_mw[c_in][m_in4 * 4u + 0u] = v.x;
    t_mw[c_in][m_in4 * 4u + 1u] = v.y;
    t_mw[c_in][m_in4 * 4u + 2u] = v.z;
    t_mw[c_in][m_in4 * 4u + 3u] = v.w;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float4 h4 = float4(hn[hn_row_base + size_t(s) * H4]);
    const float4 m4 = float4(
        float(t_mw[c_vec * 4u + 0u][m_loc]),
        float(t_mw[c_vec * 4u + 1u][m_loc]),
        float(t_mw[c_vec * 4u + 2u][m_loc]),
        float(t_mw[c_vec * 4u + 3u][m_loc]));
    acc = fma(m4, h4, acc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  acc *= (1.0f / float(a.HC));

  if (a.flags & 1u) {
    x_out[size_t(a.row0 + m0 + m_loc) * H4 + (c0 >> 2) + c_vec] = acc;
  }
  if (a.flags & 4u) {
    t_mw[c_vec * 4u + 0u][m_loc] = half(acc.x);
    t_mw[c_vec * 4u + 1u][m_loc] = half(acc.y);
    t_mw[c_vec * 4u + 2u][m_loc] = half(acc.z);
    t_mw[c_vec * 4u + 3u][m_loc] = half(acc.w);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    planar_out[size_t(c0 + c_in) * M4 + (m0 >> 2) + m_in4] = half4(
        t_mw[c_in][m_in4 * 4u + 0u],
        t_mw[c_in][m_in4 * 4u + 1u],
        t_mw[c_in][m_in4 * 4u + 2u],
        t_mw[c_in][m_in4 * 4u + 3u]);
    if (a.flags & 2u) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (a.flags & 2u) {
    threadgroup act_t t_xf[16][33];
    t_xf[m_loc][c_vec * 4u + 0u] = act_t(acc.x);
    t_xf[m_loc][c_vec * 4u + 1u] = act_t(acc.y);
    t_xf[m_loc][c_vec * 4u + 2u] = act_t(acc.z);
    t_xf[m_loc][c_vec * 4u + 3u] = act_t(acc.w);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint row_blk = (a.row0 + m0) >> 4;
    const uint k_blk = c0 >> 5;
    const size_t blk4 = (size_t(row_blk) * (a.H >> 5) + k_blk) * 128u;
    const uint l = tid >> 2;
    const uint q = tid & 3u;
    const uint mm = ((l >> 1) & 3u) | (((l >> 4) & 1u) << 2) | ((q & 1u) << 3);
    const uint kk = ((l & 1u) << 2) | (((l >> 3) & 1u) << 3) | ((q >> 1) << 4);
    xf_out[blk4 + tid] = act4_t(t_xf[mm][kk + 0u], t_xf[mm][kk + 1u], t_xf[mm][kk + 2u], t_xf[mm][kk + 3u]);
  }
}
