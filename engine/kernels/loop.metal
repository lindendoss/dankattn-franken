// Open-Channel v4 Looped-Transformer Adapter kernels for Qwen4 (delta_rms_match, s_hat = rms_match).
// Implements workspace_entry (Pass 0 -> Pass 1) and cross-pass residual mixers (Pass 1)
// directly on DankAttn's FP32 [M, HC, H] hyper-connection residual stream with zero intermediate
// delta buffer traffic and 100% coalesced BF16 low-rank projections.
#include <metal_stdlib>
using namespace metal;

#include "common.metal"

struct LoopArgs {
  uint M;
  uint H;
  uint HC;
  uint R;
  uint K;
  float eps;
};

// Kernel 1: Entry norm + concat ([M, HC, H] prev + anchor -> [M, 2*HC*H] bfloat cat + [M, HC, 2] meta)
// Grid: (M, HC, 1), TG: (256, 1, 1)
kernel void loop_entry_norm(device const float* prev [[buffer(0)]],
                            device const float* anchor [[buffer(1)]],
                            device const float* norm_s_w [[buffer(2)]],
                            device const float* norm_a_w [[buffer(3)]],
                            device bfloat* cat [[buffer(4)]],
                            device float* meta [[buffer(5)]],
                            constant LoopArgs& a [[buffer(6)]],
                            uint2 g [[threadgroup_position_in_grid]],
                            ushort tid [[thread_index_in_threadgroup]],
                            ushort sg [[simdgroup_index_in_threadgroup]],
                            ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup float tmp[8];
  const uint row = g.x;
  const uint s = g.y;
  if (row >= a.M || s >= a.HC) return;
  const uint H = a.H;
  const uint W = H * a.HC;
  const size_t base = size_t(row) * W + size_t(s) * H;
  const size_t wbase = size_t(s) * H;

  float pv[16], av[16];
  float ss = 0.0f, sa = 0.0f;
  uint n_el = 0;
  for (uint d = tid; d < H; d += 256, n_el++) {
    const float p = prev[base + d];
    const float x = anchor[base + d];
    pv[n_el] = p;
    av[n_el] = x;
    ss = fma(p, p, ss);
    sa = fma(x, x, sa);
  }
  const float tot_s = tg_sum(ss, tmp, sg, lane, 8);
  const float tot_a = tg_sum(sa, tmp, sg, lane, 8);
  const float rms_s = sqrt(tot_s / float(H) + a.eps);
  const float rms_a = sqrt(tot_a / float(H) + a.eps);
  const float inv_s = 1.0f / rms_s;
  const float inv_a = 1.0f / rms_a;

  const size_t c_s_base = size_t(row) * (2u * W) + size_t(s) * H;
  const size_t c_a_base = c_s_base + W;
  float sns = 0.0f;
  uint k = 0;
  for (uint d = tid; d < H; d += 256, k++) {
    const float ns = (pv[k] * inv_s) * (1.0f + norm_s_w[wbase + d]);
    const float na = (av[k] * inv_a) * (1.0f + norm_a_w[wbase + d]);
    const bfloat ns_bf = bfloat(ns);
    const bfloat na_bf = bfloat(na);
    cat[c_s_base + d] = ns_bf;
    cat[c_a_base + d] = na_bf;
    // Match exact FP32 ns RMS (same as loop_ops.zig entryNormConcat)
    sns = fma(ns, ns, sns);
  }
  const float tot_ns = tg_sum(sns, tmp, sg, lane, 8);
  if (tid == 0) {
    const float s_scale = rms_a / sqrt(tot_ns / float(H) + a.eps);
    const size_t moff = (size_t(row) * a.HC + s) * 2u;
    meta[moff + 0] = rms_a;
    meta[moff + 1] = s_scale;
  }
}

// Kernel 2: Mixer norm ([M, HC, H] src -> [M, HC*H] bfloat cat)
// Grid: (M, HC, 1), TG: (256, 1, 1)
kernel void loop_mixer_norm(device const float* src [[buffer(0)]],
                            device const float* norm_w [[buffer(1)]],
                            device bfloat* cat [[buffer(2)]],
                            constant LoopArgs& a [[buffer(3)]],
                            uint2 g [[threadgroup_position_in_grid]],
                            ushort tid [[thread_index_in_threadgroup]],
                            ushort sg [[simdgroup_index_in_threadgroup]],
                            ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup float tmp[8];
  const uint row = g.x;
  const uint s = g.y;
  if (row >= a.M || s >= a.HC) return;
  const uint H = a.H;
  const uint W = H * a.HC;
  const size_t base = size_t(row) * W + size_t(s) * H;
  const size_t wbase = size_t(s) * H;

  float sv[16];
  float ss = 0.0f;
  uint n_el = 0;
  for (uint d = tid; d < H; d += 256, n_el++) {
    const float v = src[base + d];
    sv[n_el] = v;
    ss = fma(v, v, ss);
  }
  const float tot_s = tg_sum(ss, tmp, sg, lane, 8);
  const float inv_s = 1.0f / sqrt(tot_s / float(H) + a.eps);
  uint k = 0;
  for (uint d = tid; d < H; d += 256, k++) {
    cat[base + d] = bfloat((sv[k] * inv_s) * (1.0f + norm_w[wbase + d]));
  }
}

// Kernel 3a: Low-rank down projection for decode/verify (M <= 16): mid[M, R] = cat[M, K] @ a_t[R, K]^T
// a_t is pre-transposed [R, K] row-major BF16. K is divisible by 1024 (8192 or 16384).
// Grid: (R, M, 1), TG: (256, 1, 1)
kernel void loop_down_bf16(device const bfloat* cat [[buffer(0)]],
                           device const bfloat* a_t [[buffer(1)]],
                           device float* mid [[buffer(2)]],
                           constant LoopArgs& a [[buffer(3)]],
                           uint2 g [[threadgroup_position_in_grid]],
                           ushort tid [[thread_index_in_threadgroup]],
                           ushort sg [[simdgroup_index_in_threadgroup]],
                           ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup float tmp[8];
  const uint r = g.x;
  const uint row = g.y;
  if (r >= a.R || row >= a.M) return;
  const uint K4 = a.K >> 2;
  device const bfloat4* x4 = reinterpret_cast<device const bfloat4*>(cat + size_t(row) * a.K);
  device const bfloat4* w4 = reinterpret_cast<device const bfloat4*>(a_t + size_t(r) * a.K);
  float acc = 0.0f;
  for (uint k = tid; k < K4; k += 256) {
    const float4 xv = float4(x4[k]);
    const float4 wv = float4(w4[k]);
    acc = fma(xv.x, wv.x, acc);
    acc = fma(xv.y, wv.y, acc);
    acc = fma(xv.z, wv.z, acc);
    acc = fma(xv.w, wv.w, acc);
  }
  const float tot = tg_sum(acc, tmp, sg, lane, 8);
  if (tid == 0) mid[size_t(row) * a.R + r] = tot;
}

// Kernel 3b: Prefill tiled down projection (4 rows per TG to reuse a_t 4x)
// Grid: (R, (M + 3) / 4, 1), TG: (256, 1, 1)
kernel void loop_down_bf16_pf(device const bfloat* cat [[buffer(0)]],
                              device const bfloat* a_t [[buffer(1)]],
                              device float* mid [[buffer(2)]],
                              constant LoopArgs& a [[buffer(3)]],
                              uint2 g [[threadgroup_position_in_grid]],
                              ushort tid [[thread_index_in_threadgroup]],
                              ushort sg [[simdgroup_index_in_threadgroup]],
                              ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup float tmp[8];
  const uint r = g.x;
  const uint row0 = g.y * 4u;
  if (r >= a.R || row0 >= a.M) return;
  const uint nr = min(4u, a.M - row0);
  const uint K4 = a.K >> 2;
  device const bfloat4* w4 = reinterpret_cast<device const bfloat4*>(a_t + size_t(r) * a.K);
  device const bfloat4* x0 = reinterpret_cast<device const bfloat4*>(cat + size_t(row0) * a.K);
  device const bfloat4* x1 = (nr > 1) ? reinterpret_cast<device const bfloat4*>(cat + size_t(row0 + 1u) * a.K) : x0;
  device const bfloat4* x2 = (nr > 2) ? reinterpret_cast<device const bfloat4*>(cat + size_t(row0 + 2u) * a.K) : x0;
  device const bfloat4* x3 = (nr > 3) ? reinterpret_cast<device const bfloat4*>(cat + size_t(row0 + 3u) * a.K) : x0;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  for (uint k = tid; k < K4; k += 256) {
    const float4 wv = float4(w4[k]);
    { const float4 xv = float4(x0[k]); a0 += dot(xv, wv); }
    if (nr > 1) { const float4 xv = float4(x1[k]); a1 += dot(xv, wv); }
    if (nr > 2) { const float4 xv = float4(x2[k]); a2 += dot(xv, wv); }
    if (nr > 3) { const float4 xv = float4(x3[k]); a3 += dot(xv, wv); }
  }
  const float t0 = tg_sum(a0, tmp, sg, lane, 8);
  if (tid == 0) mid[size_t(row0) * a.R + r] = t0;
  if (nr > 1) {
    const float t1 = tg_sum(a1, tmp, sg, lane, 8);
    if (tid == 0) mid[size_t(row0 + 1u) * a.R + r] = t1;
  }
  if (nr > 2) {
    const float t2 = tg_sum(a2, tmp, sg, lane, 8);
    if (tid == 0) mid[size_t(row0 + 2u) * a.R + r] = t2;
  }
  if (nr > 3) {
    const float t3 = tg_sum(a3, tmp, sg, lane, 8);
    if (tid == 0) mid[size_t(row0 + 3u) * a.R + r] = t3;
  }
}

// Kernel 4: Fused Entry Up-Projection + v4 delta_rms_match + gs/gm gating -> h[M, HC, H]
// b_hc is [HC, R, H] row-major BF16.
// Grid: (M, HC, 1), TG: (256, 1, 1)
kernel void loop_entry_up_mix(device const float* mid [[buffer(0)]],
                              device const bfloat* b_hc [[buffer(1)]],
                              device const float* anchor [[buffer(2)]],
                              device const bfloat* cat [[buffer(3)]],
                              device const float* meta [[buffer(4)]],
                              device const float* gs_tanh [[buffer(5)]],
                              device const float* gm_tanh [[buffer(6)]],
                              device float* h [[buffer(7)]],
                              constant LoopArgs& a [[buffer(8)]],
                              uint2 g [[threadgroup_position_in_grid]],
                              ushort tid [[thread_index_in_threadgroup]],
                              ushort sg [[simdgroup_index_in_threadgroup]],
                              ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup float tg_mid[256];
  threadgroup float tmp[8];
  const uint row = g.x;
  const uint s = g.y;
  if (row >= a.M || s >= a.HC) return;
  const uint H = a.H;
  const uint R = a.R;
  const uint W = H * a.HC;

  if (tid < R) tg_mid[tid] = mid[size_t(row) * R + tid];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float acc[16];
  uint n_el = 0;
  for (uint d = tid; d < H; d += 256, n_el++) acc[n_el] = 0.0f;

  device const bfloat* b_s = b_hc + size_t(s) * R * H;
  for (uint ri = 0; ri < R; ri++) {
    const float mv = tg_mid[ri];
    device const bfloat* brow = b_s + size_t(ri) * H;
    uint k = 0;
    for (uint d = tid; d < H; d += 256, k++) {
      acc[k] = fma(mv, float(brow[d]), acc[k]);
    }
  }

  float sum_acc = 0.0f;
  for (uint k = 0; k < n_el; k++) sum_acc = fma(acc[k], acc[k], sum_acc);
  const float tot_acc = tg_sum(sum_acc, tmp, sg, lane, 8);

  const size_t moff = (size_t(row) * a.HC + s) * 2u;
  const float rms_a = meta[moff + 0];
  const float s_scale = meta[moff + 1];
  const float d_scale = (tot_acc > 0.0f) ? (rms_a / sqrt(tot_acc / float(H) + a.eps)) : 0.0f;

  const size_t base = size_t(row) * W + size_t(s) * H;
  const size_t c_s_base = size_t(row) * (2u * W) + size_t(s) * H;
  const size_t wbase = size_t(s) * H;
  uint k = 0;
  for (uint d = tid; d < H; d += 256, k++) {
    const float anc = anchor[base + d];
    const float ns = float(cat[c_s_base + d]);
    const float s_hat = ns * s_scale;
    const float mixed = anc + gs_tanh[wbase + d] * (s_hat - anc);
    h[base + d] = mixed + gm_tanh[wbase + d] * (acc[k] * d_scale);
  }
}

// Kernel 5: Fused Cross-Pass Mixer Up-Projection + v4 delta_rms_match + residual gating -> h[M, HC, H] in-place
// b_hc is [HC, R, H] row-major BF16.
// Grid: (M, HC, 1), TG: (256, 1, 1)
kernel void loop_cross_up_mix(device const float* mid [[buffer(0)]],
                              device const bfloat* b_hc [[buffer(1)]],
                              device float* h [[buffer(2)]],
                              device const float* opdk_tanh [[buffer(3)]],
                              device const float* gamma_tanh [[buffer(4)]],
                              constant LoopArgs& a [[buffer(5)]],
                              uint2 g [[threadgroup_position_in_grid]],
                              ushort tid [[thread_index_in_threadgroup]],
                              ushort sg [[simdgroup_index_in_threadgroup]],
                              ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup float tg_mid[256];
  threadgroup float tmp[8];
  const uint row = g.x;
  const uint s = g.y;
  if (row >= a.M || s >= a.HC) return;
  const uint H = a.H;
  const uint R = a.R;
  const uint W = H * a.HC;

  if (tid < R) tg_mid[tid] = mid[size_t(row) * R + tid];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const size_t base = size_t(row) * W + size_t(s) * H;
  float cur[16], acc[16];
  float sum_x = 0.0f;
  uint n_el = 0;
  for (uint d = tid; d < H; d += 256, n_el++) {
    const float x = h[base + d];
    cur[n_el] = x;
    acc[n_el] = 0.0f;
    sum_x = fma(x, x, sum_x);
  }

  device const bfloat* b_s = b_hc + size_t(s) * R * H;
  for (uint ri = 0; ri < R; ri++) {
    const float mv = tg_mid[ri];
    device const bfloat* brow = b_s + size_t(ri) * H;
    uint k = 0;
    for (uint d = tid; d < H; d += 256, k++) {
      acc[k] = fma(mv, float(brow[d]), acc[k]);
    }
  }

  float sum_acc = 0.0f;
  for (uint k = 0; k < n_el; k++) sum_acc = fma(acc[k], acc[k], sum_acc);
  const float tot_x = tg_sum(sum_x, tmp, sg, lane, 8);
  const float tot_acc = tg_sum(sum_acc, tmp, sg, lane, 8);

  const float rms_x = sqrt(tot_x / float(H) + a.eps);
  const float d_scale = (tot_acc > 0.0f) ? (rms_x / sqrt(tot_acc / float(H) + a.eps)) : 0.0f;

  const size_t wbase = size_t(s) * H;
  uint k = 0;
  for (uint d = tid; d < H; d += 256, k++) {
    h[base + d] = opdk_tanh[wbase + d] * cur[k] + gamma_tanh[wbase + d] * (acc[k] * d_scale);
  }
}
