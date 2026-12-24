// Cleanroom Apple Neural Engine (h17g) Multi-Bank Parallel Prefill Offload Engine for DankAttn.
// Runs calibrated slices of mm.in (Bank 0), mm.out (Bank 1), and 100% of mm.moe.sdown (Bank 2, overlapped
// completely behind Routed MoE mm.moe.gu + mm.moe.dn!) on M5 Pro's 16-core h17g ANE via zero-copy
// IOSurface <-> MTLBuffer sharing and single-CB MTL3 encodeSignalEvent/encodeWaitForEvent (100% hardware overlap!).
#pragma once
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>
#import <objc/message.h>
#import <objc/runtime.h>
#include <dlfcn.h>
#include <dispatch/dispatch.h>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#include "pack.h"

namespace dankattn {

struct AneOffload {
  static constexpr uint32_t MAX_TILES = 4;  // up to 4 tiles per job (e.g. 4 x 1024 = 4096 rows for mm.moe.sdown)
  enum BankId : uint32_t { BANK_IN = 0, BANK_OUT = 1, BANK_SDOWN = 2, BANK_UP = 3, NUM_BANKS = 4 };

  struct LayerProg {
    uint32_t K = 0, N = 0, tile_M = 0;
    id mdl = nil;
    NSString* local_path = nil;
    id req[MAX_TILES] = {};
    bool ready = false;
  };

  struct Bank {
    bool active = false;
    uint32_t tile_M = 1024;
    uint32_t max_tiles = 1;
    uint32_t min_M = 1536;
    uint32_t max_K = 0, max_N = 0;
    IOSurfaceRef in_surf[MAX_TILES] = {};
    IOSurfaceRef out_surf[MAX_TILES] = {};
    id<MTLBuffer> in_buf[MAX_TILES] = {};
    id<MTLBuffer> out_buf[MAX_TILES] = {};
    std::vector<LayerProg> progs;
  };

  struct Job {
    uint32_t bank_id = 0;
    uint32_t layer_idx = 0;
    uint32_t n_tiles = 1;
    uint64_t wait_val = 0;
    uint64_t done_val = 0;
  };

  bool enabled = false;
  uint32_t min_M = 1536;
  Bank banks[NUM_BANKS];

  id<MTLSharedEvent> req_ev = nil;
  id<MTLSharedEvent> done_ev = nil;
  uint64_t seq = 0;

  std::thread worker;
  std::mutex mu;
  std::condition_variable cv;
  std::deque<Job> queue;
  bool stop_flag = false;

  std::atomic<uint64_t> eval_count[NUM_BANKS] = {};
  std::atomic<uint64_t> eval_us_total[NUM_BANKS] = {};

  static bool ane_cache_enabled() {
    static const bool on = !(getenv("DANKATTN_ANE_CACHE") && atoi(getenv("DANKATTN_ANE_CACHE")) == 0);
    return on;
  }

  static bool compile_and_load_cached(id mdl, NSData* mil_data, NSData* blob, NSString* __strong& lp_out, bool log_err) {
    NSString* lp = ((id(*)(id, SEL))objc_msgSend)(mdl, sel_registerName("localModelPath"));
    NSFileManager* fm = [NSFileManager defaultManager];
    NSError* err = nil;
    if (ane_cache_enabled() && lp && [fm fileExistsAtPath:[lp stringByAppendingPathComponent:@"model.mil"]]) {
      if (((BOOL(*)(id, SEL, unsigned int, id, NSError**))objc_msgSend)(
              mdl, sel_registerName("loadWithQoS:options:error:"), 0x15, @{}, &err)) {
        lp_out = lp;
        return true;
      }
      err = nil;
    }
    NSString* wdir = [lp stringByAppendingPathComponent:@"weights"];
    [fm createDirectoryAtPath:wdir withIntermediateDirectories:YES attributes:nil error:nil];
    [mil_data writeToFile:[lp stringByAppendingPathComponent:@"model.mil"] atomically:YES];
    [blob writeToFile:[wdir stringByAppendingPathComponent:@"w.bin"] atomically:YES];
    if (!((BOOL(*)(id, SEL, unsigned int, id, NSError**))objc_msgSend)(
            mdl, sel_registerName("compileWithQoS:options:error:"), 0x15, @{}, &err)) {
      if (log_err) fprintf(stderr, "ane compile failed: %s\n", err ? err.localizedDescription.UTF8String : "nil");
      [fm removeItemAtPath:lp error:nil];
      return false;
    }
    err = nil;
    if (!((BOOL(*)(id, SEL, unsigned int, id, NSError**))objc_msgSend)(
            mdl, sel_registerName("loadWithQoS:options:error:"), 0x15, @{}, &err)) {
      if (log_err) fprintf(stderr, "ane load failed: %s\n", err ? err.localizedDescription.UTF8String : "nil");
      [fm removeItemAtPath:lp error:nil];
      return false;
    }
    lp_out = lp;
    return true;
  }

  static IOSurfaceRef make_surface(size_t nbytes) {
    NSDictionary* props = @{
      (id)kIOSurfaceWidth : @(nbytes),
      (id)kIOSurfaceHeight : @(1),
      (id)kIOSurfaceBytesPerElement : @(1),
      (id)kIOSurfaceBytesPerRow : @(nbytes),
      (id)kIOSurfaceAllocSize : @(nbytes),
      (id)kIOSurfacePixelFormat : @(0),
    };
    return IOSurfaceCreate((__bridge CFDictionaryRef)props);
  }

  static NSData* make_milblob_v2(const __fp16* data, size_t n_elems) {
    const uint64_t payload_bytes = n_elems * 2;
    NSMutableData* out = [NSMutableData dataWithLength:128 + payload_bytes];
    uint8_t* p = (uint8_t*)out.mutableBytes;
    uint32_t count = 1, ver = 2;
    memcpy(p + 0, &count, 4);
    memcpy(p + 4, &ver, 4);
    uint32_t sentinel = 0xDEADBEEFu, dtype_fp16 = 1;
    uint64_t sz = payload_bytes, off = 128;
    memcpy(p + 64, &sentinel, 4);
    memcpy(p + 68, &dtype_fp16, 4);
    memcpy(p + 72, &sz, 8);
    memcpy(p + 80, &off, 8);
    memcpy(p + 128, data, payload_bytes);
    return out;
  }

  static inline uint32_t rk(uint32_t l, uint32_t i) {
    return 4u * (l & 1u) + 8u * ((l >> 3) & 1u) + (i & 3u) + 16u * (i >> 4);
  }
  static inline uint32_t rn(uint32_t l, uint32_t i) {
    return ((l >> 1) & 3u) + 4u * (l >> 4) + 8u * ((i >> 2) & 3u);
  }

  static bool dequant_lin_fp16(const Lin& w, std::vector<__fp16>& out) {
    if (w.experts != 1 || w.N % 32 || w.K % 32) return false;
    if (w.bits != 8 && w.bits != 4 && w.bits != 16) return false;
    out.resize(size_t(w.N) * w.K);
    const uint32_t NF = w.N / 32, KS = w.K / 32;
    if (w.bits == 16) {
      const __fp16* src = (const __fp16*)((const uint8_t*)w.w.contents + w.woff);
      for (uint32_t f = 0; f < NF; f++)
        for (uint32_t ks = 0; ks < KS; ks++)
          for (uint32_t l = 0; l < 32; l++)
            for (uint32_t i = 0; i < 32; i++) {
              const uint32_t n = f * 32 + rn(l, i), k = ks * 32 + rk(l, i);
              out[size_t(n) * w.K + k] = src[(size_t(f) * KS + ks) * 1024 + l * 32 + i];
            }
      return true;
    }
    const uint32_t G = w.K / w.gs, ks_per_g = w.gs / 32;
    const __fp16* src_s = (const __fp16*)((const uint8_t*)w.s.contents + w.soff);
    if (w.bits == 8) {
      const int8_t* src8 = (const int8_t*)((const uint8_t*)w.w.contents + w.woff);
      for (uint32_t f = 0; f < NF; f++)
        for (uint32_t ks = 0; ks < KS; ks++) {
          const uint32_t g = ks / ks_per_g;
          for (uint32_t l = 0; l < 32; l++)
            for (uint32_t i = 0; i < 32; i++) {
              const uint32_t c = rn(l, i);
              const uint32_t n = f * 32 + c, k = ks * 32 + rk(l, i);
              const float v = float(src8[(size_t(f) * KS + ks) * 1024 + l * 32 + i]) * float(src_s[(size_t(f) * G + g) * 32 + c]);
              out[size_t(n) * w.K + k] = __fp16(v);
            }
        }
      return true;
    }
    const uint8_t* src4 = (const uint8_t*)w.w.contents + w.woff;
    for (uint32_t f = 0; f < NF; f++)
      for (uint32_t ks = 0; ks < KS; ks++) {
        const uint32_t g = ks / ks_per_g;
        for (uint32_t l = 0; l < 32; l++) {
          const uint8_t* lp = src4 + ((size_t(f) * KS + ks) * 32 + l) * 16;
          for (uint32_t i = 0; i < 32; i++) {
            const uint8_t b = lp[i >> 1];
            const int q = int((i & 1) ? ((b >> 4) & 15) : (b & 15)) - 8;
            const uint32_t c = rn(l, i);
            const uint32_t n = f * 32 + c, k = ks * 32 + rk(l, i);
            out[size_t(n) * w.K + k] = __fp16(float(q) * float(src_s[(size_t(f) * G + g) * 32 + c]));
          }
        }
      }
    return true;
  }

  static std::string mil_conv1x1(uint32_t M, uint32_t K, uint32_t N) {
    char buf[1400];
    snprintf(buf, sizeof buf,
             "program(1.3)\n"
             "[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3510.2.1\"}, "
             "{\"coremlc-version\", \"3505.4.1\"}, {\"coremltools-component-milinternal\", \"\"}, "
             "{\"coremltools-version\", \"9.0\"}})]\n{\n"
             "    func main<ios18>(tensor<fp16, [1, %u, 1, %u]> x) {\n"
             "        string pt = const()[name = string(\"pt\"), val = string(\"valid\")];\n"
             "        tensor<int32, [2]> st = const()[name = string(\"st\"), val = tensor<int32, [2]>([1, 1])];\n"
             "        tensor<int32, [4]> pd = const()[name = string(\"pd\"), val = tensor<int32, [4]>([0, 0, 0, 0])];\n"
             "        tensor<int32, [2]> dl = const()[name = string(\"dl\"), val = tensor<int32, [2]>([1, 1])];\n"
             "        int32 gr = const()[name = string(\"gr\"), val = int32(1)];\n"
             "        tensor<fp16, [%u, %u, 1, 1]> W = const()[name = string(\"W\"), val = tensor<fp16, [%u, %u, 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/w.bin\"), offset = uint64(64)))];\n"
             "        tensor<fp16, [1, %u, 1, %u]> y = conv(dilations = dl, groups = gr, pad = pd, pad_type = pt, strides = st, weight = W, x = x)[name = string(\"c0\")];\n"
             "    } -> (y);\n}\n",
             K, M, N, K, N, K, N, M);
    return buf;
  }

  bool init_bank(id<MTLDevice> dev, BankId bid, const std::vector<const Lin*>& weights,
                 const std::vector<uint32_t>& layer_tile_M, uint32_t req_max_tiles, uint32_t req_min_M,
                 Class cDesc, Class cMdl, Class cReq, Class cSurf) {
    if (weights.empty() || layer_tile_M.size() != weights.size()) return false;
    Bank& bk = banks[bid];
    uint32_t max_tm = 64u;
    for (uint32_t tm : layer_tile_M) max_tm = std::max(max_tm, (tm / 32u) * 32u);
    bk.tile_M = max_tm;
    bk.max_tiles = std::min(MAX_TILES, std::max(1u, req_max_tiles));
    bk.min_M = req_min_M;
    bk.max_K = bk.max_N = 0;
    for (const Lin* w : weights) {
      if (!w) continue;
      bk.max_K = std::max(bk.max_K, w->K);
      bk.max_N = std::max(bk.max_N, w->N);
    }
    if (!bk.max_K || !bk.max_N) return false;
    for (uint32_t t = 0; t < bk.max_tiles; t++) {
      bk.in_surf[t] = make_surface(size_t(bk.max_K) * max_tm * 2u);
      bk.out_surf[t] = make_surface(size_t(bk.max_N) * max_tm * 2u);
      bk.in_buf[t] = ((id<MTLBuffer>(*)(id, SEL, IOSurfaceRef))objc_msgSend)(
          dev, sel_registerName("newBufferWithIOSurface:"), bk.in_surf[t]);
      bk.out_buf[t] = ((id<MTLBuffer>(*)(id, SEL, IOSurfaceRef))objc_msgSend)(
          dev, sel_registerName("newBufferWithIOSurface:"), bk.out_surf[t]);
      if (!bk.in_buf[t] || !bk.out_buf[t]) return false;
    }
    const uint32_t nl = uint32_t(weights.size());
    bk.progs.resize(nl);
    std::atomic<uint32_t> ok_cnt{0};
    std::atomic<uint32_t>* ok_ptr = &ok_cnt;
    LayerProg* progs_ptr = bk.progs.data();
    const Lin* const* w_ptr = weights.data();
    const uint32_t* tm_ptr = layer_tile_M.data();
    IOSurfaceRef* in_sp = bk.in_surf;
    IOSurfaceRef* out_sp = bk.out_surf;
    const uint32_t mt = bk.max_tiles;
    dispatch_apply(nl, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t li) {
      @autoreleasepool {
        const Lin* w = w_ptr[li];
        const uint32_t tm = std::max(64u, (tm_ptr[li] / 32u) * 32u);
        if (!w) return;
        std::vector<__fp16> fp16_w;
        if (!dequant_lin_fp16(*w, fp16_w)) return;
        NSData* blob = make_milblob_v2(fp16_w.data(), fp16_w.size());
        std::string mil_str = mil_conv1x1(tm, w->K, w->N);
        NSData* mil_data = [NSData dataWithBytes:mil_str.data() length:mil_str.size()];
        NSDictionary* wdict = @{@"@model_path/weights/w.bin" : @{@"offset" : @(0), @"data" : blob}};
        id desc = ((id(*)(id, SEL, id, id, id))objc_msgSend)(
            cDesc, sel_registerName("modelWithMILText:weights:optionsPlist:"), mil_data, wdict, nil);
        if (!desc) return;
        id mdl = ((id(*)(id, SEL, id))objc_msgSend)(cMdl, sel_registerName("inMemoryModelWithDescriptor:"), desc);
        if (!mdl) return;
        NSString* lp = nil;
        if (!compile_and_load_cached(mdl, mil_data, blob, lp, li == 0)) return;
        LayerProg& lp_out = progs_ptr[li];
        lp_out.K = w->K;
        lp_out.N = w->N;
        lp_out.tile_M = tm;
        lp_out.mdl = mdl;
        lp_out.local_path = lp;
        for (uint32_t t = 0; t < mt; t++) {
          id oi = ((id(*)(id, SEL, IOSurfaceRef))objc_msgSend)(cSurf, sel_registerName("objectWithIOSurface:"), in_sp[t]);
          id oo = ((id(*)(id, SEL, IOSurfaceRef))objc_msgSend)(cSurf, sel_registerName("objectWithIOSurface:"), out_sp[t]);
          lp_out.req[t] = ((id(*)(id, SEL, id, id, id, id, id, id, id))objc_msgSend)(
              cReq,
              sel_registerName("requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:"),
              @[oi], @[@(0)], @[oo], @[@(0)], nil, nil, @(0));
        }
        lp_out.ready = true;
        ok_ptr->fetch_add(1, std::memory_order_relaxed);
      }
    });
    bk.active = (ok_cnt.load() > 0);
    return bk.active;
  }

  static NSData* make_milblob_v2_multi(const std::vector<std::pair<const __fp16*, size_t>>& parts,
                                       std::vector<uint64_t>& out_offsets) {
    out_offsets.clear();
    uint64_t cur = 64;
    for (const auto& [ptr, n] : parts) {
      out_offsets.push_back(cur);
      cur += 64 + uint64_t(n) * 2u;
    }
    NSMutableData* out = [NSMutableData dataWithLength:size_t(cur)];
    uint8_t* p = (uint8_t*)out.mutableBytes;
    uint32_t count = uint32_t(parts.size()), ver = 2;
    memcpy(p + 0, &count, 4);
    memcpy(p + 4, &ver, 4);
    for (size_t i = 0; i < parts.size(); i++) {
      const uint64_t mo = out_offsets[i];
      const uint64_t sz = uint64_t(parts[i].second) * 2u;
      const uint64_t doff = mo + 64;
      uint32_t sentinel = 0xDEADBEEFu, dtype_fp16 = 1;
      memcpy(p + mo + 0, &sentinel, 4);
      memcpy(p + mo + 4, &dtype_fp16, 4);
      memcpy(p + mo + 8, &sz, 8);
      memcpy(p + mo + 16, &doff, 8);
      memcpy(p + doff, parts[i].first, size_t(sz));
    }
    return out;
  }

  static std::string mil_shared_swiglu(uint32_t M, uint32_t H, uint32_t I,
                                       uint64_t off_g, uint64_t off_u, uint64_t off_d) {
    char buf[4096];
    snprintf(buf, sizeof buf,
             "program(1.3)\n"
             "[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3510.2.1\"}, "
             "{\"coremlc-version\", \"3505.4.1\"}, {\"coremltools-component-milinternal\", \"\"}, "
             "{\"coremltools-version\", \"9.0\"}})]\n{\n"
             "    func main<ios18>(tensor<fp16, [1, %u, 1, %u]> x) {\n"
             "        string pt = const()[name = string(\"pt\"), val = string(\"valid\")];\n"
             "        tensor<int32, [2]> st = const()[name = string(\"st\"), val = tensor<int32, [2]>([1, 1])];\n"
             "        tensor<int32, [4]> pd = const()[name = string(\"pd\"), val = tensor<int32, [4]>([0, 0, 0, 0])];\n"
             "        tensor<int32, [2]> dl = const()[name = string(\"dl\"), val = tensor<int32, [2]>([1, 1])];\n"
             "        int32 gr = const()[name = string(\"gr\"), val = int32(1)];\n"
             "        tensor<fp16, [%u, %u, 1, 1]> Wg = const()[name = string(\"Wg\"), val = tensor<fp16, [%u, %u, 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/w.bin\"), offset = uint64(%llu)))];\n"
             "        tensor<fp16, [%u, %u, 1, 1]> Wu = const()[name = string(\"Wu\"), val = tensor<fp16, [%u, %u, 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/w.bin\"), offset = uint64(%llu)))];\n"
             "        tensor<fp16, [%u, %u, 1, 1]> Wd = const()[name = string(\"Wd\"), val = tensor<fp16, [%u, %u, 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/w.bin\"), offset = uint64(%llu)))];\n"
             "        tensor<fp16, [1, %u, 1, %u]> g = conv(dilations = dl, groups = gr, pad = pd, pad_type = pt, strides = st, weight = Wg, x = x)[name = string(\"cg\")];\n"
             "        tensor<fp16, [1, %u, 1, %u]> u = conv(dilations = dl, groups = gr, pad = pd, pad_type = pt, strides = st, weight = Wu, x = x)[name = string(\"cu\")];\n"
             "        tensor<fp16, [1, %u, 1, %u]> sg = sigmoid(x = g)[name = string(\"sg\")];\n"
             "        tensor<fp16, [1, %u, 1, %u]> sl = mul(x = g, y = sg)[name = string(\"sl\")];\n"
             "        tensor<fp16, [1, %u, 1, %u]> ac = mul(x = sl, y = u)[name = string(\"ac\")];\n"
             "        tensor<fp16, [1, %u, 1, %u]> y = conv(dilations = dl, groups = gr, pad = pd, pad_type = pt, strides = st, weight = Wd, x = ac)[name = string(\"cd\")];\n"
             "    } -> (y);\n}\n",
             H, M,
             I, H, I, H, (unsigned long long)off_g,
             I, H, I, H, (unsigned long long)off_u,
             H, I, H, I, (unsigned long long)off_d,
             I, M, I, M, I, M, I, M, I, M, H, M);
    return buf;
  }

  bool shared_full = false;  // true when BANK_SDOWN runs full Shared Expert SwiGLU (gate+up+silu+down)

  bool init_shared_bank(id<MTLDevice> dev, const std::vector<const Lin*>& w_moein,
                        const std::vector<const Lin*>& w_sdown, uint32_t E, uint32_t I,
                        uint32_t tile_M, uint32_t req_max_tiles,
                        Class cDesc, Class cMdl, Class cReq, Class cSurf) {
    if (w_moein.empty() || w_moein.size() != w_sdown.size()) return false;
    Bank& bk = banks[BANK_SDOWN];
    const uint32_t tm = std::max(64u, (tile_M / 32u) * 32u);
    bk.tile_M = tm;
    bk.max_tiles = std::min(MAX_TILES, std::max(1u, req_max_tiles));
    bk.min_M = tm;
    bk.max_K = w_moein[0]->K;
    bk.max_N = w_sdown[0]->N;
    for (uint32_t t = 0; t < bk.max_tiles; t++) {
      bk.in_surf[t] = make_surface(size_t(bk.max_K) * tm * 2u);
      bk.out_surf[t] = make_surface(size_t(bk.max_N) * tm * 2u);
      bk.in_buf[t] = ((id<MTLBuffer>(*)(id, SEL, IOSurfaceRef))objc_msgSend)(
          dev, sel_registerName("newBufferWithIOSurface:"), bk.in_surf[t]);
      bk.out_buf[t] = ((id<MTLBuffer>(*)(id, SEL, IOSurfaceRef))objc_msgSend)(
          dev, sel_registerName("newBufferWithIOSurface:"), bk.out_surf[t]);
      if (!bk.in_buf[t] || !bk.out_buf[t]) return false;
    }
    const uint32_t nl = uint32_t(w_moein.size());
    bk.progs.resize(nl);
    std::atomic<uint32_t> ok_cnt{0};
    std::atomic<uint32_t>* ok_ptr = &ok_cnt;
    LayerProg* progs_ptr = bk.progs.data();
    const Lin* const* mi_ptr = w_moein.data();
    const Lin* const* sd_ptr = w_sdown.data();
    IOSurfaceRef* in_sp = bk.in_surf;
    IOSurfaceRef* out_sp = bk.out_surf;
    const uint32_t mt = bk.max_tiles;
    dispatch_apply(nl, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t li) {
      @autoreleasepool {
        const Lin* wmi = mi_ptr[li];
        const Lin* wsd = sd_ptr[li];
        if (!wmi || !wsd || wmi->N < E + 2u * I || wsd->K != I || wsd->N != wmi->K) {
          if (li == 0) fprintf(stderr, "ane shared_bank[0] shape mismatch: wmi(%u,%u) wsd(%u,%u) E=%u I=%u\n",
                               wmi ? wmi->N : 0, wmi ? wmi->K : 0, wsd ? wsd->N : 0, wsd ? wsd->K : 0, E, I);
          return;
        }
        std::vector<__fp16> fp_mi, fp_sd;
        if (!dequant_lin_fp16(*wmi, fp_mi) || !dequant_lin_fp16(*wsd, fp_sd)) {
          if (li == 0) fprintf(stderr, "ane shared_bank[0] dequant failed\n");
          return;
        }
        const uint32_t H = wmi->K;
        std::vector<uint64_t> offs;
        NSData* blob = make_milblob_v2_multi({
          {fp_mi.data() + size_t(E) * H, size_t(I) * H},
          {fp_mi.data() + size_t(E + I) * H, size_t(I) * H},
          {fp_sd.data(), fp_sd.size()},
        }, offs);
        std::string mil_str = mil_shared_swiglu(tm, H, I, offs[0], offs[1], offs[2]);
        NSData* mil_data = [NSData dataWithBytes:mil_str.data() length:mil_str.size()];
        NSDictionary* wdict = @{@"@model_path/weights/w.bin" : @{@"offset" : @(0), @"data" : blob}};
        id desc = ((id(*)(id, SEL, id, id, id))objc_msgSend)(
            cDesc, sel_registerName("modelWithMILText:weights:optionsPlist:"), mil_data, wdict, nil);
        if (!desc) return;
        id mdl = ((id(*)(id, SEL, id))objc_msgSend)(cMdl, sel_registerName("inMemoryModelWithDescriptor:"), desc);
        if (!mdl) return;
        NSString* lp = nil;
        if (!compile_and_load_cached(mdl, mil_data, blob, lp, li == 0)) return;
        LayerProg& lp_out = progs_ptr[li];
        lp_out.K = H;
        lp_out.N = H;
        lp_out.tile_M = tm;
        lp_out.mdl = mdl;
        lp_out.local_path = lp;
        for (uint32_t t = 0; t < mt; t++) {
          id oi = ((id(*)(id, SEL, IOSurfaceRef))objc_msgSend)(cSurf, sel_registerName("objectWithIOSurface:"), in_sp[t]);
          id oo = ((id(*)(id, SEL, IOSurfaceRef))objc_msgSend)(cSurf, sel_registerName("objectWithIOSurface:"), out_sp[t]);
          lp_out.req[t] = ((id(*)(id, SEL, id, id, id, id, id, id, id))objc_msgSend)(
              cReq,
              sel_registerName("requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:"),
              @[oi], @[@(0)], @[oo], @[@(0)], nil, nil, @(0));
        }
        lp_out.ready = true;
        ok_ptr->fetch_add(1, std::memory_order_relaxed);
      }
    });
    bk.active = (ok_cnt.load() > 0);
    shared_full = bk.active;
    return bk.active;
  }

  static std::string mil_conv1x1_sig(uint32_t M, uint32_t K, uint32_t N) {
    char buf[1600];
    snprintf(buf, sizeof buf,
             "program(1.3)\n"
             "[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3510.2.1\"}, "
             "{\"coremlc-version\", \"3505.4.1\"}, {\"coremltools-component-milinternal\", \"\"}, "
             "{\"coremltools-version\", \"9.0\"}})]\n{\n"
             "    func main<ios18>(tensor<fp16, [1, %u, 1, %u]> x) {\n"
             "        string pt = const()[name = string(\"pt\"), val = string(\"valid\")];\n"
             "        tensor<int32, [2]> st = const()[name = string(\"st\"), val = tensor<int32, [2]>([1, 1])];\n"
             "        tensor<int32, [4]> pd = const()[name = string(\"pd\"), val = tensor<int32, [4]>([0, 0, 0, 0])];\n"
             "        tensor<int32, [2]> dl = const()[name = string(\"dl\"), val = tensor<int32, [2]>([1, 1])];\n"
             "        int32 gr = const()[name = string(\"gr\"), val = int32(1)];\n"
             "        tensor<fp16, [%u, %u, 1, 1]> W = const()[name = string(\"W\"), val = tensor<fp16, [%u, %u, 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/w.bin\"), offset = uint64(64)))];\n"
             "        tensor<fp16, [1, %u, 1, %u]> y = conv(dilations = dl, groups = gr, pad = pd, pad_type = pt, strides = st, weight = W, x = x)[name = string(\"c0\")];\n"
             "        tensor<fp16, [1, %u, 1, %u]> ys = sigmoid(x = y)[name = string(\"s0\")];\n"
             "    } -> (ys);\n}\n",
             K, M, N, K, N, K, N, M, N, M);
    return buf;
  }

  // De-interleaves HC up weight from [H/8, HC=4, 8] (mm2 epi=2 layout) -> [HC=4, H] (matching hn layout) + fuses sigmoid!
  bool init_up_bank(id<MTLDevice> dev, const std::vector<const Lin*>& weights, uint32_t tile_M,
                    uint32_t H, uint32_t HC, Class cDesc, Class cMdl, Class cReq, Class cSurf) {
    if (weights.empty() || HC != 4u) return false;
    Bank& bk = banks[BANK_UP];
    const uint32_t tm = std::max(64u, (tile_M / 32u) * 32u);
    bk.tile_M = tm;
    bk.max_tiles = 1u;
    bk.min_M = tm + 1024u;
    bk.max_K = weights[0]->K;
    bk.max_N = weights[0]->N;
    bk.in_surf[0] = make_surface(size_t(bk.max_K) * tm * 2u);
    bk.out_surf[0] = make_surface(size_t(bk.max_N) * tm * 2u);
    bk.in_buf[0] = ((id<MTLBuffer>(*)(id, SEL, IOSurfaceRef))objc_msgSend)(
        dev, sel_registerName("newBufferWithIOSurface:"), bk.in_surf[0]);
    bk.out_buf[0] = ((id<MTLBuffer>(*)(id, SEL, IOSurfaceRef))objc_msgSend)(
        dev, sel_registerName("newBufferWithIOSurface:"), bk.out_surf[0]);
    if (!bk.in_buf[0] || !bk.out_buf[0]) return false;
    const uint32_t nl = uint32_t(weights.size());
    bk.progs.resize(nl);
    std::atomic<uint32_t> ok_cnt{0};
    std::atomic<uint32_t>* ok_ptr = &ok_cnt;
    LayerProg* progs_ptr = bk.progs.data();
    const Lin* const* w_ptr = weights.data();
    IOSurfaceRef in_s = bk.in_surf[0], out_s = bk.out_surf[0];
    dispatch_apply(nl, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t li) {
      @autoreleasepool {
        const Lin* w = w_ptr[li];
        if (!w || w->N != H * HC) return;
        std::vector<__fp16> raw_w;
        if (!dequant_lin_fp16(*w, raw_w)) return;
        // Reorder rows: raw col = nf*32 + s*8 + j -> dst row = s*H + nf*8 + j
        std::vector<__fp16> fp16_w(raw_w.size());
        const uint32_t K = w->K;
        for (uint32_t col = 0; col < w->N; col++) {
          const uint32_t nf = col >> 5, l = col & 31u;
          const uint32_t s_idx = l >> 3, j_idx = l & 7u;
          const uint32_t dst_row = s_idx * H + nf * 8u + j_idx;
          memcpy(fp16_w.data() + size_t(dst_row) * K, raw_w.data() + size_t(col) * K, size_t(K) * 2u);
        }
        NSData* blob = make_milblob_v2(fp16_w.data(), fp16_w.size());
        std::string mil_str = mil_conv1x1_sig(tm, K, w->N);
        NSData* mil_data = [NSData dataWithBytes:mil_str.data() length:mil_str.size()];
        NSDictionary* wdict = @{@"@model_path/weights/w.bin" : @{@"offset" : @(0), @"data" : blob}};
        id desc = ((id(*)(id, SEL, id, id, id))objc_msgSend)(
            cDesc, sel_registerName("modelWithMILText:weights:optionsPlist:"), mil_data, wdict, nil);
        if (!desc) return;
        id mdl = ((id(*)(id, SEL, id))objc_msgSend)(cMdl, sel_registerName("inMemoryModelWithDescriptor:"), desc);
        if (!mdl) return;
        NSString* lp = nil;
        if (!compile_and_load_cached(mdl, mil_data, blob, lp, li == 0)) return;
        LayerProg& lp_out = progs_ptr[li];
        lp_out.K = K;
        lp_out.N = w->N;
        lp_out.tile_M = tm;
        lp_out.mdl = mdl;
        lp_out.local_path = lp;
        id oi = ((id(*)(id, SEL, IOSurfaceRef))objc_msgSend)(cSurf, sel_registerName("objectWithIOSurface:"), in_s);
        id oo = ((id(*)(id, SEL, IOSurfaceRef))objc_msgSend)(cSurf, sel_registerName("objectWithIOSurface:"), out_s);
        lp_out.req[0] = ((id(*)(id, SEL, id, id, id, id, id, id, id))objc_msgSend)(
            cReq,
            sel_registerName("requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:"),
            @[oi], @[@(0)], @[oo], @[@(0)], nil, nil, @(0));
        lp_out.ready = true;
        ok_ptr->fetch_add(1, std::memory_order_relaxed);
      }
    });
    bk.active = (ok_cnt.load() > 0);
    return bk.active;
  }

  bool init_multi(id<MTLDevice> dev,
                  const std::vector<const Lin*>& w_in, uint32_t tile_in_gdn, uint32_t tile_in_attn,
                  const std::vector<const Lin*>& w_out, uint32_t tile_out,
                  const std::vector<const Lin*>& w_sdown, uint32_t tile_sdown,
                  const std::vector<const Lin*>& w_moein = {}, uint32_t E = 0, uint32_t I = 0,
                  const std::vector<const Lin*>& w_up = {}, uint32_t tile_up = 1024, uint32_t H = 2048, uint32_t HC = 4) {
    void* dl = dlopen("/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine", RTLD_NOW);
    if (!dl) return false;
    Class cInfo = objc_getClass("_ANEDeviceInfo");
    Class cDesc = objc_getClass("_ANEInMemoryModelDescriptor");
    Class cMdl = objc_getClass("_ANEInMemoryModel");
    Class cReq = objc_getClass("_ANERequest");
    Class cSurf = objc_getClass("_ANEIOSurfaceObject");
    if (!cInfo || !cDesc || !cMdl || !cReq || !cSurf) return false;
    if (!((BOOL(*)(id, SEL))objc_msgSend)(cInfo, sel_registerName("hasANE"))) return false;

    req_ev = [dev newSharedEvent];
    done_ev = [dev newSharedEvent];
    req_ev.signaledValue = 0;
    done_ev.signaledValue = 0;

    auto t0 = std::chrono::steady_clock::now();
    bool any = false;
    if (!w_in.empty()) {
      std::vector<uint32_t> tms;
      tms.reserve(w_in.size());
      for (const Lin* w : w_in) tms.push_back((w && w->N <= 10240u) ? tile_in_attn : tile_in_gdn);
      any |= init_bank(dev, BANK_IN, w_in, tms, 1u, std::max(tile_in_gdn, tile_in_attn) + 1024u, cDesc, cMdl, cReq, cSurf);
    }
    if (!w_out.empty()) {
      std::vector<uint32_t> tms(w_out.size(), tile_out);
      any |= init_bank(dev, BANK_OUT, w_out, tms, 1u, tile_out + 1024u, cDesc, cMdl, cReq, cSurf);
    }
    if (!w_sdown.empty()) {
      if (!w_moein.empty() && w_moein.size() == w_sdown.size() && E > 0 && I > 0) {
        any |= init_shared_bank(dev, w_moein, w_sdown, E, I, tile_sdown, MAX_TILES, cDesc, cMdl, cReq, cSurf);
      } else {
        std::vector<uint32_t> tms(w_sdown.size(), tile_sdown);
        any |= init_bank(dev, BANK_SDOWN, w_sdown, tms, MAX_TILES, tile_sdown * 2u, cDesc, cMdl, cReq, cSurf);
      }
    }
    if (!w_up.empty()) {
      any |= init_up_bank(dev, w_up, tile_up, H, HC, cDesc, cMdl, cReq, cSurf);
    }
    if (!any) return false;

    // Warm up ANE silicon once at load time (~5 ms) so the very first 4K request has zero cold-ANE wakeup tax!
    for (int b = 0; b < NUM_BANKS; b++) {
      if (banks[b].active && !banks[b].progs.empty() && banks[b].progs[0].ready) {
        NSError* werr = nil;
        ((BOOL(*)(id, SEL, unsigned int, id, id, NSError**))objc_msgSend)(
            banks[b].progs[0].mdl, sel_registerName("evaluateWithQoS:options:request:error:"),
            0x21, @{}, banks[b].progs[0].req[0], &werr);
      }
    }

    // Default M >= 3072 for hybrid MTL3+ANE; override via DANKATTN_ANE_MIN_M (e.g. 2048) for A/B hill-climbing
    min_M = 3072u;
    if (const char* em = getenv("DANKATTN_ANE_MIN_M")) {
      const int v = atoi(em);
      if (v >= 512) min_M = uint32_t(v);
    }

    worker = std::thread([this]() {
      pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
      while (true) {
        Job job;
        {
          std::unique_lock<std::mutex> lk(mu);
          cv.wait(lk, [&]() { return stop_flag || !queue.empty(); });
          if (stop_flag && queue.empty()) break;
          job = queue.front();
          queue.pop_front();
        }
        uint32_t spins = 0;
        while (req_ev.signaledValue < job.wait_val) {
          if (++spins < 4000) asm volatile("yield");
          else std::this_thread::sleep_for(std::chrono::microseconds(10));
        }
        auto t0 = std::chrono::steady_clock::now();
        static const bool ane_noop = getenv("DANKATTN_ANE_NOOP") && atoi(getenv("DANKATTN_ANE_NOOP")) != 0;
        LayerProg& lp = banks[job.bank_id].progs[job.layer_idx];
        NSError* err = nil;
        if (!ane_noop) {
          for (uint32_t t = 0; t < job.n_tiles; t++) {
            ((BOOL(*)(id, SEL, unsigned int, id, id, NSError**))objc_msgSend)(
                lp.mdl, sel_registerName("evaluateWithQoS:options:request:error:"), 0x21, @{}, lp.req[t], &err);
          }
        }
        auto t1 = std::chrono::steady_clock::now();
        done_ev.signaledValue = job.done_val;
        eval_count[job.bank_id].fetch_add(job.n_tiles, std::memory_order_relaxed);
        eval_us_total[job.bank_id].fetch_add(
            uint64_t(std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count()),
            std::memory_order_relaxed);
      }
    });

    enabled = true;
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    NSString* arch = ((id(*)(id, SEL))objc_msgSend)(cInfo, sel_registerName("aneArchitectureType"));
    long cores = ((long(*)(id, SEL))objc_msgSend)(cInfo, sel_registerName("numANECores"));
    fprintf(stderr, "dankattn: ANE multi-bank prefill ready (%s, %ld cores, in=%d[%u] out=%d[%u] %s=%d[%u] up=%d[%u], compiled in %.0f ms)\n",
            arch ? arch.UTF8String : "h17g", cores,
            int(banks[BANK_IN].active), banks[BANK_IN].tile_M,
            int(banks[BANK_OUT].active), banks[BANK_OUT].tile_M,
            shared_full ? "shared_ffn" : "sdown",
            int(banks[BANK_SDOWN].active), banks[BANK_SDOWN].tile_M,
            int(banks[BANK_UP].active), banks[BANK_UP].tile_M, ms);
    return true;
  }

  // Split-batch tiles (for mm.in and mm.out): leaves at least 512 rows for GPU
  uint32_t split_tiles(BankId bid, uint32_t M, uint32_t li) const {
    const Bank& bk = banks[bid];
    if (!enabled || !bk.active || li >= bk.progs.size() || !bk.progs[li].ready) return 0;
    if (M < bk.min_M) return 0;
    return 1u;
  }

  // Full-batch tiles (for mm.moe.sdown): offloads 100% of M rows when M is an exact multiple of tile_M (<= MAX_TILES)
  uint32_t full_tiles(BankId bid, uint32_t M, uint32_t li) const {
    const Bank& bk = banks[bid];
    if (!enabled || !bk.active || li >= bk.progs.size() || !bk.progs[li].ready) return 0;
    if (M < bk.tile_M || (M % bk.tile_M) != 0) return 0;
    const uint32_t nt = M / bk.tile_M;
    return (nt >= 1u && nt <= bk.max_tiles) ? nt : 0u;
  }

  void enqueue(BankId bid, uint32_t layer_idx, uint32_t n_tiles, uint64_t wait_val, uint64_t done_val) {
    {
      std::lock_guard<std::mutex> lk(mu);
      queue.push_back(Job{uint32_t(bid), layer_idx, n_tiles, wait_val, done_val});
    }
    cv.notify_one();
  }

  void teardown() {
    if (worker.joinable()) {
      {
        std::lock_guard<std::mutex> lk(mu);
        stop_flag = true;
      }
      cv.notify_all();
      worker.join();
    }
    const char* names[NUM_BANKS] = {"in", "out", "sdown", "up"};
    for (int b = 0; b < NUM_BANKS; b++) {
      const uint64_t ec = eval_count[b].load();
      if (ec > 0) {
        fprintf(stderr, "dankattn: ANE[%s] stats: %llu tiles, avg %.2f ms/tile (total %.1f ms)\n",
                names[b], (unsigned long long)ec, double(eval_us_total[b].load()) / double(ec) / 1000.0,
                double(eval_us_total[b].load()) / 1000.0);
      }
      Bank& bk = banks[b];
      for (auto& lp : bk.progs) {
        if (lp.mdl) {
          NSError* err = nil;
          ((BOOL(*)(id, SEL, unsigned int, NSError**))objc_msgSend)(lp.mdl, sel_registerName("unloadWithQoS:error:"), 0x15, &err);
        }
        if (lp.local_path && !ane_cache_enabled()) [[NSFileManager defaultManager] removeItemAtPath:lp.local_path error:nil];
        lp.mdl = nil;
        for (uint32_t t = 0; t < MAX_TILES; t++) lp.req[t] = nil;
      }
      bk.progs.clear();
      for (uint32_t t = 0; t < MAX_TILES; t++) {
        bk.in_buf[t] = nil;
        bk.out_buf[t] = nil;
        if (bk.in_surf[t]) { CFRelease(bk.in_surf[t]); bk.in_surf[t] = nullptr; }
        if (bk.out_surf[t]) { CFRelease(bk.out_surf[t]); bk.out_surf[t] = nullptr; }
      }
      bk.active = false;
    }
    enabled = false;
  }

  ~AneOffload() { teardown(); }
};

}  // namespace dankattn
