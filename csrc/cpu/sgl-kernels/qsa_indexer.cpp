// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Qwen4 QSA indexer kernels.
//
// qsa_indexer_norm_rope_cpu: per-head Gemma RMSNorm followed by (interleaved
// M-)RoPE, one pass over the rows instead of norm + rope.
//
// qsa_indexer_select_cpu: scores every visible compressed block,
//   score[j] = sum_{h<4} relu(dot(q[row, h, :], K_j))   (bf16 in, fp32 acc),
// and writes the top-k blocks by (score desc, index asc) in ascending index
// order, -1 padded, in one streaming pass per row without materializing the
// [T, max_blocks] logits that paged_mqa_logits_cpu + topk_transform_512_cpu
// need. Keys are scored 16 at a time with dpbf16 (or, for 16 rows of one
// request with head_dim 128, an AMX tile); top-k uses a 1024-bin histogram
// and refines only the bin holding the k-th score. Few rows are split into
// (row, chunk) work items so short decode batches still use every thread.

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

#include <immintrin.h>

#include "common.h"
#include "vec.h"

#if !defined(CPU_CAPABILITY_AVX512)
static_assert(false,
              "qsa_indexer.cpp is only compiled into the AVX512+AMX _C target "
              "(VLLM_EXT_SRC_SGL) and requires CPU_CAPABILITY_AVX512.");
#endif

namespace {

using bf16 = at::BFloat16;

// Per-thread scratch reused across calls (slot = independent buffer).
inline float* scratch_f32(size_t n, int slot) {
  thread_local std::vector<float> buf[6];
  if (buf[slot].size() < n) buf[slot].resize(n);
  return buf[slot].data();
}
inline uint16_t* scratch_u16(size_t n) {
  thread_local std::vector<uint16_t> buf;
  if (buf.size() < n) buf.resize(n);
  return buf.data();
}

// ---------------------------------------------------------------- norm + rope
constexpr int kMaxD = 512;  // per-row buffers live on the stack

inline float bits_to_f(uint32_t u) {
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}
inline uint32_t f_to_bits(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return u;
}
// bf16 (as uint16) -> fp32
inline float ld_bf(uint16_t h) {
  return bits_to_f(static_cast<uint32_t>(h) << 16);
}
// fp32 -> bf16 bits, round-to-nearest-even, NaN -> 0x7FC0 (==
// c10::BFloat16(float)).
inline uint16_t to_bf_bits(float f) {
  const uint32_t u = f_to_bits(f);
  const uint32_t r = (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
  return ((u & 0x7FFFFFFFu) > 0x7F800000u) ? static_cast<uint16_t>(0x7FC0u)
                                           : static_cast<uint16_t>(r);
}
// round-to-bf16 and back to fp32 (bf()).
inline float bfr(float f) { return ld_bf(to_bf_bits(f)); }

// Sum of squares of `n` (multiple of 16) floats in the fixed lane-tree order.
inline float sumsq16(const float* v, int n) {
  float acc[16];
  for (int l = 0; l < 16; ++l) acc[l] = 0.f;
  for (int c = 0; c < n; c += 16) {
#pragma omp simd
    for (int l = 0; l < 16; ++l) acc[l] += v[c + l] * v[c + l];
  }
  for (int w = 8; w >= 1; w >>= 1)
    for (int l = 0; l < w; ++l) acc[l] += acc[l + w];
  return acc[0];
}

void norm_rope_rows(int64_t t0, int64_t t1, int64_t H, int D, int half,
                    int rotary_dim, const uint16_t* w, float eps,
                    const uint16_t* x, int64_t xs0, int64_t xs1, uint16_t* out,
                    int64_t os0, int64_t os1, const int64_t* pos, int64_t ps0,
                    int64_t ps1, const int* axis, const uint16_t* cache,
                    int64_t cs0) {
  alignas(64) float y[kMaxD];
  alignas(64) float cosv[kMaxD / 2];
  alignas(64) float sinv[kMaxD / 2];
  alignas(64) float wp1[kMaxD];
  for (int i = 0; i < D; ++i) wp1[i] = ld_bf(w[i]) + 1.0f;
  for (int64_t t = t0; t < t1; ++t) {
    for (int j = 0; j < half; ++j) {
      const uint16_t* crow = cache + pos[axis[j] * ps0 + t * ps1] * cs0;
      cosv[j] = ld_bf(crow[j]);
      sinv[j] = ld_bf(crow[half + j]);
    }
    for (int64_t h = 0; h < H; ++h) {
      const uint16_t* xr = x + t * xs0 + h * xs1;
      uint16_t* orow = out + t * os0 + h * os1;
#pragma omp simd
      for (int i = 0; i < D; ++i) y[i] = ld_bf(xr[i]);
      const float r =
          1.0f / std::sqrt(sumsq16(y, D) / static_cast<float>(D) + eps);
#pragma omp simd
      for (int i = 0; i < D; ++i) y[i] = bfr(y[i] * r * wp1[i]);
#pragma omp simd
      for (int j = 0; j < half; ++j) {
        const float x1 = y[j], x2 = y[j + half];
        // Each product is rounded to bf16 like the bf16 RoPE it replaces.
        const float o1 = bfr(x1 * cosv[j]) - bfr(x2 * sinv[j]);
        const float o2 = bfr(x2 * cosv[j]) + bfr(x1 * sinv[j]);
        orow[j] = to_bf_bits(o1);
        orow[j + half] = to_bf_bits(o2);
      }
#pragma omp simd
      for (int i = rotary_dim; i < D; ++i) orow[i] = to_bf_bits(y[i]);
    }
  }
}

// ------------------------------------------------------------------- select

constexpr int kHeads = 4;
constexpr int64_t kMinChunk =
    256;  // min columns per work item in the column-split path

struct Args {
  const bf16* q;
  int64_t q_s0, q_s1;
  int64_t D;
  const bf16* kc;
  int64_t kc_s0, kc_s1;
  int64_t nb, PS;
  const int32_t* bt;
  int64_t bt_s0, bt_s1;
  int64_t R, W;
  const int32_t* t2r;
  const int32_t* vis;
  int64_t topk;
  int32_t* out;
  int64_t out_s0;
  bool amx;  // AMX 16-row x 16-key tile scorer allowed (prefill rows sharing
             // one request, D == 128)
};

inline int64_t row_req(const Args& a, int64_t row) {
  int64_t r = a.t2r[row];
  return std::min<int64_t>(std::max<int64_t>(r, 0),
                           std::max<int64_t>(a.R - 1, 0));
}
inline int64_t row_len(const Args& a, int64_t row) {
  int64_t L = a.vis[row];
  return std::min<int64_t>(std::max<int64_t>(L, 0), a.W * a.PS);
}

inline float relu(float x) { return x > 0.f ? x : 0.f; }

// Reduce 16 accumulators (each 16 fp32 lanes) with the lane tree (8,4,2,1);
// result[k] = tree(acc[k]).
inline __m512 reduce16x16(const __m512 a[16]) {
  __m512 x[8], y[4], z[2];
  for (int i = 0; i < 8; ++i)
    x[i] = _mm512_add_ps(_mm512_shuffle_f32x4(a[2 * i], a[2 * i + 1], 0x44),
                         _mm512_shuffle_f32x4(a[2 * i], a[2 * i + 1], 0xEE));
  for (int m = 0; m < 4; ++m)
    y[m] = _mm512_add_ps(_mm512_shuffle_f32x4(x[2 * m], x[2 * m + 1], 0x88),
                         _mm512_shuffle_f32x4(x[2 * m], x[2 * m + 1], 0xDD));
  for (int p = 0; p < 2; ++p)
    z[p] = _mm512_add_ps(_mm512_shuffle_ps(y[2 * p], y[2 * p + 1], 0x44),
                         _mm512_shuffle_ps(y[2 * p], y[2 * p + 1], 0xEE));
  __m512 r = _mm512_add_ps(_mm512_shuffle_ps(z[0], z[1], 0x88),
                           _mm512_shuffle_ps(z[0], z[1], 0xDD));
  // lane 4q+m holds key 4m+q -> natural order
  const __m512i idx =
      _mm512_setr_epi32(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
  return _mm512_permutexvar_ps(idx, r);
}

// Scores of 16 keys (kp[i] = key pointers, zero-key for padding) for one query
// row.
template <int NV>
inline __m512 score_tile16(const bf16* qrow, int64_t q_s1,
                           const bf16* const* kp) {
  __m512 total = _mm512_setzero_ps();
  const __m512 zero = _mm512_setzero_ps();
  for (int h = 0; h < kHeads; ++h) {
    __m512bh qv[NV];
    for (int c = 0; c < NV; ++c)
      qv[c] = (__m512bh)_mm512_loadu_si512(qrow + h * q_s1 + c * 32);
    __m512 acc[16];
    for (int k = 0; k < 16; ++k) {
      __m512 t = _mm512_setzero_ps();
      for (int c = 0; c < NV; ++c)
        t = _mm512_dpbf16_ps(t, qv[c],
                             (__m512bh)_mm512_loadu_si512(kp[k] + c * 32));
      acc[k] = t;
    }
    total = _mm512_add_ps(total, _mm512_max_ps(reduce16x16(acc), zero));
  }
  return total;
}

template <int NV>
void score_range_vec(const Args& a, int64_t row, int64_t j0, int64_t j1,
                     float* s) {
  const float NEG_INF = -std::numeric_limits<float>::infinity();
  const int64_t r = row_req(a, row);
  const bf16* qrow = a.q + row * a.q_s0;
  alignas(64) static const bf16 kZeroKey[256] = {};
  const bf16* kp[16];
  for (int64_t j = j0; j < j1; j += 16) {
    const int n = static_cast<int>(std::min<int64_t>(16, j1 - j));
    uint32_t bad = 0;  // lanes whose block is invalid
    const int64_t blk = j / a.PS;
    const int64_t off = j - blk * a.PS;
    if (off + n <= a.PS) {  // whole tile inside one page
      const int64_t phys = a.bt[r * a.bt_s0 + blk * a.bt_s1];
      if (phys < 0 || phys >= a.nb) {
        for (int i = 0; i < 16; ++i) kp[i] = kZeroKey;
        bad = 0xFFFF;
      } else {
        const bf16* base = a.kc + phys * a.kc_s0 + off * a.kc_s1;
        for (int i = 0; i < 16; ++i)
          kp[i] = i < n ? base + i * a.kc_s1 : kZeroKey;
      }
    } else {
      for (int i = 0; i < 16; ++i) {
        kp[i] = kZeroKey;
        if (i >= n) continue;
        const int64_t jj = j + i, b = jj / a.PS;
        const int64_t phys = a.bt[r * a.bt_s0 + b * a.bt_s1];
        if (phys < 0 || phys >= a.nb) {
          bad |= 1u << i;
        } else {
          kp[i] = a.kc + phys * a.kc_s0 + (jj - b * a.PS) * a.kc_s1;
        }
      }
    }
    __m512 v = score_tile16<NV>(qrow, a.q_s1, kp);
    if (bad)
      v = _mm512_mask_mov_ps(v, static_cast<__mmask16>(bad),
                             _mm512_set1_ps(NEG_INF));
    const __mmask16 m =
        n >= 16 ? __mmask16(0xFFFF) : static_cast<__mmask16>((1u << n) - 1);
    _mm512_mask_storeu_ps(s + (j - j0), m, v);
  }
}
// Scores columns [j0, j1) of `row` into s[0 .. j1-j0).
void score_range(const Args& a, int64_t row, int64_t j0, int64_t j1, float* s) {
  switch (a.D / 32) {
    case 1:
      return score_range_vec<1>(a, row, j0, j1, s);
    case 2:
      return score_range_vec<2>(a, row, j0, j1, s);
    case 3:
      return score_range_vec<3>(a, row, j0, j1, s);
    case 4:
      return score_range_vec<4>(a, row, j0, j1, s);
    case 5:
      return score_range_vec<5>(a, row, j0, j1, s);
    case 6:
      return score_range_vec<6>(a, row, j0, j1, s);
    case 7:
      return score_range_vec<7>(a, row, j0, j1, s);
    default:
      return score_range_vec<8>(a, row, j0, j1, s);
  }
}

// Select topk of s[0..L) by (score desc, index asc); write ascending ids, -1
// padded.
void select_row(const Args& a, const float* s, int64_t L, int32_t* out) {
  const int64_t topk = a.topk;
  if (L <= topk) {
    for (int64_t i = 0; i < topk; ++i)
      out[i] = i < L ? static_cast<int32_t>(i) : -1;
    return;
  }
  // NaN scores are mapped to -inf (keeps the order total).
  float* tmp = scratch_f32(static_cast<size_t>(L), 1);
  const float NEG_INF = -std::numeric_limits<float>::infinity();
  for (int64_t i = 0; i < L; ++i) tmp[i] = (s[i] == s[i]) ? s[i] : NEG_INF;
  std::nth_element(tmp, tmp + (topk - 1), tmp + L,
                   [](float x, float y) { return x > y; });
  const float thr = tmp[topk - 1];
  int64_t gt = 0;
  for (int64_t i = 0; i < L; ++i) {
    float v = (s[i] == s[i]) ? s[i] : NEG_INF;
    gt += v > thr;
  }
  int64_t eq_need = topk - gt;
  int64_t n = 0;
  for (int64_t i = 0; i < L && n < topk; ++i) {
    float v = (s[i] == s[i]) ? s[i] : NEG_INF;
    if (v > thr) {
      out[n++] = static_cast<int32_t>(i);
    } else if (v == thr && eq_need > 0) {
      out[n++] = static_cast<int32_t>(i);
      --eq_need;
    }
  }
  for (; n < topk; ++n)
    out[n] = -1;  // unreachable (L > topk) but keeps rows fully written
}

constexpr int kBins = 1024;

// Exact top-k (L > topk) via a 1024-bin histogram over [min, max]: only the
// bin holding the k-th score is refined. Returns false for degenerate rows
// (all equal / non-finite range); the caller then uses select_row.
bool select_row_fast(const Args& a, const float* s, int64_t L, int32_t* out) {
  const int64_t topk = a.topk;
  const float NEG_INF = -std::numeric_limits<float>::infinity();
  // pass A: min over finite, max over all
  __m512 vlo = _mm512_set1_ps(std::numeric_limits<float>::infinity());
  __m512 vhi = _mm512_set1_ps(NEG_INF);
  const __m512 vninf = _mm512_set1_ps(NEG_INF);
  for (int64_t i = 0; i < L; i += 16) {
    const int64_t n = std::min<int64_t>(16, L - i);
    const __mmask16 m =
        n >= 16 ? __mmask16(0xFFFF) : static_cast<__mmask16>((1u << n) - 1);
    const __m512 v = _mm512_mask_loadu_ps(vninf, m, s + i);
    vhi = _mm512_max_ps(vhi, v);
    vlo = _mm512_mask_min_ps(vlo, _mm512_cmp_ps_mask(v, vninf, _CMP_GT_OQ), vlo,
                             v);
  }
  const float lo = _mm512_reduce_min_ps(vlo), hi = _mm512_reduce_max_ps(vhi);
  if (!(lo < hi) || !(hi <= std::numeric_limits<float>::max())) return false;
  const float inv = static_cast<float>(kBins) / (hi - lo);
  if (!std::isfinite(inv)) return false;

  uint16_t* bins = scratch_u16(static_cast<size_t>(L) + 32);
  int32_t cnt[kBins];
  std::memset(cnt, 0, sizeof(cnt));
  const __m512 vl = _mm512_set1_ps(lo), vinv = _mm512_set1_ps(inv);
  const __m512i vmax = _mm512_set1_epi32(kBins - 1),
                vzero = _mm512_setzero_si512();
  alignas(64) uint16_t tmp16[16];
  for (int64_t i = 0; i < L; i += 16) {
    const int64_t n = std::min<int64_t>(16, L - i);
    const __mmask16 m =
        n >= 16 ? __mmask16(0xFFFF) : static_cast<__mmask16>((1u << n) - 1);
    const __m512 v = _mm512_mask_loadu_ps(vninf, m, s + i);
    __m512i b = _mm512_cvttps_epi32(
        _mm512_mul_ps(_mm512_sub_ps(v, vl), vinv));  // -inf -> INT_MIN -> 0
    b = _mm512_min_epi32(_mm512_max_epi32(b, vzero), vmax);
    _mm256_store_si256(reinterpret_cast<__m256i*>(tmp16),
                       _mm512_cvtepi32_epi16(b));
    std::memcpy(bins + i, tmp16, 32);
    for (int64_t x = 0; x < n; ++x) ++cnt[tmp16[x]];
  }
  // threshold bin
  int64_t above = 0;
  int bt = kBins - 1;
  for (; bt > 0; --bt) {
    if (above + cnt[bt] >= topk) break;
    above += cnt[bt];
  }
  const int64_t need =
      topk - above;  // elements to take from bin bt (1..cnt[bt])
  const int64_t nc = cnt[bt];
  float* cand = scratch_f32(static_cast<size_t>(nc) + 16, 4);
  {
    int64_t n = 0;
    const __m512i vbt = _mm512_set1_epi16(static_cast<short>(bt));
    for (int64_t i = 0; i < L; i += 32) {
      const int64_t cntv = std::min<int64_t>(32, L - i);
      __mmask32 eq = _mm512_cmpeq_epi16_mask(_mm512_loadu_si512(bins + i), vbt);
      if (cntv < 32)
        eq &= (__mmask32(1) << cntv) - 1;  // never reads stale tail bins
      while (eq) {
        cand[n++] = s[i + __builtin_ctz(eq)];
        eq &= eq - 1;
      }
    }
  }
  float thr;
  int64_t eq_need;
  {
    std::nth_element(cand, cand + (need - 1), cand + nc,
                     [](float x, float y) { return x > y; });
    thr = cand[need - 1];
    int64_t gtc = 0;
    for (int64_t i = 0; i < nc; ++i) gtc += cand[i] > thr;
    eq_need = need - gtc;
  }
  int64_t n = 0;
  const __m512i vbt = _mm512_set1_epi16(static_cast<short>(bt));
  for (int64_t i = 0; i < L && n < topk; i += 32) {
    const int64_t cntv = std::min<int64_t>(32, L - i);
    const __m512i bv = _mm512_loadu_si512(bins + i);
    __mmask32 gt = _mm512_cmpgt_epu16_mask(bv, vbt);
    __mmask32 eq = _mm512_cmpeq_epi16_mask(bv, vbt);
    if (cntv < 32) {
      const __mmask32 valid = (__mmask32(1) << cntv) - 1;
      gt &= valid;
      eq &= valid;
    }
    __mmask32 any = gt | eq;
    while (any) {
      const int bit = __builtin_ctz(any);
      any &= any - 1;
      if ((gt >> bit) & 1) {
        out[n++] = static_cast<int32_t>(i + bit);
      } else {
        const float v = s[i + bit];
        if (v > thr) {
          out[n++] = static_cast<int32_t>(i + bit);
        } else if (v == thr && eq_need > 0) {
          out[n++] = static_cast<int32_t>(i + bit);
          --eq_need;
        }
      }
    }
  }
  for (; n < topk; ++n) out[n] = -1;
  return true;
}

void select_row_dispatch(const Args& a, const float* s, int64_t L,
                         int32_t* out) {
  if (L > a.topk && select_row_fast(a, s, L, out)) return;
  select_row(a, s, L, out);
}

// ---------------------------------------------------------------------------------------------
// AMX scorer for 16 consecutive query rows of ONE request (prefill chunks):
// C[key][row] = K . Q^T with the compressed keys as the A operand (loaded
// straight from the cache by tileloadd, no repack) and the 16 rows' q packed
// once per tile into VNNI B tiles. relu + head sum in registers, 16x16
// transpose to row-major scores. Each (row, key) score is one tile dot product
// (fixed hardware order), so results do not depend on the thread count or on
// which thread runs the tile. The fp32 summation order differs from the
// lane-tree path (tolerance eps = 1e-5 * max|score|).
struct TileCfg {
  uint8_t palette;
  uint8_t start_row;
  uint8_t reserved[14];
  uint16_t colsb[16];
  uint8_t rows[16];
};

inline void amx_config() {
  TileCfg cfg;
  std::memset(&cfg, 0, sizeof(cfg));
  cfg.palette = 1;
  for (int i = 0; i < 8; ++i) {
    cfg.colsb[i] = 64;
    cfg.rows[i] = 16;
  }
  _tile_loadconfig(&cfg);
}

// In-place 16x16 transpose of 32-bit elements held in 16 zmm.
inline void transpose16x16(__m512i r[16]) {
  __m512i t[16], u[16];
  for (int i = 0; i < 8; ++i) {
    t[2 * i] = _mm512_unpacklo_epi32(r[2 * i], r[2 * i + 1]);
    t[2 * i + 1] = _mm512_unpackhi_epi32(r[2 * i], r[2 * i + 1]);
  }
  for (int g = 0; g < 4; ++g) {
    u[4 * g + 0] = _mm512_unpacklo_epi64(t[4 * g], t[4 * g + 2]);
    u[4 * g + 1] = _mm512_unpackhi_epi64(t[4 * g], t[4 * g + 2]);
    u[4 * g + 2] = _mm512_unpacklo_epi64(t[4 * g + 1], t[4 * g + 3]);
    u[4 * g + 3] = _mm512_unpackhi_epi64(t[4 * g + 1], t[4 * g + 3]);
  }
  for (int k = 0; k < 4; ++k) {
    const __m512i a0 = u[k], a1 = u[4 + k], a2 = u[8 + k], a3 = u[12 + k];
    const __m512i v0 = _mm512_shuffle_i32x4(a0, a1, 0x88),
                  v1 = _mm512_shuffle_i32x4(a2, a3, 0x88);
    const __m512i w0 = _mm512_shuffle_i32x4(a0, a1, 0xDD),
                  w1 = _mm512_shuffle_i32x4(a2, a3, 0xDD);
    r[k] = _mm512_shuffle_i32x4(v0, v1, 0x88);
    r[8 + k] = _mm512_shuffle_i32x4(v0, v1, 0xDD);
    r[4 + k] = _mm512_shuffle_i32x4(w0, w1, 0x88);
    r[12 + k] = _mm512_shuffle_i32x4(w0, w1, 0xDD);
  }
}

// Number of rows in one AMX row tile.
constexpr int kTile = 16;

// True if rows [row0, row0+16) can be scored by amx_score_tile (same request, D
// == 128, all in range).
inline bool amx_tile_eligible(const Args& a, int64_t row0, int64_t T) {
  if (!a.amx || a.D != 128 || row0 + kTile > T) return false;
  const int64_t r = row_req(a, row0);
  for (int i = 1; i < kTile; ++i)
    if (row_req(a, row0 + i) != r) return false;
  return true;
}

// Scores keys [0, Lpad) (Lpad multiple of 16) for 16 rows into S[n * ld + j].
// Tile config must be loaded.
void amx_score_tile(const Args& a, int64_t row0, int64_t Lpad, float* S,
                    int64_t ld) {
  const float NEG_INF = -std::numeric_limits<float>::infinity();
  const int64_t r = row_req(a, row0);
  alignas(64) uint32_t Bp[16 * 256];  // [head*4 + chunk][i][n] dwords
  alignas(64) float Cb[4 * 256];      // [head][key][row]
  alignas(64) bf16 stg[16 * 128];
  for (int h = 0; h < kHeads; ++h)
    for (int c = 0; c < 4; ++c) {
      __m512i m[16];
      for (int n = 0; n < 16; ++n)
        m[n] =
            _mm512_loadu_si512(a.q + (row0 + n) * a.q_s0 + h * a.q_s1 + c * 32);
      transpose16x16(m);
      for (int i = 0; i < 16; ++i)
        _mm512_store_si512(Bp + (h * 4 + c) * 256 + i * 16, m[i]);
    }
  const __m512 zero = _mm512_setzero_ps();
  const __m512 vninf = _mm512_set1_ps(NEG_INF);
  for (int64_t j0 = 0; j0 < Lpad; j0 += 16) {
    const int64_t blk = j0 / a.PS, off = j0 - blk * a.PS;
    const bf16* base;
    int64_t stride_b;
    uint32_t bad = 0;
    if (off + 16 <= a.PS) {
      const int64_t phys = blk < a.W ? a.bt[r * a.bt_s0 + blk * a.bt_s1] : -1;
      if (phys < 0 || phys >= a.nb) {
        for (int n = 0; n < 16; ++n) {
          float* o = S + n * ld + j0;
          _mm512_storeu_ps(o, vninf);
        }
        continue;
      }
      base = a.kc + phys * a.kc_s0 + off * a.kc_s1;
      stride_b = a.kc_s1 * 2;
    } else {  // tile straddles pages: stage the 16 keys contiguously
      for (int i = 0; i < 16; ++i) {
        const int64_t jj = j0 + i, b = jj / a.PS;
        bf16* d = stg + i * 128;
        const int64_t phys = b < a.W ? a.bt[r * a.bt_s0 + b * a.bt_s1] : -1;
        if (phys < 0 || phys >= a.nb) {
          std::memset(d, 0, 256);
          bad |= 1u << i;
        } else {
          std::memcpy(d, a.kc + phys * a.kc_s0 + (jj - b * a.PS) * a.kc_s1,
                      256);
        }
      }
      base = stg;
      stride_b = 256;
    }
    _tile_zero(4);
    _tile_zero(5);
    _tile_zero(6);
    _tile_zero(7);
    const uint32_t* b0 = Bp;
#define SEL_STEP(CH, TA)                         \
  _tile_loadd(TA, base + (CH) * 32, stride_b);   \
  _tile_loadd(1, b0 + (0 * 4 + (CH)) * 256, 64); \
  _tile_loadd(2, b0 + (1 * 4 + (CH)) * 256, 64); \
  _tile_loadd(3, b0 + (2 * 4 + (CH)) * 256, 64); \
  _tile_dpbf16ps(4, TA, 1);                      \
  _tile_dpbf16ps(5, TA, 2);                      \
  _tile_dpbf16ps(6, TA, 3);                      \
  _tile_loadd(1, b0 + (3 * 4 + (CH)) * 256, 64); \
  _tile_dpbf16ps(7, TA, 1);
    SEL_STEP(0, 0)
    SEL_STEP(1, 0)
    SEL_STEP(2, 0)
    SEL_STEP(3, 0)
#undef SEL_STEP
    _tile_stored(4, Cb, 64);
    _tile_stored(5, Cb + 256, 64);
    _tile_stored(6, Cb + 512, 64);
    _tile_stored(7, Cb + 768, 64);
    __m512i T[16];
    for (int i = 0; i < 16; ++i) {
      __m512 acc = _mm512_setzero_ps();
      for (int h = 0; h < kHeads; ++h)
        acc = _mm512_add_ps(
            acc, _mm512_max_ps(_mm512_load_ps(Cb + h * 256 + i * 16), zero));
      if ((bad >> i) & 1u) acc = vninf;
      T[i] = _mm512_castps_si512(acc);
    }
    transpose16x16(T);
    for (int n = 0; n < 16; ++n) _mm512_storeu_si512(S + n * ld + j0, T[n]);
  }
}

// 16 rows: score then select. Rows with L <= topk get the identity row.
void amx_row_tile(const Args& a, int64_t row0) {
  int64_t Lm = 0;
  for (int i = 0; i < kTile; ++i)
    Lm = std::max<int64_t>(Lm, row_len(a, row0 + i));
  if (Lm > a.topk) {
    const int64_t Lpad = (Lm + 15) / 16 * 16;
    const int64_t ld = Lpad + 16;
    float* S = scratch_f32(static_cast<size_t>(16 * ld), 2);
    amx_score_tile(a, row0, Lpad, S, ld);
    for (int n = 0; n < kTile; ++n) {
      const int64_t L = row_len(a, row0 + n);
      select_row_dispatch(a, L > a.topk ? S + n * ld : nullptr, L,
                          a.out + (row0 + n) * a.out_s0);
    }
  } else {
    for (int n = 0; n < kTile; ++n)
      select_row(a, nullptr, row_len(a, row0 + n),
                 a.out + (row0 + n) * a.out_s0);
  }
}
}  // namespace

void qsa_indexer_norm_rope_cpu(const at::Tensor& x,
                               const at::Tensor& norm_weight, double eps,
                               const at::Tensor& positions,
                               const at::Tensor& cos_sin_cache,
                               at::IntArrayRef mrope_section,
                               int64_t rotary_dim, at::Tensor& out) {
  constexpr const char* op = "qsa_indexer_norm_rope_cpu";
  TORCH_CHECK(x.device().is_cpu() && out.device().is_cpu() &&
                  positions.device().is_cpu() &&
                  cos_sin_cache.device().is_cpu(),
              op, ": all tensors must be CPU tensors");
  TORCH_CHECK(x.dim() == 3, op, ": x must be [T,H,D], got dim ", x.dim());
  TORCH_CHECK(
      x.scalar_type() == at::kBFloat16 && out.scalar_type() == at::kBFloat16,
      op, ": x and out must be bfloat16");
  TORCH_CHECK(cos_sin_cache.scalar_type() == at::kBFloat16, op,
              ": cos_sin_cache must be bfloat16, got ",
              cos_sin_cache.scalar_type());
  TORCH_CHECK(out.sizes() == x.sizes(), op, ": out shape ", out.sizes(),
              " != x shape ", x.sizes());
  const int64_t T = x.size(0), H = x.size(1), D64 = x.size(2);
  TORCH_CHECK(D64 >= 16 && D64 <= kMaxD && D64 % 16 == 0, op,
              ": head dim must be a multiple of 16 in [16,", kMaxD, "], got ",
              D64);
  TORCH_CHECK(rotary_dim >= 2 && rotary_dim % 2 == 0 && rotary_dim <= D64, op,
              ": bad rotary_dim ", rotary_dim);
  TORCH_CHECK(x.stride(2) == 1 && out.stride(2) == 1, op,
              ": x and out must have inner stride 1, got x strides ",
              x.strides(), ", out strides ", out.strides());
  TORCH_CHECK(cos_sin_cache.dim() == 2 && cos_sin_cache.size(1) == rotary_dim &&
                  cos_sin_cache.stride(1) == 1,
              op, ": cos_sin_cache must be [max_pos,", rotary_dim,
              "] with inner stride 1, got sizes ", cos_sin_cache.sizes(),
              " strides ", cos_sin_cache.strides());
  TORCH_CHECK(positions.scalar_type() == at::kLong, op,
              ": positions must be int64");
  const int half = static_cast<int>(rotary_dim / 2);
  TORCH_CHECK(half <= kMaxD / 2, op, ": rotary_dim too large");
  if (positions.dim() == 2) {
    TORCH_CHECK(positions.size(0) == 3 && positions.size(1) == T &&
                    mrope_section.size() == 3,
                op,
                ": positions must be [3,T] with a 3-entry mrope_section, got "
                "positions ",
                positions.sizes(), " section size ", mrope_section.size());
  } else {
    TORCH_CHECK(
        positions.dim() == 1 && positions.size(0) == T &&
            mrope_section.size() == 0,
        op,
        ": positions must be [T] with an empty mrope_section, got positions ",
        positions.sizes());
  }
  TORCH_CHECK(norm_weight.device().is_cpu() && norm_weight.dim() == 1 &&
                  norm_weight.size(0) == D64 && norm_weight.stride(0) == 1 &&
                  norm_weight.scalar_type() == at::kBFloat16,
              op, ": norm_weight must be a contiguous bfloat16 [", D64, "]");
  if (T == 0 || H == 0) return;
  TORCH_CHECK(x.data_ptr() != out.data_ptr(), op, ": out must not alias x");

  // Interleaved MRoPE axis per rotary pair (T, H, W by j % 3 inside the
  // section limits), as in MRotaryEmbedding.
  int axis[kMaxD / 2];
  for (int j = 0; j < half; ++j) {
    int a = 0;
    if (positions.dim() == 2) {
      if (j % 3 == 1 && j < 3 * mrope_section[1])
        a = 1;
      else if (j % 3 == 2 && j < 3 * mrope_section[2])
        a = 2;
    }
    axis[j] = a;
  }
  const int64_t* pos = positions.data_ptr<int64_t>();
  const int64_t ps0 = positions.dim() == 2 ? positions.stride(0) : 0;
  const int64_t ps1 =
      positions.dim() == 2 ? positions.stride(1) : positions.stride(0);
  const int64_t max_pos = cos_sin_cache.size(0);
  {
    const int64_t nrows = positions.dim() == 2 ? 3 : 1;
    int64_t bad = 0;
    for (int64_t a = 0; a < nrows; ++a)
      for (int64_t t = 0; t < T; ++t) {
        const int64_t p = pos[a * ps0 + t * ps1];
        bad |= static_cast<int64_t>(p < 0 || p >= max_pos);
      }
    TORCH_CHECK(!bad, op, ": position out of cos_sin_cache range [0,", max_pos,
                ")");
  }

  const uint16_t* xp = reinterpret_cast<const uint16_t*>(x.const_data_ptr());
  uint16_t* outp = reinterpret_cast<uint16_t*>(out.mutable_data_ptr());
  const uint16_t* cp =
      reinterpret_cast<const uint16_t*>(cos_sin_cache.const_data_ptr());
  const uint16_t* wp =
      reinterpret_cast<const uint16_t*>(norm_weight.const_data_ptr());
  const int D = static_cast<int>(D64);
  const float feps = static_cast<float>(eps);
  const int64_t grain = std::max<int64_t>(1, (int64_t{1} << 14) / (H * D));
  at::parallel_for(0, T, grain, [&](int64_t b, int64_t e) {
    norm_rope_rows(b, e, H, D, half, static_cast<int>(rotary_dim), wp, feps, xp,
                   x.stride(0), x.stride(1), outp, out.stride(0), out.stride(1),
                   pos, ps0, ps1, axis, cp, cos_sin_cache.stride(0));
  });
}

void qsa_indexer_select_cpu(const at::Tensor& q, const at::Tensor& k_cache,
                            const at::Tensor& block_table,
                            const at::Tensor& token_to_req,
                            const at::Tensor& visible_blocks, int64_t topk,
                            at::Tensor& out) {
  const char* op = "qsa_indexer_select_cpu";
  CHECK_CPU(q);
  CHECK_CPU(k_cache);
  CHECK_CPU(block_table);
  CHECK_CPU(token_to_req);
  CHECK_CPU(visible_blocks);
  CHECK_CPU(out);
  TORCH_CHECK(q.scalar_type() == at::kBFloat16 &&
                  k_cache.scalar_type() == at::kBFloat16,
              op, ": q and k_cache must be bfloat16");
  TORCH_CHECK(block_table.scalar_type() == at::kInt &&
                  token_to_req.scalar_type() == at::kInt &&
                  visible_blocks.scalar_type() == at::kInt &&
                  out.scalar_type() == at::kInt,
              op, ": index tensors must be int32");
  TORCH_CHECK(q.dim() == 3 && q.size(1) == kHeads, op, ": q must be [T,4,D]");
  TORCH_CHECK(k_cache.dim() == 4 && k_cache.size(2) == 1 &&
                  k_cache.size(3) == q.size(2),
              op, ": k_cache must be [nb,PS,1,D]");
  TORCH_CHECK(block_table.dim() == 2, op, ": block_table must be [R,W]");
  const int64_t T = q.size(0);
  TORCH_CHECK(token_to_req.dim() == 1 && token_to_req.size(0) == T &&
                  visible_blocks.dim() == 1 && visible_blocks.size(0) == T,
              op, ": token_to_req/visible_blocks must be [T]");
  TORCH_CHECK(topk >= 1 && topk <= 8192, op, ": topk out of range");
  TORCH_CHECK(out.dim() == 2 && out.size(0) == T && out.size(1) == topk, op,
              ": out must be [T,topk]");
  CHECK_LAST_DIM_CONTIGUOUS(q);
  CHECK_LAST_DIM_CONTIGUOUS(k_cache);
  TORCH_CHECK(out.stride(1) == 1 || topk == 1, op,
              ": out inner stride must be 1");
  TORCH_CHECK(q.size(2) % 32 == 0 && q.size(2) <= 256, op,
              ": head_dim must be a multiple of 32, at most 256");
  if (T == 0) return;

  Args a;
  a.q = q.const_data_ptr<at::BFloat16>();
  a.q_s0 = q.stride(0);
  a.q_s1 = q.stride(1);
  a.D = q.size(2);
  a.kc = k_cache.const_data_ptr<at::BFloat16>();
  a.kc_s0 = k_cache.stride(0);
  a.kc_s1 = k_cache.stride(1);
  a.nb = k_cache.size(0);
  a.PS = k_cache.size(1);
  TORCH_CHECK(a.PS >= 1, op, ": empty pages");
  a.bt = block_table.const_data_ptr<int32_t>();
  a.bt_s0 = block_table.stride(0);
  a.bt_s1 = block_table.stride(1);
  a.R = block_table.size(0);
  a.W = block_table.size(1);
  a.t2r = token_to_req.const_data_ptr<int32_t>();
  a.vis = visible_blocks.const_data_ptr<int32_t>();
  a.topk = topk;
  a.out = out.mutable_data_ptr<int32_t>();
  a.out_s0 = out.stride(0);
  a.amx = a.D == 128;
  TORCH_CHECK(a.R >= 1 || T == 0, op, ": block_table has no requests");

  int64_t Lmax = 0;
  for (int64_t i = 0; i < T; ++i) Lmax = std::max<int64_t>(Lmax, row_len(a, i));

  const int64_t nthreads = at::get_num_threads();
  int64_t work = 0;  // total keys to score
  for (int64_t i = 0; i < T; ++i)
    work += std::max<int64_t>(row_len(a, i) > topk ? row_len(a, i) : 0, 0);

  auto do_row_local = [&](int64_t row) {
    const int64_t L = row_len(a, row);
    int32_t* o = a.out + row * a.out_s0;
    if (L <= topk) {
      select_row(a, nullptr, L, o);
      return;
    }
    float* s = scratch_f32(static_cast<size_t>(L) + 16, 0);
    score_range(a, row, 0, L, s);
    select_row_dispatch(a, s, L, o);
  };

  constexpr int64_t kSerialKeys =
      6144;  // below this, fork/join costs more than it saves
  if (nthreads <= 1 || work < kSerialKeys) {
    for (int64_t row = 0; row < T; ++row) do_row_local(row);
    return;
  }

  const bool split =
      T < nthreads && T <= 512 && Lmax > topk &&
      T * Lmax * static_cast<int64_t>(sizeof(float)) <= (int64_t{64} << 20);
  if (!split) {
    // rows, dynamic blocks of rows via an atomic cursor (row cost varies with
    // L)
    if (a.amx && T >= kTile) {
      const int64_t nblk = (T + kTile - 1) / kTile;
      int64_t cursor = 0;
      at::parallel_for(0, nthreads, 1, [&](int64_t, int64_t) {
        bool cfg = false;
        for (;;) {
          const int64_t bi = __atomic_fetch_add(&cursor, 1, __ATOMIC_RELAXED);
          if (bi >= nblk) break;
          const int64_t b = bi * kTile, e = std::min<int64_t>(T, b + kTile);
          if (amx_tile_eligible(a, b, T)) {
            if (!cfg) {
              amx_config();
              cfg = true;
            }
            amx_row_tile(a, b);
          } else {
            for (int64_t row = b; row < e; ++row) do_row_local(row);
          }
        }
        if (cfg) _tile_release();
      });
      return;
    }
    const int64_t blk =
        std::max<int64_t>(1, std::min<int64_t>(8, T / (nthreads * 4)));
    int64_t cursor = 0;
    at::parallel_for(0, nthreads, 1, [&](int64_t, int64_t) {
      for (;;) {
        const int64_t b = __atomic_fetch_add(&cursor, blk, __ATOMIC_RELAXED);
        if (b >= T) break;
        const int64_t e = std::min<int64_t>(T, b + blk);
        for (int64_t row = b; row < e; ++row) do_row_local(row);
      }
    });
    return;
  }

  // Few rows: (row, chunk) items into a shared score buffer; the thread that
  // completes a row's last chunk selects it. One parallel region, scratch (no
  // allocation).
  const int64_t per_row_items =
      std::max<int64_t>(1, (2 * nthreads + T - 1) / T);
  const int64_t chunk = std::max<int64_t>(
      kMinChunk, ((Lmax + per_row_items - 1) / per_row_items + 15) / 16 * 16);
  float* sb = scratch_f32(static_cast<size_t>(T * Lmax) + 16, 5);
  int32_t nchunks[512];
  int32_t done[512];
  int64_t total_items = 0;
  int64_t first_item[513];
  for (int64_t row = 0; row < T; ++row) {
    const int64_t L = row_len(a, row);
    done[row] = 0;
    nchunks[row] =
        L <= topk ? 0 : static_cast<int32_t>((L + chunk - 1) / chunk);
    first_item[row] = total_items;
    total_items += nchunks[row];
    if (L <= topk) select_row(a, nullptr, L, a.out + row * a.out_s0);
  }
  first_item[T] = total_items;
  int64_t cursor = 0;
  at::parallel_for(0, nthreads, 1, [&](int64_t, int64_t) {
    for (;;) {
      const int64_t w = __atomic_fetch_add(&cursor, 1, __ATOMIC_RELAXED);
      if (w >= total_items) break;
      int64_t row = 0;
      while (first_item[row + 1] <= w) ++row;
      const int64_t c = w - first_item[row];
      const int64_t L = row_len(a, row);
      const int64_t j0 = c * chunk, j1 = std::min<int64_t>(L, j0 + chunk);
      score_range(a, row, j0, j1, sb + row * Lmax + j0);
      if (__atomic_add_fetch(&done[row], 1, __ATOMIC_ACQ_REL) == nchunks[row])
        select_row_dispatch(a, sb + row * Lmax, L, a.out + row * a.out_s0);
    }
  });
}
