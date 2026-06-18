/**
 * This code is released under a BSD License.
 *
 * riscv128.h -- a small, self-contained scalar implementation of the handful
 * of 128-bit Intel SSE2/SSSE3/SSE4.1 intrinsics that simdcomp actually uses.
 *
 * This is intentionally conservative: it provides source compatibility for the
 * existing 128-bit kernels on RISC-V, but it does not claim RVV acceleration.
 * The wider AVX2/AVX-512 code paths remain x86-only.
 */
#ifndef SIMDCOMP_RISCV128_H_
#define SIMDCOMP_RISCV128_H_

#include <stdint.h>
#include <string.h>

#if defined(__GNUC__) || defined(__clang__)
#define SIMDCOMP_RISCV_INLINE __inline__ __attribute__((always_inline))
#else
#define SIMDCOMP_RISCV_INLINE inline
#endif

typedef union {
  uint32_t u32[4];
  int32_t s32[4];
  uint8_t u8[16];
  float f32[4];
} __m128i;

typedef __m128i __m128;

static SIMDCOMP_RISCV_INLINE __m128i _mm_loadu_si128(const __m128i *p) {
  __m128i out;
  memcpy(&out, p, sizeof(out));
  return out;
}

static SIMDCOMP_RISCV_INLINE __m128i _mm_load_si128(const __m128i *p) {
  return _mm_loadu_si128(p);
}

static SIMDCOMP_RISCV_INLINE void _mm_storeu_si128(__m128i *p, __m128i a) {
  memcpy(p, &a, sizeof(a));
}

static SIMDCOMP_RISCV_INLINE void _mm_store_si128(__m128i *p, __m128i a) {
  _mm_storeu_si128(p, a);
}

static SIMDCOMP_RISCV_INLINE __m128i _mm_setzero_si128(void) {
  __m128i out;
  memset(&out, 0, sizeof(out));
  return out;
}

static SIMDCOMP_RISCV_INLINE __m128i _mm_set1_epi32(int v) {
  __m128i out;
  out.s32[0] = v;
  out.s32[1] = v;
  out.s32[2] = v;
  out.s32[3] = v;
  return out;
}

static SIMDCOMP_RISCV_INLINE __m128i _mm_setr_epi32(int e0, int e1, int e2,
                                                    int e3) {
  __m128i out;
  out.s32[0] = e0;
  out.s32[1] = e1;
  out.s32[2] = e2;
  out.s32[3] = e3;
  return out;
}

static SIMDCOMP_RISCV_INLINE __m128i _mm_and_si128(__m128i a, __m128i b) {
  __m128i out;
  out.u32[0] = a.u32[0] & b.u32[0];
  out.u32[1] = a.u32[1] & b.u32[1];
  out.u32[2] = a.u32[2] & b.u32[2];
  out.u32[3] = a.u32[3] & b.u32[3];
  return out;
}

static SIMDCOMP_RISCV_INLINE __m128i _mm_or_si128(__m128i a, __m128i b) {
  __m128i out;
  out.u32[0] = a.u32[0] | b.u32[0];
  out.u32[1] = a.u32[1] | b.u32[1];
  out.u32[2] = a.u32[2] | b.u32[2];
  out.u32[3] = a.u32[3] | b.u32[3];
  return out;
}

static SIMDCOMP_RISCV_INLINE __m128i _mm_add_epi32(__m128i a, __m128i b) {
  __m128i out;
  out.s32[0] = a.s32[0] + b.s32[0];
  out.s32[1] = a.s32[1] + b.s32[1];
  out.s32[2] = a.s32[2] + b.s32[2];
  out.s32[3] = a.s32[3] + b.s32[3];
  return out;
}

static SIMDCOMP_RISCV_INLINE __m128i _mm_sub_epi32(__m128i a, __m128i b) {
  __m128i out;
  out.s32[0] = a.s32[0] - b.s32[0];
  out.s32[1] = a.s32[1] - b.s32[1];
  out.s32[2] = a.s32[2] - b.s32[2];
  out.s32[3] = a.s32[3] - b.s32[3];
  return out;
}

static SIMDCOMP_RISCV_INLINE __m128i _mm_min_epu32(__m128i a, __m128i b) {
  __m128i out;
  out.u32[0] = (a.u32[0] < b.u32[0]) ? a.u32[0] : b.u32[0];
  out.u32[1] = (a.u32[1] < b.u32[1]) ? a.u32[1] : b.u32[1];
  out.u32[2] = (a.u32[2] < b.u32[2]) ? a.u32[2] : b.u32[2];
  out.u32[3] = (a.u32[3] < b.u32[3]) ? a.u32[3] : b.u32[3];
  return out;
}

static SIMDCOMP_RISCV_INLINE __m128i _mm_max_epu32(__m128i a, __m128i b) {
  __m128i out;
  out.u32[0] = (a.u32[0] > b.u32[0]) ? a.u32[0] : b.u32[0];
  out.u32[1] = (a.u32[1] > b.u32[1]) ? a.u32[1] : b.u32[1];
  out.u32[2] = (a.u32[2] > b.u32[2]) ? a.u32[2] : b.u32[2];
  out.u32[3] = (a.u32[3] > b.u32[3]) ? a.u32[3] : b.u32[3];
  return out;
}

static SIMDCOMP_RISCV_INLINE __m128i _mm_slli_epi32(__m128i a, int count) {
  __m128i out;
  if (count >= 32) {
    return _mm_setzero_si128();
  }
  out.u32[0] = a.u32[0] << count;
  out.u32[1] = a.u32[1] << count;
  out.u32[2] = a.u32[2] << count;
  out.u32[3] = a.u32[3] << count;
  return out;
}

static SIMDCOMP_RISCV_INLINE __m128i _mm_srli_epi32(__m128i a, int count) {
  __m128i out;
  if (count >= 32) {
    return _mm_setzero_si128();
  }
  out.u32[0] = a.u32[0] >> count;
  out.u32[1] = a.u32[1] >> count;
  out.u32[2] = a.u32[2] >> count;
  out.u32[3] = a.u32[3] >> count;
  return out;
}

static SIMDCOMP_RISCV_INLINE __m128i _mm_cmplt_epi32(__m128i a, __m128i b) {
  __m128i out;
  out.u32[0] = (a.s32[0] < b.s32[0]) ? 0xFFFFFFFFU : 0U;
  out.u32[1] = (a.s32[1] < b.s32[1]) ? 0xFFFFFFFFU : 0U;
  out.u32[2] = (a.s32[2] < b.s32[2]) ? 0xFFFFFFFFU : 0U;
  out.u32[3] = (a.s32[3] < b.s32[3]) ? 0xFFFFFFFFU : 0U;
  return out;
}

static SIMDCOMP_RISCV_INLINE int _mm_cvtsi128_si32(__m128i a) {
  return a.s32[0];
}

#define _mm_extract_epi32(a, imm) ((a).s32[(imm) & 3])

#define _mm_shuffle_epi32(a, imm)                                              \
  _mm_setr_epi32((a).s32[(imm) & 3], (a).s32[((imm) >> 2) & 3],               \
                 (a).s32[((imm) >> 4) & 3], (a).s32[((imm) >> 6) & 3])

static SIMDCOMP_RISCV_INLINE __m128i simdcomp_riscv_alignr_epi8(__m128i a,
                                                                __m128i b,
                                                                int count) {
  __m128i out;
  int i;
  if (count >= 32) {
    return _mm_setzero_si128();
  }
  for (i = 0; i < 16; ++i) {
    int src = count + i;
    if (src < 16) {
      out.u8[i] = b.u8[src];
    } else {
      out.u8[i] = a.u8[src - 16];
    }
  }
  return out;
}

static SIMDCOMP_RISCV_INLINE __m128i simdcomp_riscv_srli_si128(__m128i a,
                                                               int count) {
  __m128i out;
  int i;
  if (count >= 16) {
    return _mm_setzero_si128();
  }
  for (i = 0; i < 16; ++i) {
    int src = i + count;
    out.u8[i] = (src < 16) ? a.u8[src] : 0;
  }
  return out;
}

static SIMDCOMP_RISCV_INLINE __m128i simdcomp_riscv_slli_si128(__m128i a,
                                                               int count) {
  __m128i out;
  int i;
  if (count >= 16) {
    return _mm_setzero_si128();
  }
  for (i = 0; i < 16; ++i) {
    int src = i - count;
    out.u8[i] = (src >= 0) ? a.u8[src] : 0;
  }
  return out;
}

#define _mm_alignr_epi8(a, b, imm)                                             \
  simdcomp_riscv_alignr_epi8((a), (b), (imm))

#define _mm_srli_si128(a, imm) simdcomp_riscv_srli_si128((a), (imm))

#define _mm_slli_si128(a, imm) simdcomp_riscv_slli_si128((a), (imm))

static SIMDCOMP_RISCV_INLINE __m128i _mm_shuffle_epi8(__m128i a, __m128i mask) {
  __m128i out;
  int i;
  for (i = 0; i < 16; ++i) {
    uint8_t control = mask.u8[i];
    if (control & 0x80U) {
      out.u8[i] = 0;
    } else {
      out.u8[i] = a.u8[control & 0x0FU];
    }
  }
  return out;
}

#define _mm_castsi128_ps(a) (a)

static SIMDCOMP_RISCV_INLINE int _mm_movemask_ps(__m128 a) {
  int mask = 0;
  if (a.u32[0] & 0x80000000U) {
    mask |= 1;
  }
  if (a.u32[1] & 0x80000000U) {
    mask |= 2;
  }
  if (a.u32[2] & 0x80000000U) {
    mask |= 4;
  }
  if (a.u32[3] & 0x80000000U) {
    mask |= 8;
  }
  return mask;
}

#endif /* SIMDCOMP_RISCV128_H_ */
