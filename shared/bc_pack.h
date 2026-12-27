// bc_pack.h: the BC4 / BC5 packing of the level-0 latent, shared by the encoder, the viewer and bc_check.
//
// A BC4 block is 8 bytes covering 4x4 texels of ONE channel: two 8-bit endpoints red_0, red_1, then sixteen 3-bit
// selectors packed LSB-first (texel 0 in the lowest bits), row-major. The selector indexes an eight-value palette
// which the decoder evaluates from the endpoints:
//
//     red_0 >  red_1   p = [r0, r1, (6 r0 + r1) / 7, (5 r0 + 2 r1) / 7, ... , (r0 + 6 r1) / 7]
//     red_0 <= red_1   p = [r0, r1, (4 r0 + r1) / 5, (3 r0 + 2 r1) / 5, (2 r0 + 3 r1) / 5, (r0 + 4 r1) / 5, 0, 255]
//
// A BC5 block is 16 bytes: two BC4 blocks, the first the red channel and the second the green.
//
// THE PALETTE IS THE STANDARD ONE, k / 7. That is what the Direct3D functional specification defines, what a software
// decoder computes and what every vendor's hardware is required to return. (Some hardware evaluates the interior of
// the eight-value palette with six-bit weights, n / 64, which lands within half a byte of k / 7; fitting against that
// instead would be a vendor-specific mode, and the asset must be right everywhere, so it is not what this file does.)
//
// WHY 1-3 BITS ARE LOSSLESS. A level-0 texel byte holds its quantisation index k with the index's bits replicated over
// the byte, so the exact value of index k is k / (2^bits - 1) of full scale. With the endpoints 255 and 0 the
// eight-value palette IS the 3-bit grid: (8 - i) * 255 / 7 for i = 1..7 together with 255 gives 255, 219, 182, 146,
// 109, 73, 36, 0, which is k * 255 / 7 for k = 7..0. So a 3-bit plane packs by relabelling k as a selector and nothing
// is lost. Two bits use the six-value mode, whose palette carries 0, 85, 170 and 255 = k * 255 / 3, with the endpoints
// 85 and 170; one bit uses that mode's fixed 0 and 255.
//
// FOUR BITS AND MORE CANNOT BE EXACT: sixteen or more distinct values do not fit in one block's eight palette entries.
// The block's lowest and highest index values become the endpoints of the eight-value mode and each texel takes the
// nearest palette entry, which is what stb_dxt and most BC4 encoders do; the error is reported by the caller as a
// packing PSNR against the exact index values.
//
// The decode here is validated against iOrange's bcdec by bc_check.

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#if !defined(__CUDA_ARCH__) && defined(__AVX2__)
#include <immintrin.h>
#elif !defined(__CUDA_ARCH__) && defined(__SSE2__)
#include <emmintrin.h>
#endif

// HOW THE CHANNELS ARE SPREAD OVER FILES. BC5 is the widest block format that carries independent UNORM channels, so a
// level-0 plane of more than two channels needs two of them. The split is by channel count and nothing else:
//
//     1 channel    one BC4                 4 bits per texel
//     2 channels   one BC5                 8
//     3 channels   one BC5 + one BC4      12   (channels 0-1, then channel 2 alone)
//     4 channels   two BC5s               16
//
// Three channels used to be two BC5s with a padding fourth, which spent a quarter of the plane's bytes on a constant
// nobody reads; a BC4 second file holds exactly the one channel that is left, at 12 bits per texel instead of 16. The
// rule lives here because the encoder's writer, its pack and its refinement, the viewer, bc_check and the Python
// reader all have to agree on it.
inline int bc_level0_files(int channels)
{
    return channels <= 2 ? 1 : 2;
}

inline int bc_level0_file_channels(int channels, int file)
{
    return file == 0 ? (channels == 1 ? 1 : 2) : channels - 2;
}

// The palette in float, exactly as a decoder evaluates it from the two endpoints.
inline void bc4_palette(int r0, int r1, float p[8])
{
    p[0] = (float)r0;
    p[1] = (float)r1;
    if (r0 > r1)
    {
        for (int i = 2; i < 8; i++)
            p[i] = (float)((8 - i) * r0 + (i - 1) * r1) / 7.0f;
    }
    else
    {
        for (int i = 2; i < 6; i++)
            p[i] = (float)((6 - i) * r0 + (i - 1) * r1) / 5.0f;
        p[6] = 0.0f;
        p[7] = 255.0f;
    }
}

// The endpoints and the sixteen selectors into the block's eight bytes.
inline void bc4_pack(int r0, int r1, const int sel[16], uint8_t out[8])
{
    out[0] = (uint8_t)r0;
    out[1] = (uint8_t)r1;
    uint64_t bits = 0;
    for (int t = 0; t < 16; t++)
        bits |= (uint64_t)(sel[t] & 7) << (3 * t);
    for (int i = 0; i < 6; i++)
        out[2 + i] = (uint8_t)(bits >> (8 * i));
}

namespace bc_pack_detail
{
template <int Levels>
struct TargetLut
{
    float v[Levels + 1];
    constexpr TargetLut() : v{}
    {
        for (int k = 0; k <= Levels; k++)
            v[k] = (float)k * 255.0f / (float)Levels;
    }
};

struct Div7Lut
{
    float v[1786];
    constexpr Div7Lut() : v{}
    {
        for (int i = 0; i <= 1785; i++)
            v[i] = (float)i / 7.0f;
    }
};

inline constexpr TargetLut<31> kTargetLut5{};
inline constexpr TargetLut<63> kTargetLut6{};
inline constexpr TargetLut<127> kTargetLut7{};
inline constexpr Div7Lut kDiv7Lut{};

// Pack 8 selector bytes (each in 0..7) into 24 LSB-first bits in 6 bitwise ops.
inline uint64_t pack3_8_swar(uint64_t x)
{
    uint64_t t = (x | (x >> 5)) & 0x003F003F003F003FULL;
    t = (t | (t >> 10)) & 0x00000FFF00000FFFULL;
    return (t | (t >> 20)) & 0x00FFFFFFULL;
}

// Exact integer equivalent of std::lround(k * 255.0 / ((1 << bits) - 1)) for bits in 4..8,
// since levels = 2^bits - 1 is always odd (no exact half-integer quotients exist).
inline void ep_from_minmax(int bits, int kmin, int kmax, int& r0, int& r1)
{
    switch (bits)
    {
    case 8:
        r0 = kmax;
        r1 = kmin;
        return;
    case 4:
        r0 = kmax * 17;
        r1 = kmin * 17;
        return;
    case 5:
        r0 = (kmax * 255 + 15) / 31;
        r1 = (kmin * 255 + 15) / 31;
        return;
    case 6:
        r0 = (kmax * 255 + 31) / 63;
        r1 = (kmin * 255 + 31) / 63;
        return;
    default:
        r0 = (kmax * 255 + 63) / 127;
        r1 = (kmin * 255 + 63) / 127;
        return;
    }
}
}   // namespace bc_pack_detail

// One 4x4 block of one channel, row-major, the caller having clamped the edges: sixteen bytes each holding an index of
// `bits` bits with its bits replicated over the byte. Returns the squared error in byte units against the exact index
// values, which is zero at 1-3 bits by the relabelling above.
inline double bc4_encode_block(const uint8_t v[16], int bits, uint8_t out[8])
{
    if (bits <= 3)
    {
        int sel[16];
        int r0 = 0, r1 = 0;
        if (bits == 3)
        {
            // k / 7 of full scale is palette entry 8 - k for k = 1..6, entry 0 for k = 7 and entry 1 for k = 0.
            r0 = 255;
            r1 = 0;
            for (int t = 0; t < 16; t++)
            {
                const int k = v[t] >> 5;
                sel[t] = k == 7 ? 0 : (k == 0 ? 1 : 8 - k);
            }
        }
        else if (bits == 2)
        {
            // The six-value mode with the endpoints 85 and 170: its palette holds 85, 170, 102, 119, 136, 153, 0, 255,
            // of which 0, 85, 170 and 255 are the 2-bit grid k * 255 / 3.
            r0 = 85;
            r1 = 170;
            for (int t = 0; t < 16; t++)
            {
                const int k = v[t] >> 6;
                sel[t] = k == 0 ? 6 : (k == 1 ? 0 : (k == 2 ? 1 : 7));
            }
        }
        else
        {
            // One bit: the six-value mode's own fixed 0 and 255.
            r0 = 0;
            r1 = 255;
            for (int t = 0; t < 16; t++)
                sel[t] = (v[t] >> 7) ? 7 : 6;
        }
        bc4_pack(r0, r1, sel, out);
        return 0.0;
    }

    const int shift = 8 - bits;
#if !defined(__CUDA_ARCH__) && defined(__AVX2__)
    __m128i vb = _mm_loadu_si128((const __m128i*)v);
    if (shift > 0)
    {
        const uint8_t mask = (uint8_t)(0xFFu >> shift);
        vb = _mm_and_si128(_mm_srli_epi16(vb, shift), _mm_set1_epi8((char)mask));
    }
    __m128i mn = vb, mx = vb;
    mn = _mm_min_epu8(mn, _mm_srli_si128(mn, 8));
    mn = _mm_min_epu8(mn, _mm_srli_si128(mn, 4));
    mn = _mm_min_epu8(mn, _mm_srli_si128(mn, 2));
    mn = _mm_min_epu8(mn, _mm_srli_si128(mn, 1));
    mx = _mm_max_epu8(mx, _mm_srli_si128(mx, 8));
    mx = _mm_max_epu8(mx, _mm_srli_si128(mx, 4));
    mx = _mm_max_epu8(mx, _mm_srli_si128(mx, 2));
    mx = _mm_max_epu8(mx, _mm_srli_si128(mx, 1));
    int r0 = 0, r1 = 0;
    bc_pack_detail::ep_from_minmax(bits, _mm_cvtsi128_si32(mn) & 0xFF, _mm_cvtsi128_si32(mx) & 0xFF, r0, r1);
    if (r0 == r1)
    {
        const uint64_t block = (uint64_t)(uint8_t)r0 | ((uint64_t)(uint8_t)r1 << 8);
        std::memcpy(out, &block, 8);
        return 0.0;   // a flat block: palette entry 0 is the value itself
    }

    const int d = r0 - r1;
    const int b7 = 7 * r0;
    const __m256 vp[8] = {
        _mm256_set1_ps((float)r0),
        _mm256_set1_ps((float)r1),
        _mm256_set1_ps(bc_pack_detail::kDiv7Lut.v[b7 - d]),
        _mm256_set1_ps(bc_pack_detail::kDiv7Lut.v[b7 - 2 * d]),
        _mm256_set1_ps(bc_pack_detail::kDiv7Lut.v[b7 - 3 * d]),
        _mm256_set1_ps(bc_pack_detail::kDiv7Lut.v[b7 - 4 * d]),
        _mm256_set1_ps(bc_pack_detail::kDiv7Lut.v[b7 - 5 * d]),
        _mm256_set1_ps(bc_pack_detail::kDiv7Lut.v[b7 - 6 * d]),
    };

    __m256 vt0, vt1;
    if (bits == 8)
    {
        vt0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(vb));
        vt1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(vb, 8)));
    }
    else if (bits == 4)
    {
        const __m256 s17 = _mm256_set1_ps(17.0f);
        vt0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(vb)), s17);
        vt1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(vb, 8))), s17);
    }
    else
    {
        const float* lut =
            (bits == 5) ? bc_pack_detail::kTargetLut5.v
                        : ((bits == 6) ? bc_pack_detail::kTargetLut6.v : bc_pack_detail::kTargetLut7.v);
        vt0 = _mm256_i32gather_ps(lut, _mm256_cvtepu8_epi32(vb), 4);
        vt1 = _mm256_i32gather_ps(lut, _mm256_cvtepu8_epi32(_mm_srli_si128(vb, 8)), 4);
    }

    const __m256 absmask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    __m256 bd0 = _mm256_and_ps(_mm256_sub_ps(vp[0], vt0), absmask);
    __m256 bd1 = _mm256_and_ps(_mm256_sub_ps(vp[0], vt1), absmask);
    __m256 bs0 = _mm256_setzero_ps();
    __m256 bs1 = _mm256_setzero_ps();
    for (int i = 1; i < 8; i++)
    {
        const __m256 vi = _mm256_castsi256_ps(_mm256_set1_epi32(i));
        const __m256 d0 = _mm256_and_ps(_mm256_sub_ps(vp[i], vt0), absmask);
        const __m256 d1 = _mm256_and_ps(_mm256_sub_ps(vp[i], vt1), absmask);
        const __m256 m0 = _mm256_cmp_ps(d0, bd0, _CMP_LT_OQ);
        const __m256 m1 = _mm256_cmp_ps(d1, bd1, _CMP_LT_OQ);
        bd0 = _mm256_min_ps(d0, bd0);
        bd1 = _mm256_min_ps(d1, bd1);
        bs0 = _mm256_blendv_ps(bs0, vi, m0);
        bs1 = _mm256_blendv_ps(bs1, vi, m1);
    }

    const __m128i s0_lo = _mm256_castsi256_si128(_mm256_castps_si256(bs0));
    const __m128i s0_hi = _mm256_extracti128_si256(_mm256_castps_si256(bs0), 1);
    const __m128i s1_lo = _mm256_castsi256_si128(_mm256_castps_si256(bs1));
    const __m128i s1_hi = _mm256_extracti128_si256(_mm256_castps_si256(bs1), 1);
    const __m128i s8 = _mm_packus_epi16(_mm_packs_epi32(s0_lo, s0_hi), _mm_packs_epi32(s1_lo, s1_hi));
    const uint64_t lo24 = bc_pack_detail::pack3_8_swar((uint64_t)_mm_cvtsi128_si64(s8));
    const uint64_t hi24 = bc_pack_detail::pack3_8_swar((uint64_t)_mm_cvtsi128_si64(_mm_srli_si128(s8, 8)));
    const uint64_t block = (uint64_t)(uint8_t)r0 | ((uint64_t)(uint8_t)r1 << 8) | (lo24 << 16) | (hi24 << 40);
    std::memcpy(out, &block, 8);

    double err = 0.0;
    alignas(32) double sq[4];
    __m256d dlo = _mm256_cvtps_pd(_mm256_castps256_ps128(bd0));
    _mm256_store_pd(sq, _mm256_mul_pd(dlo, dlo));
    err += sq[0];
    err += sq[1];
    err += sq[2];
    err += sq[3];
    __m256d dhi = _mm256_cvtps_pd(_mm256_extractf128_ps(bd0, 1));
    _mm256_store_pd(sq, _mm256_mul_pd(dhi, dhi));
    err += sq[0];
    err += sq[1];
    err += sq[2];
    err += sq[3];
    dlo = _mm256_cvtps_pd(_mm256_castps256_ps128(bd1));
    _mm256_store_pd(sq, _mm256_mul_pd(dlo, dlo));
    err += sq[0];
    err += sq[1];
    err += sq[2];
    err += sq[3];
    dhi = _mm256_cvtps_pd(_mm256_extractf128_ps(bd1, 1));
    _mm256_store_pd(sq, _mm256_mul_pd(dhi, dhi));
    err += sq[0];
    err += sq[1];
    err += sq[2];
    err += sq[3];
    return err;
#elif !defined(__CUDA_ARCH__) && defined(__SSE2__)
    __m128i vb = _mm_loadu_si128((const __m128i*)v);
    if (shift > 0)
    {
        const uint8_t mask = (uint8_t)(0xFFu >> shift);
        vb = _mm_and_si128(_mm_srli_epi16(vb, shift), _mm_set1_epi8((char)mask));
    }
    __m128i mn = vb, mx = vb;
    mn = _mm_min_epu8(mn, _mm_srli_si128(mn, 8));
    mn = _mm_min_epu8(mn, _mm_srli_si128(mn, 4));
    mn = _mm_min_epu8(mn, _mm_srli_si128(mn, 2));
    mn = _mm_min_epu8(mn, _mm_srli_si128(mn, 1));
    mx = _mm_max_epu8(mx, _mm_srli_si128(mx, 8));
    mx = _mm_max_epu8(mx, _mm_srli_si128(mx, 4));
    mx = _mm_max_epu8(mx, _mm_srli_si128(mx, 2));
    mx = _mm_max_epu8(mx, _mm_srli_si128(mx, 1));
    int r0 = 0, r1 = 0;
    bc_pack_detail::ep_from_minmax(bits, _mm_cvtsi128_si32(mn) & 0xFF, _mm_cvtsi128_si32(mx) & 0xFF, r0, r1);
    if (r0 == r1)
    {
        const uint64_t block = (uint64_t)(uint8_t)r0 | ((uint64_t)(uint8_t)r1 << 8);
        std::memcpy(out, &block, 8);
        return 0.0;   // a flat block: palette entry 0 is the value itself
    }

    const int d = r0 - r1;
    const int b7 = 7 * r0;
    const __m128 vp[8] = {
        _mm_set1_ps((float)r0),
        _mm_set1_ps((float)r1),
        _mm_set1_ps(bc_pack_detail::kDiv7Lut.v[b7 - d]),
        _mm_set1_ps(bc_pack_detail::kDiv7Lut.v[b7 - 2 * d]),
        _mm_set1_ps(bc_pack_detail::kDiv7Lut.v[b7 - 3 * d]),
        _mm_set1_ps(bc_pack_detail::kDiv7Lut.v[b7 - 4 * d]),
        _mm_set1_ps(bc_pack_detail::kDiv7Lut.v[b7 - 5 * d]),
        _mm_set1_ps(bc_pack_detail::kDiv7Lut.v[b7 - 6 * d]),
    };

    __m128 vt0, vt1, vt2, vt3;
    if (bits == 8 || bits == 4)
    {
        const __m128i z = _mm_setzero_si128();
        const __m128i lo16 = _mm_unpacklo_epi8(vb, z);
        const __m128i hi16 = _mm_unpackhi_epi8(vb, z);
        vt0 = _mm_cvtepi32_ps(_mm_unpacklo_epi16(lo16, z));
        vt1 = _mm_cvtepi32_ps(_mm_unpackhi_epi16(lo16, z));
        vt2 = _mm_cvtepi32_ps(_mm_unpacklo_epi16(hi16, z));
        vt3 = _mm_cvtepi32_ps(_mm_unpackhi_epi16(hi16, z));
        if (bits == 4)
        {
            const __m128 s17 = _mm_set1_ps(17.0f);
            vt0 = _mm_mul_ps(vt0, s17);
            vt1 = _mm_mul_ps(vt1, s17);
            vt2 = _mm_mul_ps(vt2, s17);
            vt3 = _mm_mul_ps(vt3, s17);
        }
    }
    else
    {
        alignas(16) uint8_t ks[16];
        _mm_store_si128((__m128i*)ks, vb);
        const float* lut =
            (bits == 5) ? bc_pack_detail::kTargetLut5.v
                        : ((bits == 6) ? bc_pack_detail::kTargetLut6.v : bc_pack_detail::kTargetLut7.v);
        vt0 = _mm_setr_ps(lut[ks[0]], lut[ks[1]], lut[ks[2]], lut[ks[3]]);
        vt1 = _mm_setr_ps(lut[ks[4]], lut[ks[5]], lut[ks[6]], lut[ks[7]]);
        vt2 = _mm_setr_ps(lut[ks[8]], lut[ks[9]], lut[ks[10]], lut[ks[11]]);
        vt3 = _mm_setr_ps(lut[ks[12]], lut[ks[13]], lut[ks[14]], lut[ks[15]]);
    }

    const __m128 absmask = _mm_castsi128_ps(_mm_set1_epi32(0x7FFFFFFF));
    __m128 bd0 = _mm_and_ps(_mm_sub_ps(vp[0], vt0), absmask);
    __m128 bd1 = _mm_and_ps(_mm_sub_ps(vp[0], vt1), absmask);
    __m128 bd2 = _mm_and_ps(_mm_sub_ps(vp[0], vt2), absmask);
    __m128 bd3 = _mm_and_ps(_mm_sub_ps(vp[0], vt3), absmask);
    __m128i bs0 = _mm_setzero_si128();
    __m128i bs1 = _mm_setzero_si128();
    __m128i bs2 = _mm_setzero_si128();
    __m128i bs3 = _mm_setzero_si128();
    for (int i = 1; i < 8; i++)
    {
        const __m128i vi = _mm_set1_epi32(i);
        const __m128 d0 = _mm_and_ps(_mm_sub_ps(vp[i], vt0), absmask);
        const __m128 d1 = _mm_and_ps(_mm_sub_ps(vp[i], vt1), absmask);
        const __m128 d2 = _mm_and_ps(_mm_sub_ps(vp[i], vt2), absmask);
        const __m128 d3 = _mm_and_ps(_mm_sub_ps(vp[i], vt3), absmask);
        const __m128i m0 = _mm_castps_si128(_mm_cmplt_ps(d0, bd0));
        const __m128i m1 = _mm_castps_si128(_mm_cmplt_ps(d1, bd1));
        const __m128i m2 = _mm_castps_si128(_mm_cmplt_ps(d2, bd2));
        const __m128i m3 = _mm_castps_si128(_mm_cmplt_ps(d3, bd3));
        bd0 = _mm_min_ps(d0, bd0);
        bd1 = _mm_min_ps(d1, bd1);
        bd2 = _mm_min_ps(d2, bd2);
        bd3 = _mm_min_ps(d3, bd3);
        bs0 = _mm_or_si128(_mm_and_si128(m0, vi), _mm_andnot_si128(m0, bs0));
        bs1 = _mm_or_si128(_mm_and_si128(m1, vi), _mm_andnot_si128(m1, bs1));
        bs2 = _mm_or_si128(_mm_and_si128(m2, vi), _mm_andnot_si128(m2, bs2));
        bs3 = _mm_or_si128(_mm_and_si128(m3, vi), _mm_andnot_si128(m3, bs3));
    }

    const __m128i s8 = _mm_packus_epi16(_mm_packs_epi32(bs0, bs1), _mm_packs_epi32(bs2, bs3));
    const uint64_t lo24 = bc_pack_detail::pack3_8_swar((uint64_t)_mm_cvtsi128_si64(s8));
    const uint64_t hi24 = bc_pack_detail::pack3_8_swar((uint64_t)_mm_cvtsi128_si64(_mm_srli_si128(s8, 8)));
    const uint64_t block = (uint64_t)(uint8_t)r0 | ((uint64_t)(uint8_t)r1 << 8) | (lo24 << 16) | (hi24 << 40);
    std::memcpy(out, &block, 8);

    double err = 0.0;
    const __m128 bds[4] = { bd0, bd1, bd2, bd3 };
    for (int g = 0; g < 4; g++)
    {
        const __m128d lo = _mm_cvtps_pd(bds[g]);
        const __m128d sqlo = _mm_mul_pd(lo, lo);
        err += _mm_cvtsd_f64(sqlo);
        err += _mm_cvtsd_f64(_mm_unpackhi_pd(sqlo, sqlo));
        const __m128d hi = _mm_cvtps_pd(_mm_movehl_ps(bds[g], bds[g]));
        const __m128d sqhi = _mm_mul_pd(hi, hi);
        err += _mm_cvtsd_f64(sqhi);
        err += _mm_cvtsd_f64(_mm_unpackhi_pd(sqhi, sqhi));
    }
    return err;
#else
    uint8_t ks[16];
    int kmin = v[0] >> shift, kmax = kmin;
    ks[0] = (uint8_t)kmin;
    for (int t = 1; t < 16; t++)
    {
        const int k = v[t] >> shift;
        ks[t] = (uint8_t)k;
        kmin = std::min(kmin, k);
        kmax = std::max(kmax, k);
    }
    int r0 = 0, r1 = 0;
    bc_pack_detail::ep_from_minmax(bits, kmin, kmax, r0, r1);
    if (r0 == r1)
    {
        out[0] = (uint8_t)r0;
        out[1] = (uint8_t)r1;
        for (int i = 2; i < 8; i++)
            out[i] = 0;
        return 0.0;   // a flat block: palette entry 0 is the value itself
    }
    const int d = r0 - r1;
    const int b7 = 7 * r0;
    const float p[8] = {
        (float)r0,
        (float)r1,
        bc_pack_detail::kDiv7Lut.v[b7 - d],
        bc_pack_detail::kDiv7Lut.v[b7 - 2 * d],
        bc_pack_detail::kDiv7Lut.v[b7 - 3 * d],
        bc_pack_detail::kDiv7Lut.v[b7 - 4 * d],
        bc_pack_detail::kDiv7Lut.v[b7 - 5 * d],
        bc_pack_detail::kDiv7Lut.v[b7 - 6 * d],
    };
    const float* lut =
        (bits == 5) ? bc_pack_detail::kTargetLut5.v
                    : ((bits == 6) ? bc_pack_detail::kTargetLut6.v : bc_pack_detail::kTargetLut7.v);
    int sel[16];
    double err = 0.0;
    for (int t = 0; t < 16; t++)
    {
        const float target =
            (bits == 8) ? (float)ks[t] : ((bits == 4) ? (float)(ks[t] * 17) : lut[ks[t]]);
        int best = 0;
        float best_d = std::fabs(p[0] - target);
        for (int i = 1; i < 8; i++)
        {
            const float dist = std::fabs(p[i] - target);
            if (dist < best_d)
            {
                best_d = dist;
                best = i;
            }
        }
        sel[t] = best;
        err += (double)best_d * (double)best_d;
    }
    bc4_pack(r0, r1, sel, out);
    return err;
#endif
}

// The decode of one BC4 block into sixteen float values, the palette evaluated as a decoder evaluates it.
inline void bc4_decode_block(const uint8_t blk[8], float v[16])
{
    float p[8];
    bc4_palette(blk[0], blk[1], p);
    uint64_t bits = 0;
    for (int i = 0; i < 6; i++)
        bits |= (uint64_t)blk[2 + i] << (8 * i);
    for (int t = 0; t < 16; t++)
        v[t] = p[(bits >> (3 * t)) & 7];
}

// One level of W x H texels held as `stored_C` interleaved bytes per texel: the channels c0 .. c0 + nc - 1 (nc = 1 gives
// BC4, nc = 2 gives BC5) at bits[c] per channel, into block rows of (W + 3) / 4 blocks with 8 or 16 bytes each. The
// squared error and the texel count accumulate over the texels that are inside the level AND inside the `used` channels
// of the layout, so neither a partial edge block's padding nor the padding fourth channel of a three-channel level 0
// weighs into the caller's packing PSNR - the fourth channel is a flat block of 255s and would otherwise report a
// quarter of the plane as perfect.
inline std::vector<uint8_t> bc_pack_level(const uint8_t* src, int W, int H, int stored_C, int c0, int nc,
                                          const int* bits, int used, double& se, size_t& n)
{
    const int bx = (W + 3) / 4, by = (H + 3) / 4, bpb = nc == 1 ? 8 : 16;
    std::vector<uint8_t> out((size_t)bx * by * bpb);
    for (int y = 0; y < by; y++)
        for (int x = 0; x < bx; x++)
            for (int c = 0; c < nc; c++)
            {
                uint8_t v[16];
                for (int t = 0; t < 16; t++)
                {
                    const int px = std::min(W - 1, x * 4 + t % 4), py = std::min(H - 1, y * 4 + t / 4);
                    v[t] = src[((size_t)py * W + px) * stored_C + c0 + c];
                }
                uint8_t* blk = &out[((size_t)y * bx + x) * bpb + c * 8];
                const double e = bc4_encode_block(v, bits[c0 + c], blk);
                int inside = 0;
                for (int t = 0; t < 16; t++)
                    if (x * 4 + t % 4 < W && y * 4 + t / 4 < H)
                        inside++;
                if (c0 + c < used)
                {
                    se += e * inside / 16.0;
                    n += (size_t)inside;
                }
            }
    return out;
}
