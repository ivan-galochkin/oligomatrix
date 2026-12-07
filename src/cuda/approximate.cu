#include "energy.h"

namespace {
constexpr int max_length = 60;
constexpr int profile_size = max_length + 1;
constexpr int gap_limit = 6;
constexpr int unreachable = 1000000;

__device__ int pair_type(int first, int second) {
    // Three-bit pair types for partners A, C, G and T. Zero marks padding.
    constexpr int row[] = {0, 5 << 9, 1 << 6, (2 << 3) | (3 << 9), 6 | (4 << 6)};
    return second ? (row[first] >> (3 * (second - 1))) & 7 : 0;
}
}

// One block per strand. Find nested unbranched structures with bounded gaps,
// then the cheapest arrangement of up to two disjoint structures on each tail.
// Each output row contains a prefix and a suffix profile in centi-kcal/mol.
extern "C" __global__ void strand_profiles(const unsigned char *tokens, const int *params,
                                          int *profiles, int width) {
    int strand = blockIdx.x;
    int i = threadIdx.x;
    __shared__ unsigned char seq[profile_size];
    __shared__ int closed[max_length][max_length];
    __shared__ int prefix[profile_size], suffix[profile_size];
    __shared__ int by_right[profile_size], by_left[profile_size];
    if (i <= max_length)
        seq[i] = i < width ? tokens[strand * width + i] : 0;
    __syncthreads();
    Energy e{params};
    for (int span = 4; span < width; ++span) {
        int j = i + span;
        if (j < width) {
            int type = pair_type(seq[i], seq[j]);
            int best = unreachable;
            if (type) {
                best = e.hairpin(type, seq + i, span + 1);
                for (int u = 0; u <= gap_limit && u + 6 <= span; ++u) {
                    for (int a = 0; a <= u; ++a) {
                        int k = i + 1 + a, l = j - 1 - (u - a);
                        int child = closed[k][l];
                        if (child >= unreachable) continue;
                        int reverse = pair_type(seq[l], seq[k]);
                        int edge = e.internal(a, u - a, type, reverse, seq[i+1], seq[j-1], seq[k-1], seq[l+1]);
                        best = min(best, child + edge);
                    }
                }
            }
            closed[i][j] = best;
        }
        __syncthreads();
    }

    // Preserve each stem's flanking bases when evaluating exterior-loop energy.
    for (int j = i + 4; j < width; ++j) {
        int &v = closed[i][j];
        if (v < unreachable)
            v += e.exterior(pair_type(seq[i], seq[j]), i ? seq[i-1] : 0, seq[j+1]);
    }
    __syncthreads();
    if (i <= max_length) {
        int r = 0, l = 0;
        if (i <= width)
            for (int k = 0; k + 4 < i; ++k)
                r = min(r, closed[k][i-1]);
        for (int j = i + 4; j < width; ++j)
            l = min(l, closed[i][j]);
        by_right[i] = r;
        by_left[i] = l;
    }
    __syncthreads();
    if (i <= max_length) {
        int r = 0, l = 0;
        for (int k = 1; k <= i; ++k) r = min(r, by_right[k]);
        for (int k = i; k < width; ++k) l = min(l, by_left[k]);
        prefix[i] = r;
        suffix[i] = l;
    }
    __syncthreads();
    if (i <= max_length) {
        int r = prefix[i], l = suffix[i];
        if (i <= width)
            for (int k = 0; k + 4 < i; ++k)
                r = min(r, prefix[k] + closed[k][i-1]);
        for (int j = i + 4; j < width; ++j)
            l = min(l, closed[i][j] + suffix[j+1]);
        by_right[i] = r;
        by_left[i] = l;
    }
    __syncthreads();
    if (i <= max_length) {
        int r = 0, l = 0;
        for (int k = 1; k <= i; ++k) r = min(r, by_right[k]);
        for (int k = i; k < width; ++k) l = min(l, by_left[k]);
        int *out = profiles + strand * 2 * profile_size;
        out[i] = r;
        out[profile_size + i] = l;
    }
}

// One 64-lane block per ordered pair. Row i depends on at most gap_limit+1
// later rows, so the band of live rows fits in shared memory.
extern "C" __global__ void pair_energies(const unsigned char *tokens, const int *params,
                                         const int *profiles, float *out, int n, int width) {
    constexpr int slots = gap_limit + 2;
    int job = blockIdx.x, a = job / n, b = job % n;
    int j = threadIdx.x;
    __shared__ unsigned char left[max_length+2], right[max_length+2];
    __shared__ int tails_a[2*profile_size], tails_b[2*profile_size];
    __shared__ int ring[slots][max_length], warp_min[2];
    if (j < max_length + 2) {
        left[j] = j && j <= width ? tokens[a*width+j-1] : 0;
        right[j] = j && j <= width ? tokens[b*width+j-1] : 0;
    }
    for (int k = j; k < 2*profile_size; k += 64) {
        tails_a[k] = profiles[a*2*profile_size+k];
        tails_b[k] = profiles[b*2*profile_size+k];
    }
    __syncthreads();
    Energy e{params};
    int minimum = unreachable;
    for (int i = width - 1; i >= 0; --i) {
        if (j < width) {
            int type = pair_type(left[i+1], right[j+1]);
            int current = unreachable;
            if (type) {
                int reverse = pair_type(right[j+1], left[i+1]);
                current = tails_a[profile_size+i+1] + tails_b[j] + e.duplex_init()
                        + e.exterior(reverse, right[j], left[i+2]);
                for (int da = 0; da <= gap_limit && i+1+da < width; ++da) {
                    int k = i + 1 + da;
                    if (!left[k+1]) continue;
                    for (int db = 0; db <= gap_limit-da && db < j; ++db) {
                        int l = j - 1 - db;
                        int child = ring[k%slots][l];
                        if (child >= unreachable) continue;
                        int reverse_inner = pair_type(right[l+1], left[k+1]);
                        int edge = e.internal(da, db, type, reverse_inner, left[i+2], right[j], left[k], right[l+2]);
                        current = min(current, child + edge);
                    }
                }
                minimum = min(minimum, current + tails_a[i] + tails_b[profile_size+j+1]
                                            + e.exterior(type, left[i], right[j+2]));
            }
            ring[i%slots][j] = current;
        }
        __syncthreads();
    }
    for (int offset = 16; offset; offset >>= 1)
        minimum = min(minimum, __shfl_down_sync(0xffffffff, minimum, offset));
    if ((j & 31) == 0) warp_min[j >> 5] = minimum;
    __syncthreads();
    if (j == 0) {
        float separate = __fdiv_rn((float)tails_a[profile_size], 100.f)
                       + __fdiv_rn((float)tails_b[profile_size], 100.f);
        out[job] = fminf(__fdiv_rn((float)min(warp_min[0], warp_min[1]), 100.f), separate);
    }
}
