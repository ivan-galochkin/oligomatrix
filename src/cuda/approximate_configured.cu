#include "energy.h"

namespace {
constexpr int length_limit = 60;
constexpr int profile_size = length_limit + 1;
constexpr int tail_size = 2 * profile_size;
constexpr int unreachable = 1000000;
constexpr int live_rows = 32;  // The maximum ordinary gap is 30 unpaired bases.
constexpr int stem_length = 5; // Closed pair plus at least three enclosed bases.

__device__ int pair_type(int first, int second) {
    constexpr int row[] = {0, 5 << 9, 1 << 6, (2 << 3) | (3 << 9), 6 | (4 << 6)};
    return second ? (row[first] >> (3 * (second - 1))) & 7 : 0;
}

__device__ int profile_stride(int branches) {
    return tail_size + (branches ? length_limit * length_limit : 0);
}

// Cheapest forest of one to max_branches nonoverlapping, unbranched stems
// on a single arm of a multiloop. Stems retain their sequence flanks for
// dangles; MLbase is charged once for each uncovered position.
__device__ void branch_windows(
    int *windows, const int closed[][length_limit], const unsigned char *seq,
    Energy e, int width, int max_branches
) {
    const int i = threadIdx.x;
    for (int span = stem_length - 1; span < width; ++span) {
        int j = i + span;
        if (j < width) {
            int value = closed[i][j];
            if (value < unreachable)
                value += e.multibranch(pair_type(seq[i], seq[j]), i ? seq[i-1] : 0, seq[j+1]);
            if (span >= stem_length) {
                int previous = min(windows[(i+1)*length_limit+j], windows[i*length_limit+j-1]);
                if (previous < unreachable)
                    value = min(value, previous + e.ml_base());
            }
            windows[i*length_limit+j] = value;
        }
        __syncthreads();
    }

    // At depth b, take an old forest followed by a final stem ending at j.
    // Descend in j so all prefix reads still refer to depth b-1. A forward
    // pass then allows unpaired bases after the final stem. Each lane owns
    // one complete row throughout these two passes.
    for (int b = 2; b <= max_branches && i + b*stem_length <= width; ++b) {
        const int first_end = i + b*stem_length - 1;
        for (int j = width - 1; j >= first_end; --j) {
            int best = windows[i*length_limit+j];
            for (int k = i+(b-1)*stem_length; k+stem_length-1 <= j; ++k) {
                int stem = closed[k][j];
                int prefix = windows[i*length_limit+k-1];
                if (stem < unreachable && prefix < unreachable) {
                    int local = e.multibranch(pair_type(seq[k], seq[j]), seq[k-1], seq[j+1]);
                    best = min(best, prefix + stem + local);
                }
            }
            windows[i*length_limit+j] = best;
        }
        for (int j = first_end + 1; j < width; ++j) {
            int previous = windows[i*length_limit+j-1];
            if (previous < unreachable)
                windows[i*length_limit+j] = min(windows[i*length_limit+j], previous + e.ml_base());
        }
    }
    // All reads of the undecorated closed table must finish before it is
    // reused for exterior-loop energies.
    __syncthreads();
}

__device__ int multiloop(
    int i, int j, int width, int other_arm_limit, int ml_base,
    const int *windows_a, const int *windows_b, const int inner[][length_limit]
) {
    int best = unreachable;
    for (int skip = 0; skip <= other_arm_limit; ++skip) {
        int l = j - 1 - skip;
        if (l >= 0) {
            for (int k = i+1+stem_length; k < width; ++k) {
                int forest = windows_a[(i+1)*length_limit+k-1];
                int child = inner[k][l];
                if (forest < unreachable && child < unreachable)
                    best = min(best, forest + child + skip*ml_base);
            }
        }
        int k = i + 1 + skip;
        if (k < width) {
            for (int h = 0; h <= j-1-stem_length; ++h) {
                int forest = windows_b[(h+1)*length_limit+j-1];
                int child = inner[k][h];
                if (forest < unreachable && child < unreachable)
                    best = min(best, child + forest + skip*ml_base);
            }
        }
    }
    return best;
}
}

extern "C" __global__ void strand_profiles_limited(
    const unsigned char *tokens, const int *params, int *profiles, int width,
    int intra_gap, int max_branches
) {
    int i = threadIdx.x;
    __shared__ unsigned char seq[profile_size];
    __shared__ int closed[length_limit][length_limit];
    __shared__ int prefix[profile_size], suffix[profile_size];
    __shared__ int by_right[profile_size], by_left[profile_size];
    if (i <= length_limit) {
        seq[i] = i < width ? tokens[blockIdx.x*width+i] : 0;
        prefix[i] = suffix[i] = 0;
    }
    __syncthreads();

    Energy e{params};
    for (int span = stem_length-1; span < width; ++span) {
        int j = i + span;
        if (j < width) {
            int type = pair_type(seq[i], seq[j]);
            int best = unreachable;
            if (type) {
                best = e.hairpin(type, seq+i, span+1);
                for (int u = 0; u <= intra_gap && u+6 <= span; ++u) {
                    for (int a = 0; a <= u; ++a) {
                        int k = i+1+a, l = j-1-(u-a);
                        int child = closed[k][l];
                        if (child >= unreachable) continue;
                        int reverse = pair_type(seq[l], seq[k]);
                        int edge = e.internal(a, u-a, type, reverse, seq[i+1], seq[j-1], seq[k-1], seq[l+1]);
                        best = min(best, child + edge);
                    }
                }
            }
            closed[i][j] = best;
        }
        __syncthreads();
    }
    int *out = profiles + blockIdx.x*profile_stride(max_branches);
    if (max_branches)
        branch_windows(out+tail_size, closed, seq, e, width, max_branches);

    for (int j = i+stem_length-1; j < width; ++j) {
        int &v = closed[i][j];
        if (v < unreachable)
            v += e.exterior(pair_type(seq[i], seq[j]), i ? seq[i-1] : 0, seq[j+1]);
    }
    __syncthreads();
    // Free ends can carry at most two disjoint unbranched structures.
    for (int count = 1; count <= 2; ++count) {
        if (i <= length_limit) {
            int right = 0, left = 0;
            if (i <= width)
                for (int k = 0; k+stem_length <= i; ++k)
                    right = min(right, prefix[k] + closed[k][i-1]);
            for (int j = i+stem_length-1; j < width; ++j)
                left = min(left, closed[i][j] + suffix[j+1]);
            by_right[i] = right;
            by_left[i] = left;
        }
        __syncthreads();
        if (i <= length_limit) {
            int right = 0, left = 0;
            for (int k = 1; k <= i; ++k) right = min(right, by_right[k]);
            for (int k = i; k < width; ++k) left = min(left, by_left[k]);
            prefix[i] = right;
            suffix[i] = left;
        }
        __syncthreads();
    }
    if (i <= length_limit) {
        out[i] = prefix[i];
        out[profile_size+i] = suffix[i];
    }
}

extern "C" __global__ void pair_energies_limited(
    const unsigned char *tokens, const int *params, const int *profiles,
    float *out, int n, int width, int inter_gap, int max_branches, int other_arm_limit
) {
    int job = blockIdx.x, a = job/n, b = job%n, j = threadIdx.x;
    int stride = profile_stride(max_branches);
    const int *profile_a = profiles+a*stride, *profile_b = profiles+b*stride;
    __shared__ unsigned char left[length_limit+2], right[length_limit+2];
    __shared__ int tails_a[tail_size], tails_b[tail_size], warp_min[2];
    __shared__ int ring[live_rows][length_limit], inner_ml[length_limit][length_limit];
    if (j < length_limit+2) {
        left[j] = j && j <= width ? tokens[a*width+j-1] : 0;
        right[j] = j && j <= width ? tokens[b*width+j-1] : 0;
    }
    for (int k = j; k < tail_size; k += 64) {
        tails_a[k] = profile_a[k];
        tails_b[k] = profile_b[k];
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
                for (int da = 0; da <= inter_gap && i+1+da < width; ++da) {
                    int k = i + 1 + da;
                    if (!left[k+1]) continue;
                    for (int db = 0; db <= inter_gap-da && db < j; ++db) {
                        int l = j - 1 - db;
                        int child = ring[k%live_rows][l];
                        if (child >= unreachable) continue;
                        int reverse_inner = pair_type(right[l+1], left[k+1]);
                        int edge = e.internal(da, db, type, reverse_inner, left[i+2], right[j], left[k], right[l+2]);
                        current = min(current, child + edge);
                    }
                }
                if (max_branches) {
                    int split = multiloop(i, j, width, other_arm_limit, e.ml_base(),
                                          profile_a+tail_size, profile_b+tail_size, inner_ml);
                    if (split < unreachable)
                        current = min(current, split + e.ml_closing() + e.multibranch(reverse, right[j], left[i+2]));
                }
                minimum = min(minimum, current + tails_a[i] + tails_b[profile_size+j+1]
                                            + e.exterior(type, left[i], right[j+2]));
            }
            if (max_branches)
                inner_ml[i][j] = type ? current + e.multibranch(type, left[i], right[j+2]) : unreachable;
            ring[i%live_rows][j] = current;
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
