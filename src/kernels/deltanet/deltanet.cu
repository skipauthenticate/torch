#include "kernels/common.cuh"
#include "kernels/deltanet/deltanet.h"

namespace torch::kernels {
namespace {

constexpr int kThreads = 256;
constexpr int kHeadDim = 128;

// One channel's convolution and SiLU, shifting its state.
__device__ __forceinline__ float conv_channel(float* state, const float* x, const float* w, int channels, int c) {
    const float s0 = state[c], s1 = state[channels + c], s2 = state[2 * channels + c], x3 = x[c];
    const float* wc = w + 4 * c;
    state[c] = s1;
    state[channels + c] = s2;
    state[2 * channels + c] = x3;
    return silu(wc[0] * s0 + wc[1] * s1 + wc[2] * s2 + wc[3] * x3);
}

// The first normed / 128 blocks each take one q or k head: threads 0-127 convolve its channels, then the block takes
// their L2 norm as l2_norm does (a block of kThreads with one element per thread, the same block_sum), so the result is
// bitwise that of conv_silu followed by l2_norm. The other blocks convolve the value channels, one per thread.
__global__ void __launch_bounds__(kThreads)
    conv_silu_l2_kernel(float* state, const float* x, const float* w, float* out, int channels, int normed, float eps) {
    const int heads = normed / kHeadDim;
    if (static_cast<int>(blockIdx.x) < heads) {
        const int c = blockIdx.x * kHeadDim + threadIdx.x;
        const float v = threadIdx.x < kHeadDim ? conv_channel(state, x, w, channels, c) : 0.0f;
        float sum = 0.0f;
        sum += v * v;
        sum = block_sum(sum);
        const float n = static_cast<float>(kHeadDim);
        const float scale = rsqrtf(sum / n + eps / n);
        if (threadIdx.x < kHeadDim)
            out[c] = (v * scale) * (1.0f / sqrtf(n));
        return;
    }
    const int c = normed + (blockIdx.x - heads) * kThreads + threadIdx.x;
    if (c < channels)
        out[c] = conv_channel(state, x, w, channels, c);
}

// One block per value head; thread j owns column j of the state, so the column stays in registers between the two
// passes over i and no reduction crosses threads.
__global__ void __launch_bounds__(kHeadDim)
    gdn_step_kernel(float* state, const float* q, const float* k, const float* v, float* alpha, float* beta,
                    const float* dt_bias, const float* a, float* out, int k_heads, float scale) {
    const int h = blockIdx.x, j = threadIdx.x;
    const int kh = h % k_heads;
    __shared__ float ks[kHeadDim], qs[kHeadDim];
    ks[j] = k[kh * kHeadDim + j];
    qs[j] = q[kh * kHeadDim + j];
    // The gates: every thread computes them from the raw values, read before the barrier; thread 0 stores them after.
    const float b = sigmoid(beta[h]);
    const float g = softplus(alpha[h] + dt_bias[h]) * a[h];
    __syncthreads();
    if (j == 0) {
        beta[h] = b;
        alpha[h] = g;
    }

    float* s_head = state + int64_t{h} * kHeadDim * kHeadDim;
    float s[kHeadDim];
#pragma unroll
    for (int i = 0; i < kHeadDim; ++i)
        s[i] = s_head[i * kHeadDim + j];
    const float eg = expf(g);
    float kv = 0.0f;
#pragma unroll
    for (int i = 0; i < kHeadDim; ++i)
        kv += s[i] * ks[i];
    const float d = (v[h * kHeadDim + j] - eg * kv) * b;
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < kHeadDim; ++i) {
        s[i] = eg * s[i] + ks[i] * d;
        acc += s[i] * qs[i];
        s_head[i * kHeadDim + j] = s[i];
    }
    out[h * kHeadDim + j] = acc * scale;
}

// The window form of conv_silu_l2: grid (blocks, columns). Column t convolves the inputs at window positions t - 3 ..
// t, where negative positions are the three history rows (oldest first) and the others are columns of x; the history is
// only read. Same expressions and block layout as conv_silu_l2_kernel, so column t is bitwise the one-token result.
__device__ __forceinline__ float conv_channel_window(const float* state, const float* x, const float* w, int channels,
                                                     int c, int t) {
    const auto tap = [&](int u) {
        return u < 0 ? state[(3 + u) * int64_t{channels} + c] : x[u * int64_t{channels} + c];
    };
    const float s0 = tap(t - 3), s1 = tap(t - 2), s2 = tap(t - 1), x3 = tap(t);
    const float* wc = w + 4 * c;
    return silu(wc[0] * s0 + wc[1] * s1 + wc[2] * s2 + wc[3] * x3);
}

__global__ void __launch_bounds__(kThreads)
    conv_silu_l2_window_kernel(const float* state, const float* x, const float* w, float* out, int channels, int normed,
                               float eps) {
    const int t = blockIdx.y;
    float* const out_t = out + t * int64_t{channels};
    const int heads = normed / kHeadDim;
    if (static_cast<int>(blockIdx.x) < heads) {
        const int c = blockIdx.x * kHeadDim + threadIdx.x;
        const float v = threadIdx.x < kHeadDim ? conv_channel_window(state, x, w, channels, c, t) : 0.0f;
        float sum = 0.0f;
        sum += v * v;
        sum = block_sum(sum);
        const float n = static_cast<float>(kHeadDim);
        const float scale = rsqrtf(sum / n + eps / n);
        if (threadIdx.x < kHeadDim)
            out_t[c] = (v * scale) * (1.0f / sqrtf(n));
        return;
    }
    const int c = normed + (blockIdx.x - heads) * kThreads + threadIdx.x;
    if (c < channels)
        out_t[c] = conv_channel_window(state, x, w, channels, c, t);
}

// conv_silu_l2_window_kernel for a prefill chunk: kCols columns a block, each thread sliding over them (one tap read a
// column instead of four), a warp a q or k head (lane l: channels l, 32 + l, 64 + l, 96 + l; 8 heads a block) and a
// thread a value channel. The same expressions; the block of 256 threads' block_sum over a head's 128 channels is
// (p0 + p2) + (p1 + p3) of its warps' warp_sums, taken here in that order: bitwise the window kernel. Its blocks left
// half their threads idle (measured 2026-12-28, Qwen4 at 4,096 columns: 3.57 -> 1.68 ms a layer).
template <int kCols>
__global__ void __launch_bounds__(kThreads)
    conv_cols_kernel(const float* state, const float* x, const float* w, float* out, int channels, int normed,
                     float eps, int columns) {
    const int t0 = static_cast<int>(blockIdx.y) * kCols, t1 = min(t0 + kCols, columns);
    const int head_blocks = normed / kHeadDim / 8;
    const auto tap = [&](int c, int u) {
        return u < 0 ? state[(3 + u) * int64_t{channels} + c] : x[u * int64_t{channels} + c];
    };
    if (static_cast<int>(blockIdx.x) < head_blocks) {
        const int lane = threadIdx.x % 32, head = blockIdx.x * 8 + threadIdx.x / 32;
        float s0[4], s1[4], s2[4], wv[4][4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int c = head * kHeadDim + 32 * k + lane;
            s0[k] = tap(c, t0 - 3), s1[k] = tap(c, t0 - 2), s2[k] = tap(c, t0 - 1);
#pragma unroll
            for (int j = 0; j < 4; ++j)
                wv[k][j] = w[4 * c + j];
        }
        for (int t = t0; t < t1; ++t) {
            float v[4], p[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int c = head * kHeadDim + 32 * k + lane;
                const float x3 = tap(c, t);
                v[k] = silu(wv[k][0] * s0[k] + wv[k][1] * s1[k] + wv[k][2] * s2[k] + wv[k][3] * x3);
                s0[k] = s1[k], s1[k] = s2[k], s2[k] = x3;
                float sum = 0.0f;
                sum += v[k] * v[k];
                p[k] = warp_sum(sum);
            }
            const float n = static_cast<float>(kHeadDim);
            const float scale = rsqrtf(((p[0] + p[2]) + (p[1] + p[3])) / n + eps / n);
#pragma unroll
            for (int k = 0; k < 4; ++k)
                out[t * int64_t{channels} + head * kHeadDim + 32 * k + lane] = (v[k] * scale) * (1.0f / sqrtf(n));
        }
        return;
    }
    const int c = normed + (blockIdx.x - head_blocks) * kThreads + threadIdx.x;
    if (c >= channels)
        return;
    float s0 = tap(c, t0 - 3), s1 = tap(c, t0 - 2), s2 = tap(c, t0 - 1);
    const float* wc = w + 4 * c;
    const float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
    for (int t = t0; t < t1; ++t) {
        const float x3 = tap(c, t);
        out[t * int64_t{channels} + c] = silu(w0 * s0 + w1 * s1 + w2 * s2 + w3 * x3);
        s0 = s1, s1 = s2, s2 = x3;
    }
}

// New history = the last three of (old rows ++ the first `accepted` columns of x); one thread per channel reads its old
// rows before writing, so it updates in place.
__device__ __forceinline__ void commit_channel(float* state, const float* x, int channels, int accepted, int c) {
    float next[3];
    for (int r = 0; r < 3; ++r) {
        const int u = accepted - 3 + r;
        next[r] = u < 0 ? state[(3 + u) * int64_t{channels} + c] : x[u * int64_t{channels} + c];
    }
    for (int r = 0; r < 3; ++r)
        state[r * int64_t{channels} + c] = next[r];
}

__global__ void __launch_bounds__(kThreads)
    conv_commit_kernel(float* state, const float* x, int channels, int accepted, const int32_t* accepted_ptr) {
    if (accepted_ptr != nullptr)
        accepted = *accepted_ptr;
    const int c = blockIdx.x * kThreads + threadIdx.x;
    if (c >= channels)
        return;
    commit_channel(state, x, channels, accepted, c);
}

// A replay has already computed the outputs for the accepted columns. Only
// the state is needed now. All layers can read their saved inputs in parallel.
__global__ void __launch_bounds__(kHeadDim) qwen4_commit_kernel(Qwen4Commit batch, int n, int heads) {
    constexpr int channels = 8192;
    const auto& l = batch.layers[blockIdx.y];
    const int h = blockIdx.x, j = threadIdx.x;
    if (h >= heads) {
        commit_channel(l.history, l.inputs, channels, n, (h - heads) * kHeadDim + j);
        return;
    }
    // Keep the keys and the two factors for the entire accepted part of the window.
    __shared__ __align__(16) float keys[8][kHeadDim];
    __shared__ float2 factors[8];
    if (j < n) {
        const int at = j * 32 + h;
        const float b = sigmoid(l.beta[at]);
        const float g = softplus(l.alpha[at] + l.dt_bias[h]) * l.a[h];
        factors[j] = make_float2(b, expf(g));
    }
#pragma unroll
    for (int t = 0; t < 8; ++t)
        if (t < n)
            keys[t][j] = l.keys[t * channels + (h % 16) * kHeadDim + j];
    const int base = h * kHeadDim * kHeadDim + j;
    float state[kHeadDim];
#pragma unroll
    for (int i = 0; i < kHeadDim; ++i)
        state[i] = l.state[base + i * kHeadDim];
    __syncthreads();
    float kv = 0.0f;
#pragma unroll
    for (int i = 0; i < kHeadDim; ++i)
        kv += state[i] * keys[0][i];
#pragma unroll 1
    for (int t = 0; t < n; ++t) {
        const float decay = factors[t].y;
        const float v = l.values[t * channels + h * kHeadDim + j];
        const float delta = (v - decay * kv) * factors[t].x;
        // Accumulate the next key sum from the same rounded state as gdn_window.
        // The final sum is unused. Keep its reads inside the accepted positions.
        const float* following = keys[t + 1 < n ? t + 1 : t];
        kv = 0.0f;
#pragma unroll
        for (int i = 0; i < kHeadDim; ++i) {
            state[i] = __fmaf_rn(decay, state[i], __fmul_rn(keys[t][i], delta));
            kv += state[i] * following[i];
        }
    }
#pragma unroll
    for (int i = 0; i < kHeadDim; ++i)
        l.next[base + i * kHeadDim] = state[i];
}

// The window form of gdn_step: one block per value head walks the columns in order with the state column in registers,
// reading state_in once and writing state_out once. Column strides: q, k and v advance by x_stride floats per column
// (the layout of conv_silu_l2_window's output), alpha and beta by v_heads, out by v_heads * 128. The gates go to
// gates[(t * v_heads + h) * 2 + {0, 1}] = {beta, g}; the inputs are left untouched. Each column's arithmetic is
// gdn_step_kernel's, so it is bitwise the one-token result. A long run of columns (a prefill chunk) loads column t +
// 1's inputs into registers while column t is computed, and reads k and q from shared memory four values at a time.
template <bool kPipeline, bool kShare = false>
__global__ void __launch_bounds__(kHeadDim)
    gdn_window_kernel(const float* state_in, float* state_out, const float* q, const float* k, const float* v,
                      int64_t x_stride, const float* alpha, const float* beta, const float* dt_bias, const float* a,
                      float* gates, float* out, int k_heads, int v_heads, float scale, int columns,
                      const int32_t* columns_ptr, int window) {
    if (columns_ptr != nullptr)
        columns = *columns_ptr;
    if (columns == window)
        return;  // a fully accepted window: state_out already holds the state after all its columns
    const int h = blockIdx.x, j = threadIdx.x;
    const int kh = h % k_heads;
    __shared__ __align__(16) float ks[kPipeline ? 3 : 2][kHeadDim], qs[kPipeline ? 3 : 2][kHeadDim];
    const float* s_in = state_in + int64_t{h} * kHeadDim * kHeadDim;
    float s[kHeadDim];
#pragma unroll
    for (int i = 0; i < kHeadDim; ++i)
        s[i] = s_in[i * kHeadDim + j];
    // column t's inputs, loaded one column ahead
    float k_next = 0.0f, q_next = 0.0f, v_next = 0.0f, alpha_next = 0.0f, beta_next = 0.0f;
    const auto load = [&](int t) {
        k_next = k[t * x_stride + kh * kHeadDim + j];
        q_next = q[t * x_stride + kh * kHeadDim + j];
        v_next = v[t * x_stride + h * kHeadDim + j];
        if constexpr (!kShare) {
            alpha_next = alpha[t * int64_t{v_heads} + h];
            beta_next = beta[t * int64_t{v_heads} + h];
        }
    };
    // Pipeline the two ordered dot products. After updating state i for token t, use
    // the same rounded value in both the current output and the next token's key sum.
    // The two sums are independent and both traverse state in the original order.
    if constexpr (kPipeline) {
        load(0);
        ks[0][j] = k_next;
        qs[0][j] = q_next;
        float value = v_next, alpha_t = alpha_next, beta_t = beta_next;
        __syncthreads();
        load(1);
        // The key's first kKept values stay in registers from the sum that reads them to the next column's update:
        // fewer shared-memory loads (measured 2026-12-28, Qwen4's 32 heads at 4,096 columns: 7.64 -> 5.71 ms a layer;
        // 4 columns 0.113 -> 0.102 ms; more than 64 spill).
        constexpr int kKept = 64;
        float kept[kKept];
        float kv = 0.0f;
#pragma unroll
        for (int i = 0; i < kHeadDim; ++i) {
            const float key = ks[0][i];
            kv += s[i] * key;
            if (i < kKept)
                kept[i] = key;
        }
        // Each of the 128 threads updates a different output of the same head. They
        // share the update and decay factors. Compute one position per thread.
        __shared__ float2 factors[kShare ? kHeadDim : 1];
        const auto prepare = [&](int t) {
            const auto at = int64_t{t} * v_heads + h;
            const float g = softplus(alpha[at] + dt_bias[h]) * a[h];
            factors[j] = make_float2(sigmoid(beta[at]), expf(g));
        };
        if constexpr (kShare) {
            if (j < columns)
                prepare(j);
            __syncthreads();
        }
        int buf = 0;
        for (int t = 0; t < columns; ++t) {
            // The preceding iteration can still read two buffers. Publish the new
            // inputs in a third. The final iteration reuses the last input, with
            // no read beyond the end of the chunk. Its extra key sum is unused.
            const int next = buf == 2 ? 0 : buf + 1;
            ks[next][j] = k_next;
            qs[next][j] = q_next;
            float b, eg;
            if constexpr (kShare) {
                const int index = t % kHeadDim;
                if (t > 0 && index == 0) {
                    __syncthreads();  // all threads have used the preceding set of factors
                    if (t + j < columns)
                        prepare(t + j);
                }
                __syncthreads();  // publish the next key and query and any new factors
                b = factors[index].x;
                eg = factors[index].y;
            } else {
                b = sigmoid(beta_t);
                const float g = softplus(alpha_t + dt_bias[h]) * a[h];
                eg = expf(g);
                alpha_t = alpha_next;
                beta_t = beta_next;
                __syncthreads();
            }
            const float d = (value - eg * kv) * b;
            value = v_next;
            if (t + 2 < columns)
                load(t + 2);
            const float* ksb = ks[buf];
            const float* qsb = qs[buf];
            const float* arriving = ks[next];
            float acc = 0.0f;
            kv = 0.0f;
#pragma unroll
            for (int i = 0; i < kHeadDim; ++i) {
                // Preserve the rounding order of the single-position update.
                s[i] = __fmaf_rn(eg, s[i], __fmul_rn(i < kKept ? kept[i] : ksb[i], d));
                acc += s[i] * qsb[i];
                const float key = arriving[i];
                kv += s[i] * key;
                if (i < kKept)
                    kept[i] = key;
            }
            out[(t * int64_t{v_heads} + h) * kHeadDim + j] = acc * scale;
            buf = next;
        }
    } else {
        if (columns > 0)
            load(0);
        for (int t = 0; t < columns; ++t) {
            const int buf = t & 1;
            ks[buf][j] = k_next, qs[buf][j] = q_next;  // this buffer's last readers finished column t - 2
            const float v_t = v_next, alpha_t = alpha_next, beta_t = beta_next;
            __syncthreads();  // column t's k and q are in shared memory
            if (t + 1 < columns)
                load(t + 1);  // in flight while column t is computed
            const float b = sigmoid(beta_t);
            const float g = softplus(alpha_t + dt_bias[h]) * a[h];
            if (j == 0 && gates != nullptr) {
                gates[(t * int64_t{v_heads} + h) * 2] = b;
                gates[(t * int64_t{v_heads} + h) * 2 + 1] = g;
            }
            const float eg = expf(g);
            const float* ksb = ks[buf];
            const float* qsb = qs[buf];
            float kv = 0.0f;
#pragma unroll
            for (int i = 0; i < kHeadDim; ++i)
                kv += s[i] * ksb[i];
            const float d = (v_t - eg * kv) * b;
            float acc = 0.0f;
#pragma unroll
            for (int i = 0; i < kHeadDim; ++i) {
                s[i] = eg * s[i] + ksb[i] * d;
                acc += s[i] * qsb[i];
            }
            out[(t * int64_t{v_heads} + h) * kHeadDim + j] = acc * scale;
        }
    }
    if (state_out == nullptr)  // the caller replays the kept columns instead (Model::commit)
        return;
    float* s_out = state_out + int64_t{h} * kHeadDim * kHeadDim;
#pragma unroll
    for (int i = 0; i < kHeadDim; ++i)
        s_out[i * kHeadDim + j] = s[i];
}

}  // namespace

void conv_silu_l2(float* state, const float* x, const float* w, float* out, int channels, int normed, float eps,
                  cudaStream_t stream) {
    const int blocks = normed / kHeadDim + blocks_for(channels - normed, kThreads);
    conv_silu_l2_kernel<<<blocks, kThreads, 0, stream>>>(state, x, w, out, channels, normed, eps);
}

void gdn_step(float* state, const float* q, const float* k, const float* v, float* alpha, float* beta,
              const float* dt_bias, const float* a, float* out, int k_heads, int v_heads, float scale,
              cudaStream_t stream) {
    gdn_step_kernel<<<v_heads, kHeadDim, 0, stream>>>(state, q, k, v, alpha, beta, dt_bias, a, out, k_heads, scale);
}

void conv_silu_l2_window(const float* state, const float* x, const float* w, float* out, int channels, int normed,
                         float eps, int columns, cudaStream_t stream) {
    if (columns >= 64 && normed % (8 * kHeadDim) == 0) {  // a chunk
        constexpr int kCols = 4;
        const dim3 grid(normed / kHeadDim / 8 + blocks_for(channels - normed, kThreads), (columns + kCols - 1) / kCols);
        conv_cols_kernel<kCols><<<grid, kThreads, 0, stream>>>(state, x, w, out, channels, normed, eps, columns);
        return;
    }
    const int blocks = normed / kHeadDim + blocks_for(channels - normed, kThreads);
    conv_silu_l2_window_kernel<<<dim3(blocks, columns), kThreads, 0, stream>>>(state, x, w, out, channels, normed, eps);
}

void conv_commit(float* state, const float* x, int channels, int accepted, cudaStream_t stream) {
    conv_commit_kernel<<<blocks_for(channels, kThreads), kThreads, 0, stream>>>(state, x, channels, accepted, nullptr);
}

void conv_commit(float* state, const float* x, int channels, const int32_t* accepted, cudaStream_t stream) {
    conv_commit_kernel<<<blocks_for(channels, kThreads), kThreads, 0, stream>>>(state, x, channels, 0, accepted);
}

void gdn_window(const float* state_in, float* state_out, const float* q, const float* k, const float* v,
                int64_t x_stride, const float* alpha, const float* beta, const float* dt_bias, const float* a,
                float* gates, float* out, int k_heads, int v_heads, float scale, int columns, cudaStream_t stream) {
    const bool pipeline = columns >= 2 && k_heads == 16 && v_heads == 32 && !gates;
    const auto kernel = !pipeline      ? gdn_window_kernel<false>
                        : columns >= 8 ? gdn_window_kernel<true, true>
                                       : gdn_window_kernel<true>;
    kernel<<<v_heads, kHeadDim, 0, stream>>>(state_in, state_out, q, k, v, x_stride, alpha, beta, dt_bias, a, gates,
                                             out, k_heads, v_heads, scale, columns, nullptr, -1);
}

void gdn_window(const float* state_in, float* state_out, const float* q, const float* k, const float* v,
                int64_t x_stride, const float* alpha, const float* beta, const float* dt_bias, const float* a,
                float* gates, float* out, int k_heads, int v_heads, float scale, const int32_t* columns, int window,
                cudaStream_t stream) {
    gdn_window_kernel<false><<<v_heads, kHeadDim, 0, stream>>>(state_in, state_out, q, k, v, x_stride, alpha, beta,
                                                               dt_bias, a, gates, out, k_heads, v_heads, scale, 0,
                                                               columns, window);
}

void qwen4_commit(const Qwen4Commit& batch, int accepted, bool replay, cudaStream_t stream) {
    const int heads = replay ? 32 : 0;
    qwen4_commit_kernel<<<dim3(heads + 8192 / kHeadDim, Qwen4Commit::kLayers), kHeadDim, 0, stream>>>(batch, accepted,
                                                                                                      heads);
}

}  // namespace torch::kernels
