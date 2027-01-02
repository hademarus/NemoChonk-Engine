#include "nc_glp.h"

#include <cmath>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace nc {

namespace {

constexpr int GLP_THREADS = 256;
constexpr int GLP_MAX_RANK = 32;

__device__ __forceinline__ double warp_reduce_sum_f64(double val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, offset);
    }
    return val;
}

__device__ __forceinline__ double block_reduce_sum_f64(double val, double* smem) {
    val = warp_reduce_sum_f64(val);
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) smem[warp] = val;
    __syncthreads();
    constexpr int NUM_WARPS = GLP_THREADS / 32;
    double total = (threadIdx.x < NUM_WARPS) ? smem[threadIdx.x] : 0.0;
    if (warp == 0) {
        total = warp_reduce_sum_f64(total);
        if (lane == 0) smem[0] = total;
    }
    __syncthreads();
    double res = smem[0];
    __syncthreads();
    return res;
}

// Evaluate prompt-latched gate.<L_g> on token row `gate_row` BEFORE direction.<L_g> steers.
__global__ void glp_eval_gate_kernel(
    const __nv_bfloat16* __restrict__ buf,
    int num_streams, int dim,
    int gate_row,
    const float* __restrict__ d_gate_vec,
    int conv, // 0=SINGLE, 1=MEAN, 2=PER_STREAM, 3=CONCAT
    float gate_bias, float gate_beta, float gate_floor, float gate_ceil,
    float* __restrict__ d_gate_scale)
{
    __shared__ double smem[GLP_THREADS / 32];
    const __nv_bfloat16* row_ptr = buf + static_cast<int64_t>(gate_row) * num_streams * dim;
    int width = (conv == 3) ? (num_streams * dim) : dim;

    double partial = 0.0;
    if (conv == 3 || conv == 0 || num_streams == 1) {
        for (int i = threadIdx.x; i < width; i += GLP_THREADS) {
            partial += static_cast<double>(__bfloat162float(row_ptr[i])) *
                       static_cast<double>(d_gate_vec[i]);
        }
    } else {
        // MEAN or PER_STREAM: average across streams
        double inv_s = 1.0 / static_cast<double>(num_streams);
        for (int i = threadIdx.x; i < dim; i += GLP_THREADS) {
            double h_m = 0.0;
            for (int s = 0; s < num_streams; ++s) {
                h_m += static_cast<double>(__bfloat162float(row_ptr[static_cast<int64_t>(s) * dim + i]));
            }
            partial += (h_m * inv_s) * static_cast<double>(d_gate_vec[i]);
        }
    }

    double dot = block_reduce_sum_f64(partial, smem);
    if (threadIdx.x == 0) {
        double score = dot - static_cast<double>(gate_bias);
        double g = 0.0;
        if (gate_beta == 0.0f) {
            g = (score > 0.0) ? 1.0 : 0.0;
        } else {
            double x = -static_cast<double>(gate_beta) * score;
            if (x > 60.0) g = 0.0;
            else if (x < -60.0) g = 1.0;
            else g = 1.0 / (1.0 + exp(x));
        }
        if (g < static_cast<double>(gate_floor)) g = 0.0;
        else if (g > static_cast<double>(gate_ceil)) g = 1.0;
        *d_gate_scale = static_cast<float>(g);
    }
}

// Core GLP v1..v6 apply kernel for SINGLE, CONCAT, and PER_STREAM conventions.
// Grid: one block per (token_row, stream_unit) where:
//   - CONCAT:     stream_units = 1, vec_width = num_streams * dim, stride_unit = 0
//   - SINGLE:     stream_units = 1, vec_width = dim, stride_unit = 0 (stream 0 only)
//   - PER_STREAM: stream_units = num_streams, vec_width = dim, stride_unit = dim
__global__ void glp_apply_direct_kernel(
    __nv_bfloat16* __restrict__ buf,
    int num_streams, int dim,
    int row_start, int row_count,
    int token_pos_base, int steer_from_pos,
    int decode_only,
    int mode, // 0=PROJECT, 1=ADD
    int rank, int vec_width, int stream_units,
    const float* __restrict__ d_dir,
    const float* __restrict__ d_probe,
    const float* __restrict__ d_biases,
    const float* __restrict__ d_dir_scales,
    const float* __restrict__ d_mod,
    float effective_alpha,
    int clamp_relu, float tau, float knee,
    int preserve_norm, float mod_bias, float mod_beta,
    const float* __restrict__ d_gate_scale)
{
    int bid = blockIdx.x;
    int t_rel = bid / stream_units;
    int su    = bid % stream_units;
    if (t_rel >= row_count) return;

    int abs_pos = token_pos_base + t_rel;
    if (decode_only && abs_pos < steer_from_pos) return;

    float g = (d_gate_scale != nullptr) ? (*d_gate_scale) : 1.0f;
    if (g == 0.0f || effective_alpha == 0.0f) return;

    int row_idx = row_start + t_rel;
    __nv_bfloat16* h_ptr = buf + static_cast<int64_t>(row_idx) * num_streams * dim +
                           static_cast<int64_t>(su) * dim;

    if (mode == 1) {
        // Additive: h += g * effective_alpha * dir_scales[0] * dir[0]
        float scale = g * effective_alpha * d_dir_scales[0];
        if (scale == 0.0f) return;
        for (int i = threadIdx.x; i < vec_width; i += GLP_THREADS) {
            float v = __bfloat162float(h_ptr[i]) + scale * d_dir[i];
            h_ptr[i] = __float2bfloat16(v);
        }
        return;
    }

    __shared__ double smem[GLP_THREADS / 32];
    __shared__ float  s_coeff[GLP_MAX_RANK];
    __shared__ int    s_any_nonzero;
    __shared__ float  s_mod_mult;
    __shared__ float  s_norm_scale;

    if (threadIdx.x == 0) {
        s_any_nonzero = 0;
        s_mod_mult = 1.0f;
        s_norm_scale = 1.0f;
    }
    __syncthreads();

    // Optional per-token modulator mod.<L> (per GLP-0006, PER_STREAM averages across streams)
    if (d_mod != nullptr) {
        double m_part = 0.0;
        if (stream_units > 1) {
            const __nv_bfloat16* row_base = buf + static_cast<int64_t>(row_idx) * num_streams * dim;
            double inv_s = 1.0 / static_cast<double>(num_streams);
            for (int i = threadIdx.x; i < dim; i += GLP_THREADS) {
                double hm = 0.0;
                for (int s = 0; s < num_streams; ++s)
                    hm += static_cast<double>(__bfloat162float(row_base[static_cast<int64_t>(s) * dim + i]));
                m_part += (hm * inv_s) * static_cast<double>(d_mod[i]);
            }
        } else {
            for (int i = threadIdx.x; i < vec_width; i += GLP_THREADS) {
                m_part += static_cast<double>(__bfloat162float(h_ptr[i])) * static_cast<double>(d_mod[i]);
            }
        }
        double m_dot = block_reduce_sum_f64(m_part, smem);
        if (threadIdx.x == 0) {
            double x = -static_cast<double>(mod_beta) * (m_dot - static_cast<double>(mod_bias));
            double m = (x > 60.0) ? 0.0 : ((x < -60.0) ? 1.0 : (1.0 / (1.0 + exp(x))));
            s_mod_mult = static_cast<float>(m);
        }
        __syncthreads();
    }

    const float* read_mat = (d_probe != nullptr) ? d_probe : d_dir;
    for (int r = 0; r < rank; ++r) {
        const float* w_r = read_mat + static_cast<int64_t>(r) * vec_width;
        double part = 0.0;
        for (int i = threadIdx.x; i < vec_width; i += GLP_THREADS) {
            part += static_cast<double>(__bfloat162float(h_ptr[i])) * static_cast<double>(w_r[i]);
        }
        double dot = block_reduce_sum_f64(part, smem);
        if (threadIdx.x == 0) {
            double b = (d_biases != nullptr) ? static_cast<double>(d_biases[r]) : 0.0;
            double c = dot - b;
            if (clamp_relu) {
                c = c - static_cast<double>(tau);
                if (c < 0.0) c = 0.0;
            }
            if (knee > 0.0f && c > 0.0) {
                c = c * (c / (c + static_cast<double>(knee)));
            }
            c *= static_cast<double>(s_mod_mult) * static_cast<double>(g) *
                 static_cast<double>(effective_alpha) * static_cast<double>(d_dir_scales[r]);
            s_coeff[r] = static_cast<float>(c);
            if (c != 0.0) s_any_nonzero = 1;
        }
        __syncthreads();
    }

    // Strict zero-edit guard: leave BF16 buffer completely untouched (0-ULP bit-identical!)
    if (!s_any_nonzero) return;

    if (preserve_norm) {
        double n_before_part = 0.0;
        double n_after_part  = 0.0;
        for (int i = threadIdx.x; i < vec_width; i += GLP_THREADS) {
            double h_old = static_cast<double>(__bfloat162float(h_ptr[i]));
            double delta = 0.0;
            for (int r = 0; r < rank; ++r) {
                delta += static_cast<double>(s_coeff[r]) *
                         static_cast<double>(d_dir[static_cast<int64_t>(r) * vec_width + i]);
            }
            double h_new = h_old - delta;
            n_before_part += h_old * h_old;
            n_after_part  += h_new * h_new;
        }
        double nb2 = block_reduce_sum_f64(n_before_part, smem);
        double na2 = block_reduce_sum_f64(n_after_part, smem);
        if (threadIdx.x == 0) {
            double scale = 1.0;
            if (nb2 > 1e-12 && na2 > 1e-12) {
                double r_s = sqrt(nb2 / na2);
                if (isfinite(r_s) && r_s > 0.0) scale = r_s;
            }
            s_norm_scale = static_cast<float>(scale);
        }
        __syncthreads();
    }

    float nscale = s_norm_scale;
    for (int i = threadIdx.x; i < vec_width; i += GLP_THREADS) {
        float h_val = __bfloat162float(h_ptr[i]);
        float delta = 0.0f;
        for (int r = 0; r < rank; ++r) {
            delta += s_coeff[r] * d_dir[static_cast<int64_t>(r) * vec_width + i];
        }
        float h_out = (h_val - delta) * nscale;
        h_ptr[i] = __float2bfloat16(h_out);
    }
}

// GLP v1..v6 apply kernel for MEAN convention on S > 1 streams:
// Computes coefficients on arithmetic stream mean h_mean, broadcasts delta to all streams,
// and when preserve_norm=true restores each stream's L2 norm independently per GLP.md!
__global__ void glp_apply_mean_kernel(
    __nv_bfloat16* __restrict__ buf,
    int num_streams, int dim,
    int row_start, int row_count,
    int token_pos_base, int steer_from_pos,
    int decode_only,
    int mode,
    int rank,
    const float* __restrict__ d_dir,
    const float* __restrict__ d_probe,
    const float* __restrict__ d_biases,
    const float* __restrict__ d_dir_scales,
    const float* __restrict__ d_mod,
    float effective_alpha,
    int clamp_relu, float tau, float knee,
    int preserve_norm, float mod_bias, float mod_beta,
    const float* __restrict__ d_gate_scale)
{
    int t_rel = blockIdx.x;
    if (t_rel >= row_count) return;
    int abs_pos = token_pos_base + t_rel;
    if (decode_only && abs_pos < steer_from_pos) return;

    float g = (d_gate_scale != nullptr) ? (*d_gate_scale) : 1.0f;
    if (g == 0.0f || effective_alpha == 0.0f) return;

    int row_idx = row_start + t_rel;
    __nv_bfloat16* row_ptr = buf + static_cast<int64_t>(row_idx) * num_streams * dim;

    if (mode == 1) {
        float scale = g * effective_alpha * d_dir_scales[0];
        if (scale == 0.0f) return;
        for (int i = threadIdx.x; i < dim; i += GLP_THREADS) {
            float dv = scale * d_dir[i];
            for (int s = 0; s < num_streams; ++s) {
                __nv_bfloat16* p = row_ptr + static_cast<int64_t>(s) * dim + i;
                *p = __float2bfloat16(__bfloat162float(*p) + dv);
            }
        }
        return;
    }

    __shared__ double smem[GLP_THREADS / 32];
    __shared__ float  s_coeff[GLP_MAX_RANK];
    __shared__ int    s_any_nonzero;
    __shared__ float  s_mod_mult;
    __shared__ float  s_stream_nscale[8];

    if (threadIdx.x == 0) {
        s_any_nonzero = 0;
        s_mod_mult = 1.0f;
        for (int s = 0; s < 8; ++s) s_stream_nscale[s] = 1.0f;
    }
    __syncthreads();

    double inv_s = 1.0 / static_cast<double>(num_streams);
    if (d_mod != nullptr) {
        double m_part = 0.0;
        for (int i = threadIdx.x; i < dim; i += GLP_THREADS) {
            double hm = 0.0;
            for (int s = 0; s < num_streams; ++s)
                hm += static_cast<double>(__bfloat162float(row_ptr[static_cast<int64_t>(s) * dim + i]));
            m_part += (hm * inv_s) * static_cast<double>(d_mod[i]);
        }
        double m_dot = block_reduce_sum_f64(m_part, smem);
        if (threadIdx.x == 0) {
            double x = -static_cast<double>(mod_beta) * (m_dot - static_cast<double>(mod_bias));
            double m = (x > 60.0) ? 0.0 : ((x < -60.0) ? 1.0 : (1.0 / (1.0 + exp(x))));
            s_mod_mult = static_cast<float>(m);
        }
        __syncthreads();
    }

    const float* read_mat = (d_probe != nullptr) ? d_probe : d_dir;
    for (int r = 0; r < rank; ++r) {
        const float* w_r = read_mat + static_cast<int64_t>(r) * dim;
        double part = 0.0;
        for (int i = threadIdx.x; i < dim; i += GLP_THREADS) {
            double hm = 0.0;
            for (int s = 0; s < num_streams; ++s)
                hm += static_cast<double>(__bfloat162float(row_ptr[static_cast<int64_t>(s) * dim + i]));
            part += (hm * inv_s) * static_cast<double>(w_r[i]);
        }
        double dot = block_reduce_sum_f64(part, smem);
        if (threadIdx.x == 0) {
            double b = (d_biases != nullptr) ? static_cast<double>(d_biases[r]) : 0.0;
            double c = dot - b;
            if (clamp_relu) {
                c = c - static_cast<double>(tau);
                if (c < 0.0) c = 0.0;
            }
            if (knee > 0.0f && c > 0.0) {
                c = c * (c / (c + static_cast<double>(knee)));
            }
            c *= static_cast<double>(s_mod_mult) * static_cast<double>(g) *
                 static_cast<double>(effective_alpha) * static_cast<double>(d_dir_scales[r]);
            s_coeff[r] = static_cast<float>(c);
            if (c != 0.0) s_any_nonzero = 1;
        }
        __syncthreads();
    }

    if (!s_any_nonzero) return;

    if (preserve_norm) {
        for (int s = 0; s < num_streams; ++s) {
            double nb = 0.0, na = 0.0;
            const __nv_bfloat16* sp = row_ptr + static_cast<int64_t>(s) * dim;
            for (int i = threadIdx.x; i < dim; i += GLP_THREADS) {
                double ho = static_cast<double>(__bfloat162float(sp[i]));
                double delta = 0.0;
                for (int r = 0; r < rank; ++r)
                    delta += static_cast<double>(s_coeff[r]) *
                             static_cast<double>(d_dir[static_cast<int64_t>(r) * dim + i]);
                double hn = ho - delta;
                nb += ho * ho;
                na += hn * hn;
            }
            double nb2 = block_reduce_sum_f64(nb, smem);
            double na2 = block_reduce_sum_f64(na, smem);
            if (threadIdx.x == 0) {
                double sc = 1.0;
                if (nb2 > 1e-12 && na2 > 1e-12) {
                    double r_s = sqrt(nb2 / na2);
                    if (isfinite(r_s) && r_s > 0.0) sc = r_s;
                }
                s_stream_nscale[s] = static_cast<float>(sc);
            }
            __syncthreads();
        }
    }

    for (int i = threadIdx.x; i < dim; i += GLP_THREADS) {
        float delta = 0.0f;
        for (int r = 0; r < rank; ++r) {
            delta += s_coeff[r] * d_dir[static_cast<int64_t>(r) * dim + i];
        }
        for (int s = 0; s < num_streams; ++s) {
            __nv_bfloat16* p = row_ptr + static_cast<int64_t>(s) * dim + i;
            float h_out = (__bfloat162float(*p) - delta) * s_stream_nscale[s];
            *p = __float2bfloat16(h_out);
        }
    }
}

__global__ void glp_capture_bf16_rows_kernel(
    const __nv_bfloat16* __restrict__ buf,
    int num_streams, int dim,
    const int* __restrict__ d_row_indices,
    int K,
    int stream_mode, // 0=SINGLE, 1=MEAN, 2=PER_STREAM, 3=CONCAT
    float* __restrict__ d_out)
{
    int k = blockIdx.x;
    if (k >= K) return;
    int row = d_row_indices[k];
    const __nv_bfloat16* src = buf + static_cast<int64_t>(row) * num_streams * dim;

    if (stream_mode == 3 || stream_mode == 2) {
        // CONCAT or PER_STREAM: identical contiguous layout [S, D] -> copy S*D floats
        int w = num_streams * dim;
        float* dst = d_out + static_cast<int64_t>(k) * w;
        for (int i = threadIdx.x; i < w; i += GLP_THREADS) {
            dst[i] = __bfloat162float(src[i]);
        }
    } else if (stream_mode == 0 || num_streams == 1) {
        // SINGLE: stream 0 only
        float* dst = d_out + static_cast<int64_t>(k) * dim;
        for (int i = threadIdx.x; i < dim; i += GLP_THREADS) {
            dst[i] = __bfloat162float(src[i]);
        }
    } else {
        // MEAN: arithmetic mean across streams
        float* dst = d_out + static_cast<int64_t>(k) * dim;
        float inv_s = 1.0f / static_cast<float>(num_streams);
        for (int i = threadIdx.x; i < dim; i += GLP_THREADS) {
            float acc = 0.0f;
            for (int s = 0; s < num_streams; ++s) {
                acc += __bfloat162float(src[static_cast<int64_t>(s) * dim + i]);
            }
            dst[i] = acc * inv_s;
        }
    }
}

__global__ void glp_capture_f32_rows_kernel(
    const float* __restrict__ buf,
    int width,
    const int* __restrict__ d_row_indices,
    int K,
    float* __restrict__ d_out)
{
    int k = blockIdx.x;
    if (k >= K) return;
    int row = d_row_indices[k];
    const float* src = buf + static_cast<int64_t>(row) * width;
    float* dst = d_out + static_cast<int64_t>(k) * width;
    for (int i = threadIdx.x; i < width; i += GLP_THREADS) {
        dst[i] = src[i];
    }
}

__global__ void glp_bf16_add_inplace_kernel(
    __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b,
    int64_t n)
{
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        a[i] = __float2bfloat16(__bfloat162float(a[i]) + __bfloat162float(b[i]));
    }
}

// Graph-safe per-row GLP v1..v6 apply kernel.
// Grid: one block per row `row_idx in [0, total_rows)`.
// Stock rows, inactive layers, site-mismatched lanes, pre-decode rows, and gate-closed rows
// exit immediately without touching `buf` (0-ULP bit-identical no-op).
__global__ void glp_apply_graph_rows_kernel(
    __nv_bfloat16* __restrict__ buf,
    int num_streams, int dim,
    int total_rows,
    const GlpGraphBatch* __restrict__ batch,
    int layer_idx,
    int site_i)
{
    if (!batch->layer_any_active[layer_idx]) return;
    int row_idx = blockIdx.x;
    if (row_idx >= total_rows) return;

    int lane = batch->row_lane[row_idx];
    if (lane < 0 || lane >= GlpGraphBatch::MAX_LANES) return;
    if (!batch->lane_active[lane]) return;
    if (static_cast<int>(batch->lane_site[lane]) != site_i) return;

    const GlpGraphLayerLane& ll = batch->layer_lanes[layer_idx][lane];
    if (!ll.active) return;

    if (batch->lane_decode_only[lane] && batch->row_abs_pos[row_idx] < batch->lane_steer_from_pos[lane]) {
        return;
    }

    const float effective_alpha = batch->lane_effective_alpha[lane];
    const float* d_gate_scale   = batch->lane_d_gate_scale[lane];
    const float g = (d_gate_scale != nullptr) ? (*d_gate_scale) : 1.0f;
    if (g == 0.0f || effective_alpha == 0.0f) return;

    const int conv          = static_cast<int>(batch->lane_conv[lane]);
    const int mode          = static_cast<int>(batch->lane_mode[lane]);
    const int clamp_relu    = static_cast<int>(batch->lane_clamp[lane]);
    const int preserve_norm = static_cast<int>(batch->lane_preserve_norm[lane]);
    const int rank          = batch->lane_rank[lane];
    const float mod_beta    = batch->lane_mod_beta[lane];

    const float* d_dir        = ll.d_dir;
    const float* d_probe      = ll.d_probe;
    const float* d_biases     = ll.d_biases;
    const float* d_dir_scales = ll.d_dir_scales;
    const float* d_mod        = ll.d_mod;
    const float  tau          = ll.tau;
    const float  knee         = ll.knee;
    const float  mod_bias     = ll.mod_bias;

    __nv_bfloat16* row_ptr = buf + static_cast<int64_t>(row_idx) * num_streams * dim;

    __shared__ double smem[GLP_THREADS / 32];
    __shared__ float  s_coeff[GLP_MAX_RANK];
    __shared__ int    s_any_nonzero;
    __shared__ float  s_mod_mult;
    __shared__ float  s_norm_scale;
    __shared__ float  s_stream_nscale[8];

    // Branch 1: MEAN convention on S > 1 streams
    if (num_streams > 1 && conv == static_cast<int>(GlpStreamConvention::MEAN)) {
        if (mode == 1) {
            float scale = g * effective_alpha * d_dir_scales[0];
            if (scale == 0.0f) return;
            for (int i = threadIdx.x; i < dim; i += GLP_THREADS) {
                float dv = scale * d_dir[i];
                for (int s = 0; s < num_streams; ++s) {
                    __nv_bfloat16* p = row_ptr + static_cast<int64_t>(s) * dim + i;
                    *p = __float2bfloat16(__bfloat162float(*p) + dv);
                }
            }
            return;
        }

        if (threadIdx.x == 0) {
            s_any_nonzero = 0;
            s_mod_mult = 1.0f;
            for (int s = 0; s < 8; ++s) s_stream_nscale[s] = 1.0f;
        }
        __syncthreads();

        double inv_s = 1.0 / static_cast<double>(num_streams);
        if (d_mod != nullptr) {
            double m_part = 0.0;
            for (int i = threadIdx.x; i < dim; i += GLP_THREADS) {
                double hm = 0.0;
                for (int s = 0; s < num_streams; ++s)
                    hm += static_cast<double>(__bfloat162float(row_ptr[static_cast<int64_t>(s) * dim + i]));
                m_part += (hm * inv_s) * static_cast<double>(d_mod[i]);
            }
            double m_dot = block_reduce_sum_f64(m_part, smem);
            if (threadIdx.x == 0) {
                double x = -static_cast<double>(mod_beta) * (m_dot - static_cast<double>(mod_bias));
                double m = (x > 60.0) ? 0.0 : ((x < -60.0) ? 1.0 : (1.0 / (1.0 + exp(x))));
                s_mod_mult = static_cast<float>(m);
            }
            __syncthreads();
        }

        const float* read_mat = (d_probe != nullptr) ? d_probe : d_dir;
        for (int r = 0; r < rank; ++r) {
            const float* w_r = read_mat + static_cast<int64_t>(r) * dim;
            double part = 0.0;
            for (int i = threadIdx.x; i < dim; i += GLP_THREADS) {
                double hm = 0.0;
                for (int s = 0; s < num_streams; ++s)
                    hm += static_cast<double>(__bfloat162float(row_ptr[static_cast<int64_t>(s) * dim + i]));
                part += (hm * inv_s) * static_cast<double>(w_r[i]);
            }
            double dot = block_reduce_sum_f64(part, smem);
            if (threadIdx.x == 0) {
                double b = (d_biases != nullptr) ? static_cast<double>(d_biases[r]) : 0.0;
                double c = dot - b;
                if (clamp_relu) {
                    c = c - static_cast<double>(tau);
                    if (c < 0.0) c = 0.0;
                }
                if (knee > 0.0f && c > 0.0) {
                    c = c * (c / (c + static_cast<double>(knee)));
                }
                c *= static_cast<double>(s_mod_mult) * static_cast<double>(g) *
                     static_cast<double>(effective_alpha) * static_cast<double>(d_dir_scales[r]);
                s_coeff[r] = static_cast<float>(c);
                if (c != 0.0) s_any_nonzero = 1;
            }
            __syncthreads();
        }

        if (!s_any_nonzero) return;

        if (preserve_norm) {
            for (int s = 0; s < num_streams; ++s) {
                double nb = 0.0, na = 0.0;
                const __nv_bfloat16* sp = row_ptr + static_cast<int64_t>(s) * dim;
                for (int i = threadIdx.x; i < dim; i += GLP_THREADS) {
                    double ho = static_cast<double>(__bfloat162float(sp[i]));
                    double delta = 0.0;
                    for (int r = 0; r < rank; ++r)
                        delta += static_cast<double>(s_coeff[r]) *
                                 static_cast<double>(d_dir[static_cast<int64_t>(r) * dim + i]);
                    double hn = ho - delta;
                    nb += ho * ho;
                    na += hn * hn;
                }
                double nb2 = block_reduce_sum_f64(nb, smem);
                double na2 = block_reduce_sum_f64(na, smem);
                if (threadIdx.x == 0) {
                    double sc = 1.0;
                    if (nb2 > 1e-12 && na2 > 1e-12) {
                        double r_s = sqrt(nb2 / na2);
                        if (isfinite(r_s) && r_s > 0.0) sc = r_s;
                    }
                    s_stream_nscale[s] = static_cast<float>(sc);
                }
                __syncthreads();
            }
        }

        for (int i = threadIdx.x; i < dim; i += GLP_THREADS) {
            float delta = 0.0f;
            for (int r = 0; r < rank; ++r) {
                delta += s_coeff[r] * d_dir[static_cast<int64_t>(r) * dim + i];
            }
            for (int s = 0; s < num_streams; ++s) {
                __nv_bfloat16* p = row_ptr + static_cast<int64_t>(s) * dim + i;
                float h_out = (__bfloat162float(*p) - delta) * s_stream_nscale[s];
                *p = __float2bfloat16(h_out);
            }
        }
        return;
    }

    // Branch 2: SINGLE, CONCAT, or PER_STREAM
    int stream_units = 1;
    int vec_width    = dim;
    if (num_streams > 1 && conv == static_cast<int>(GlpStreamConvention::CONCAT)) {
        stream_units = 1;
        vec_width    = num_streams * dim;
    } else if (num_streams > 1 && conv == static_cast<int>(GlpStreamConvention::PER_STREAM)) {
        stream_units = num_streams;
        vec_width    = dim;
    }

    if (threadIdx.x == 0) {
        s_mod_mult = 1.0f;
    }
    __syncthreads();

    if (mode == 0 && d_mod != nullptr) {
        double m_part = 0.0;
        if (stream_units > 1) {
            double inv_s = 1.0 / static_cast<double>(num_streams);
            for (int i = threadIdx.x; i < dim; i += GLP_THREADS) {
                double hm = 0.0;
                for (int s = 0; s < num_streams; ++s)
                    hm += static_cast<double>(__bfloat162float(row_ptr[static_cast<int64_t>(s) * dim + i]));
                m_part += (hm * inv_s) * static_cast<double>(d_mod[i]);
            }
        } else {
            for (int i = threadIdx.x; i < vec_width; i += GLP_THREADS) {
                m_part += static_cast<double>(__bfloat162float(row_ptr[i])) * static_cast<double>(d_mod[i]);
            }
        }
        double m_dot = block_reduce_sum_f64(m_part, smem);
        if (threadIdx.x == 0) {
            double x = -static_cast<double>(mod_beta) * (m_dot - static_cast<double>(mod_bias));
            double m = (x > 60.0) ? 0.0 : ((x < -60.0) ? 1.0 : (1.0 / (1.0 + exp(x))));
            s_mod_mult = static_cast<float>(m);
        }
        __syncthreads();
    }

    for (int su = 0; su < stream_units; ++su) {
        __nv_bfloat16* h_ptr = row_ptr + static_cast<int64_t>(su) * dim;
        if (mode == 1) {
            float scale = g * effective_alpha * d_dir_scales[0];
            if (scale == 0.0f) continue;
            for (int i = threadIdx.x; i < vec_width; i += GLP_THREADS) {
                float v = __bfloat162float(h_ptr[i]) + scale * d_dir[i];
                h_ptr[i] = __float2bfloat16(v);
            }
            continue;
        }

        if (threadIdx.x == 0) {
            s_any_nonzero = 0;
            s_norm_scale = 1.0f;
        }
        __syncthreads();

        const float* read_mat = (d_probe != nullptr) ? d_probe : d_dir;
        for (int r = 0; r < rank; ++r) {
            const float* w_r = read_mat + static_cast<int64_t>(r) * vec_width;
            double part = 0.0;
            for (int i = threadIdx.x; i < vec_width; i += GLP_THREADS) {
                part += static_cast<double>(__bfloat162float(h_ptr[i])) * static_cast<double>(w_r[i]);
            }
            double dot = block_reduce_sum_f64(part, smem);
            if (threadIdx.x == 0) {
                double b = (d_biases != nullptr) ? static_cast<double>(d_biases[r]) : 0.0;
                double c = dot - b;
                if (clamp_relu) {
                    c = c - static_cast<double>(tau);
                    if (c < 0.0) c = 0.0;
                }
                if (knee > 0.0f && c > 0.0) {
                    c = c * (c / (c + static_cast<double>(knee)));
                }
                c *= static_cast<double>(s_mod_mult) * static_cast<double>(g) *
                     static_cast<double>(effective_alpha) * static_cast<double>(d_dir_scales[r]);
                s_coeff[r] = static_cast<float>(c);
                if (c != 0.0) s_any_nonzero = 1;
            }
            __syncthreads();
        }

        if (!s_any_nonzero) continue;

        if (preserve_norm) {
            double n_before_part = 0.0;
            double n_after_part  = 0.0;
            for (int i = threadIdx.x; i < vec_width; i += GLP_THREADS) {
                double h_old = static_cast<double>(__bfloat162float(h_ptr[i]));
                double delta = 0.0;
                for (int r = 0; r < rank; ++r) {
                    delta += static_cast<double>(s_coeff[r]) *
                             static_cast<double>(d_dir[static_cast<int64_t>(r) * vec_width + i]);
                }
                double h_new = h_old - delta;
                n_before_part += h_old * h_old;
                n_after_part  += h_new * h_new;
            }
            double nb2 = block_reduce_sum_f64(n_before_part, smem);
            double na2 = block_reduce_sum_f64(n_after_part, smem);
            if (threadIdx.x == 0) {
                double scale = 1.0;
                if (nb2 > 1e-12 && na2 > 1e-12) {
                    double r_s = sqrt(nb2 / na2);
                    if (isfinite(r_s) && r_s > 0.0) scale = r_s;
                }
                s_norm_scale = static_cast<float>(scale);
            }
            __syncthreads();
        }

        float nscale = s_norm_scale;
        for (int i = threadIdx.x; i < vec_width; i += GLP_THREADS) {
            float h_val = __bfloat162float(h_ptr[i]);
            float delta = 0.0f;
            for (int r = 0; r < rank; ++r) {
                delta += s_coeff[r] * d_dir[static_cast<int64_t>(r) * vec_width + i];
            }
            float h_out = (h_val - delta) * nscale;
            h_ptr[i] = __float2bfloat16(h_out);
        }
        __syncthreads();
    }
}

} // namespace

void launch_glp_eval_gate(
    const __nv_bfloat16* buf,
    int T, int num_streams, int dim,
    int gate_row,
    const float* d_gate_vec,
    GlpStreamConvention conv,
    float gate_bias, float gate_beta, float gate_floor, float gate_ceil,
    float* d_gate_scale,
    cudaStream_t stream)
{
    if (T <= 0 || gate_row < 0 || gate_row >= T || !d_gate_vec || !d_gate_scale) return;
    glp_eval_gate_kernel<<<1, GLP_THREADS, 0, stream>>>(
        buf, num_streams, dim, gate_row, d_gate_vec,
        static_cast<int>(conv), gate_bias, gate_beta, gate_floor, gate_ceil, d_gate_scale);
}

void launch_glp_apply(
    __nv_bfloat16* buf,
    int num_streams, int dim,
    int row_start, int row_count,
    int token_pos_base,
    int steer_from_pos,
    const GlpControlVector& cv,
    const GlpLayerDevice& ld,
    float effective_alpha,
    const float* d_gate_scale,
    cudaStream_t stream)
{
    if (row_count <= 0 || effective_alpha == 0.0f) return;
    int decode_only = (cv.apply_scope == GlpApplyScope::DECODE_ONLY) ? 1 : 0;
    if (decode_only && (token_pos_base + row_count - 1) < steer_from_pos) return;

    int mode_i  = (cv.mode == GlpMode::ADD) ? 1 : 0;
    int clamp_i = (cv.clamp == GlpClamp::RELU) ? 1 : 0;
    int pn_i    = cv.preserve_norm ? 1 : 0;

    if (num_streams > 1 && cv.stream_convention == GlpStreamConvention::MEAN) {
        glp_apply_mean_kernel<<<row_count, GLP_THREADS, 0, stream>>>(
            buf, num_streams, dim, row_start, row_count,
            token_pos_base, steer_from_pos, decode_only, mode_i, cv.rank,
            ld.d_dir, ld.d_probe, ld.d_biases, ld.d_dir_scales, ld.d_mod,
            effective_alpha, clamp_i, ld.tau, ld.knee, pn_i,
            ld.mod_bias, cv.mod_beta, d_gate_scale);
        return;
    }

    int stream_units = 1;
    int vec_width    = dim;
    if (num_streams > 1 && cv.stream_convention == GlpStreamConvention::CONCAT) {
        stream_units = 1;
        vec_width    = num_streams * dim;
    } else if (num_streams > 1 && cv.stream_convention == GlpStreamConvention::PER_STREAM) {
        stream_units = num_streams;
        vec_width    = dim;
    }

    glp_apply_direct_kernel<<<row_count * stream_units, GLP_THREADS, 0, stream>>>(
        buf, num_streams, dim, row_start, row_count,
        token_pos_base, steer_from_pos, decode_only, mode_i,
        cv.rank, vec_width, stream_units,
        ld.d_dir, ld.d_probe, ld.d_biases, ld.d_dir_scales, ld.d_mod,
        effective_alpha, clamp_i, ld.tau, ld.knee, pn_i,
        ld.mod_bias, cv.mod_beta, d_gate_scale);
}

void launch_glp_capture_bf16_rows(
    const __nv_bfloat16* buf,
    int num_streams, int dim,
    const int* d_row_indices,
    int K,
    GlpStreamConvention stream_mode,
    float* d_out,
    cudaStream_t stream)
{
    if (K <= 0) return;
    glp_capture_bf16_rows_kernel<<<K, GLP_THREADS, 0, stream>>>(
        buf, num_streams, dim, d_row_indices, K, static_cast<int>(stream_mode), d_out);
}

void launch_glp_capture_f32_rows(
    const float* buf,
    int width,
    const int* d_row_indices,
    int K,
    float* d_out,
    cudaStream_t stream)
{
    if (K <= 0) return;
    glp_capture_f32_rows_kernel<<<K, GLP_THREADS, 0, stream>>>(
        buf, width, d_row_indices, K, d_out);
}

void launch_glp_bf16_add_inplace(
    __nv_bfloat16* a,
    const __nv_bfloat16* b,
    int64_t n,
    cudaStream_t stream)
{
    if (n <= 0) return;
    int blocks = static_cast<int>((n + 255) / 256);
    glp_bf16_add_inplace_kernel<<<blocks, 256, 0, stream>>>(a, b, n);
}

void launch_glp_apply_graph_rows(
    __nv_bfloat16* buf,
    int num_streams, int dim,
    int total_rows,
    const GlpGraphBatch* d_batch,
    int layer_idx,
    GlpHookSite site,
    cudaStream_t stream)
{
    if (total_rows <= 0 || !d_batch || layer_idx < 0 || layer_idx >= GlpGraphBatch::MAX_LAYERS) return;
    glp_apply_graph_rows_kernel<<<total_rows, GLP_THREADS, 0, stream>>>(
        buf, num_streams, dim, total_rows, d_batch, layer_idx, static_cast<int>(site));
}

} // namespace nc
