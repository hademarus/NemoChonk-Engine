#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace nc {

enum class GlpMode : uint8_t {
    PROJECT = 0,
    ADD     = 1,
};

enum class GlpClamp : uint8_t {
    NONE = 0,
    RELU = 1,
};

enum class GlpApplyScope : uint8_t {
    ALL         = 0,
    DECODE_ONLY = 1,
};

enum class GlpStreamConvention : uint8_t {
    SINGLE     = 0,
    MEAN       = 1,
    PER_STREAM = 2,
    CONCAT     = 3,
};

enum class GlpHookSite : uint8_t {
    RESIDUAL_POST    = 0,
    ATTN_PRE_RESIDUAL = 1,
    FFN_PRE_RESIDUAL  = 2,
};

struct GlpLayerDevice {
    int    layer_idx    = -1;
    float* d_dir        = nullptr; // [rank, width] FP32 (unit-normalized for PROJECT)
    float* d_probe      = nullptr; // [rank, width] FP32 (nullable; never re-normalized)
    float* d_biases     = nullptr; // [rank] FP32 (nullable -> zeros)
    float* d_dir_scales = nullptr; // [rank] FP32 (dir_scales[j] * layer_scale)
    float* d_mod        = nullptr; // [width] FP32 (nullable)
    float  layer_scale  = 1.0f;
    float  tau          = 0.0f;
    float  knee         = 0.0f;
    float  mod_bias     = 0.0f;
    bool   has_probe    = false;
    bool   has_mod      = false;
};

struct GlpControlVector {
    std::string         name;
    std::string         layout            = "glp"; // "glp" or "additive"
    int                 spec_version      = 1;
    GlpMode             mode              = GlpMode::PROJECT;
    std::string         hook_point        = "residual_stream_post_layer";
    GlpHookSite         hook_site         = GlpHookSite::RESIDUAL_POST;
    GlpStreamConvention stream_convention = GlpStreamConvention::SINGLE;
    int                 rank              = 1;
    int                 width             = 0; // H for single/mean/per_stream/sublayer, S*H for concat
    int                 model_dim         = 0;
    int                 model_streams     = 1;
    float               alpha_default     = 1.0f;
    GlpClamp            clamp             = GlpClamp::NONE;
    float               clamp_tau         = 0.0f;
    GlpApplyScope       apply_scope       = GlpApplyScope::ALL;
    bool                preserve_norm     = false;
    float               response_knee     = 0.0f;

    // GLP v6 prompt-latched gate (optional)
    int                 gate_layer        = -1;
    float*              d_gate_vec        = nullptr; // [width] FP32
    float               gate_bias         = 0.0f;
    float               gate_beta         = 4.0f;
    float               gate_floor        = 0.05f;
    float               gate_ceil         = 0.95f;

    // GLP v6 per-token modulator
    float               mod_beta          = 1.0f;

    std::string              content_sha256;
    std::string              probe_sha256;
    std::string              runtime_digest;
    std::vector<int>         sorted_layers;
    std::vector<std::string> provenance_warnings;

    std::unordered_map<int, GlpLayerDevice> layers;

    GlpControlVector() = default;
    ~GlpControlVector();
    GlpControlVector(const GlpControlVector&) = delete;
    GlpControlVector& operator=(const GlpControlVector&) = delete;

    const GlpLayerDevice* find_layer(int layer_idx) const {
        auto it = layers.find(layer_idx);
        return (it != layers.end()) ? &it->second : nullptr;
    }

    bool touches_layer(int layer_idx) const {
        return (gate_layer == layer_idx) || (layers.find(layer_idx) != layers.end());
    }
};

struct ResolvedControlVector {
    std::shared_ptr<const GlpControlVector> cv;
    float       alpha_multiplier         = 1.0f; // multiplied onto cv->alpha_default (or absolute override)
    float       effective_alpha          = 1.0f;
    bool        has_alpha_override       = false;
    std::string effective_runtime_digest;

    bool active() const { return cv != nullptr; }
};

// Pure-C++ SHA-256 helper returning lowercase 64-char hex digest.
std::string glp_sha256_hex(const void* data, size_t len);

// Parse, fail-closed validate (GLP spec_version 1..6 + llama.cpp additive), and upload to GPU.
// Returns nullptr and sets `err_out` on any spec violation.
std::shared_ptr<GlpControlVector> load_glp_control_vector(
    const std::string& path,
    const std::string& name,
    int model_num_layers,
    int model_dim,
    int model_num_streams,
    const std::string& model_quant_sha256,
    const std::string& model_kv_quant,
    std::string& err_out);

class ControlVectorRegistry {
public:
    bool register_from_file(
        const std::string& name,
        const std::string& path,
        int model_num_layers,
        int model_dim,
        int model_num_streams,
        const std::string& model_quant_sha256,
        const std::string& model_kv_quant,
        std::shared_ptr<const GlpControlVector>& out_cv,
        std::string& err_out);

    bool remove(const std::string& name);
    bool set_default(const std::string& name, std::string& err_out);
    std::string default_name() const;

    // Resolve "name" or "name:alpha" spec. Empty spec returns empty (stock) with ok=true.
    bool resolve(const std::string& spec, ResolvedControlVector& out, std::string& err_out) const;

    std::vector<std::shared_ptr<const GlpControlVector>> list_all() const;

private:
    mutable std::mutex mu_;
    std::unordered_map<std::string, std::shared_ptr<const GlpControlVector>> vectors_;
    std::string default_name_;
};

// Active per-forward-pass diagnostic capture plan (used strictly inside Tier-2 capture).
struct DiagCapturePlan {
    bool active        = false;
    bool want_residual = false;
    bool want_attn     = false;
    bool want_ffn      = false;
    bool want_router   = false;
    std::vector<uint8_t> layer_mask; // [n_blocks]
    GlpStreamConvention stream_mode = GlpStreamConvention::CONCAT;
    std::vector<int> abs_positions;  // sorted token indices in [0, total_prompt_len)
    bool squeeze_pos   = true;       // true for last_prompt_token / single int; false for all/sample_K

    // Accumulated host tensors keyed by "layer.<L>.<site>" -> (shape, flat fp32 data).
    // For chunked prefill, each chunk appends rows into the corresponding buffer.
    struct CapturedBuf {
        std::vector<int64_t> row_shape; // shape of one position, e.g. [D] or [S, D] or [S*D] or [E]
        std::vector<float>   data;
        int                  rows_written = 0;
    };
    std::map<std::string, CapturedBuf> buffers;

    bool wants_layer(int L) const {
        return active && L >= 0 && L < static_cast<int>(layer_mask.size()) && layer_mask[L] != 0;
    }
};

// Write a standard binary .safetensors file from named FP32 tensors + string metadata.
bool write_safetensors_file(
    const std::string& path,
    const std::vector<std::tuple<std::string, std::vector<int64_t>, std::vector<float>>>& tensors,
    const std::map<std::string, std::string>& metadata,
    std::string& err_out);

// ---- CUDA kernel launchers (implemented in src/kernels/glp_kernels.cu) ----

// Evaluate prompt-latched gate.<L_g> on token row `gate_row` of BF16 `buf` ([T, S, D]) and write
// scalar gate multiplier into `d_gate_scale` (1 float on GPU).
void launch_glp_eval_gate(
    const __nv_bfloat16* buf,
    int T, int num_streams, int dim,
    int gate_row,
    const float* d_gate_vec,
    GlpStreamConvention conv,
    float gate_bias, float gate_beta, float gate_floor, float gate_ceil,
    float* d_gate_scale,
    cudaStream_t stream);

// Apply GLP v1..v6 operator in-place on BF16 `buf` ([T, num_streams, dim]) for rows [row_start, row_end).
// `token_pos_base` is the absolute sequence position of `row_start`; if `apply_scope == DECODE_ONLY`,
// tokens with `abs_pos < steer_from_pos` are skipped bitwise-identically (0 ULP).
// If `d_gate_scale != nullptr` and `*d_gate_scale == 0.0f`, skips bitwise-identically.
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
    cudaStream_t stream);

// Capture selected rows `d_row_indices[0..K-1]` from BF16 `buf` ([T, num_streams, dim]) into FP32 `out`.
void launch_glp_capture_bf16_rows(
    const __nv_bfloat16* buf,
    int num_streams, int dim,
    const int* d_row_indices,
    int K,
    GlpStreamConvention stream_mode,
    float* d_out,
    cudaStream_t stream);

// Capture selected rows `d_row_indices[0..K-1]` from FP32 `buf` ([T, width]) into FP32 `out` ([K, width]).
void launch_glp_capture_f32_rows(
    const float* buf,
    int width,
    const int* d_row_indices,
    int K,
    float* d_out,
    cudaStream_t stream);

// Add BF16 `b` into BF16 `a` in-place (`a[i] = bf16(float(a[i]) + float(b[i]))`) for `n` elements.
void launch_glp_bf16_add_inplace(
    __nv_bfloat16* a,
    const __nv_bfloat16* b,
    int64_t n,
    cudaStream_t stream);

// ---- Graph-safe static per-row/per-lane GLP descriptor table ----
// Allocated once in device scratchpad and updated via a single H2D memcpy before
// `cudaGraphLaunch`, allowing both pure-steered and mixed stock+steered batches to
// replay inside captured decode CUDA graphs with 0-ULP no-op on stock lanes.
struct GlpGraphLayerLane {
    const float* d_dir;
    const float* d_probe;
    const float* d_biases;
    const float* d_dir_scales;
    const float* d_mod;
    float        tau;
    float        knee;
    float        mod_bias;
    uint8_t      active;
    uint8_t      _pad[3];
};

struct GlpGraphBatch {
    static constexpr int MAX_LAYERS = 64;
    static constexpr int MAX_LANES  = 8;
    static constexpr int MAX_ROWS   = 32;

    int32_t row_lane[MAX_ROWS];
    int32_t row_abs_pos[MAX_ROWS];

    uint8_t lane_active[MAX_LANES];
    uint8_t lane_site[MAX_LANES];          // GlpHookSite
    uint8_t lane_conv[MAX_LANES];          // GlpStreamConvention
    uint8_t lane_mode[MAX_LANES];          // 0=PROJECT, 1=ADD
    uint8_t lane_clamp[MAX_LANES];         // 0=NONE, 1=RELU
    uint8_t lane_preserve_norm[MAX_LANES]; // 0/1
    uint8_t lane_decode_only[MAX_LANES];   // 0/1
    uint8_t _pad_lane[MAX_LANES];

    int32_t      lane_rank[MAX_LANES];
    int32_t      lane_steer_from_pos[MAX_LANES];
    float        lane_effective_alpha[MAX_LANES];
    float        lane_mod_beta[MAX_LANES];
    const float* lane_d_gate_scale[MAX_LANES];

    uint8_t           layer_any_active[MAX_LAYERS];
    GlpGraphLayerLane layer_lanes[MAX_LAYERS][MAX_LANES];
};

void launch_glp_apply_graph_rows(
    __nv_bfloat16* buf,
    int num_streams, int dim,
    int total_rows,
    const GlpGraphBatch* d_batch,
    int layer_idx,
    GlpHookSite site,
    cudaStream_t stream);

} // namespace nc
