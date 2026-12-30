#include "nc_engine.h"
#include "nc_glp.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <numeric>
#include <sstream>
#include <unordered_set>

namespace nc {

namespace {

static const char* quant_mode_name(WeightQuantMode m) {
    switch (m) {
        case WeightQuantMode::BF16:  return "bf16";
        case WeightQuantMode::MXFP8: return "mxfp8";
        case WeightQuantMode::MXFP4: return "mxfp4";
        case WeightQuantMode::FITQ2: return "fitq2";
        default:                     return "unknown";
    }
}

static std::string site_to_name(GlpHookSite s) {
    switch (s) {
        case GlpHookSite::RESIDUAL_POST:     return "residual_stream_post_layer";
        case GlpHookSite::ATTN_PRE_RESIDUAL: return "attn_out_pre_residual";
        case GlpHookSite::FFN_PRE_RESIDUAL:  return "ffn_out_pre_residual";
        default:                             return "residual_stream_post_layer";
    }
}

static bool plan_wants_site(const DiagCapturePlan* plan, int bi, GlpHookSite site) {
    if (!plan || !plan->wants_layer(bi)) return false;
    switch (site) {
        case GlpHookSite::RESIDUAL_POST:     return plan->want_residual;
        case GlpHookSite::ATTN_PRE_RESIDUAL: return plan->want_attn;
        case GlpHookSite::FFN_PRE_RESIDUAL:  return plan->want_ffn;
        default:                             return false;
    }
}

} // namespace

void NemoChonkEngine::init_glp_metadata() {
    std::ostringstream spec;
    spec << "gdp=" << quant_mode_name(weights_.rt.gdp_quant)
         << ",trunk=" << quant_mode_name(weights_.rt.trunk_quant)
         << ",lm_head=" << quant_mode_name(weights_.rt.lm_head_quant)
         << ",tp=" << weights_.rt.tp_world
         << ",mode=" << prefill_numeric_mode_tag_;
    quant_spec_   = spec.str();
    kv_quant_str_ = weights_.cfg.dsa_fp8_kv_cache ? "fp8" : "bf16";

    std::string blob = quant_spec_ + "|" + kv_quant_str_ + "|" + weights_.rt.model_dir + "|";
    for (const char* fname : {"params.json", "consolidated.safetensors.index.json"}) {
        std::ifstream ifs(weights_.rt.model_dir + "/" + fname, std::ios::binary);
        if (ifs) {
            std::ostringstream ss;
            ss << ifs.rdbuf();
            blob += ss.str();
        }
    }
    quant_sha256_ = glp_sha256_hex(blob.data(), blob.size());
}

int NemoChonkEngine::compute_two_stage_gate_pos(const std::vector<int>& prompt_ids) {
    int n = static_cast<int>(prompt_ids.size());
    if (n <= 0) return -1;
    // Tekken v15 special token IDs: [/INST]=4, [THINK]=34, [/THINK]=35
    int last_inst_end = -1;
    for (int i = n - 1; i >= 0; --i) {
        if (prompt_ids[i] == 4) { last_inst_end = i; break; }
    }
    if (last_inst_end >= 0 && last_inst_end + 1 < n) {
        int open_pos = -1, close_pos = -1;
        for (int i = last_inst_end + 1; i < n; ++i) {
            if (prompt_ids[i] == 34 && open_pos < 0) open_pos = i;
            else if (prompt_ids[i] == 35 && open_pos >= 0 && close_pos < 0) { close_pos = i; break; }
        }
        // Non-empty [THINK] ... [/THINK] block at end of assistant turn -> anchor at opening [THINK]
        if (open_pos >= 0 && close_pos > open_pos + 1) {
            return open_pos;
        }
    }
    return n - 1;
}

void NemoChonkEngine::capture_bf16_site_chunk(
    int bi, GlpHookSite site, const __nv_bfloat16* buf,
    int num_streams, int dim, int T, int tok_pos_base)
{
    if (!plan_wants_site(active_capture_, bi, site)) return;
    std::vector<int> local_rows;
    for (int abs_p : active_capture_->abs_positions) {
        if (abs_p >= tok_pos_base && abs_p < tok_pos_base + T) {
            local_rows.push_back(abs_p - tok_pos_base);
        }
    }
    if (local_rows.empty()) return;

    const int K = static_cast<int>(local_rows.size());
    // Sublayer sites (attn_out / ffn_out) are single-stream [T, D]
    GlpStreamConvention eff_mode = (num_streams == 1)
        ? GlpStreamConvention::SINGLE : active_capture_->stream_mode;

    std::vector<int64_t> row_shape;
    int row_floats = dim;
    if (num_streams == 1 || eff_mode == GlpStreamConvention::SINGLE || eff_mode == GlpStreamConvention::MEAN) {
        row_shape  = {dim};
        row_floats = dim;
    } else if (eff_mode == GlpStreamConvention::PER_STREAM) {
        row_shape  = {num_streams, dim};
        row_floats = num_streams * dim;
    } else {
        row_shape  = {num_streams * dim};
        row_floats = num_streams * dim;
    }

    int* d_idx = nullptr;
    float* d_out = nullptr;
    NC_CUDA_CHECK(cudaMalloc(&d_idx, static_cast<size_t>(K) * sizeof(int)));
    NC_CUDA_CHECK(cudaMalloc(&d_out, static_cast<size_t>(K) * row_floats * sizeof(float)));
    NC_CUDA_CHECK(cudaMemcpyAsync(d_idx, local_rows.data(), static_cast<size_t>(K) * sizeof(int),
                                  cudaMemcpyHostToDevice, main_stream_));
    launch_glp_capture_bf16_rows(buf, num_streams, dim, d_idx, K, eff_mode, d_out, main_stream_);

    std::vector<float> host_chunk(static_cast<size_t>(K) * row_floats);
    NC_CUDA_CHECK(cudaMemcpyAsync(host_chunk.data(), d_out, host_chunk.size() * sizeof(float),
                                  cudaMemcpyDeviceToHost, main_stream_));
    NC_CUDA_CHECK(cudaStreamSynchronize(main_stream_));
    cudaFree(d_idx);
    cudaFree(d_out);

    std::string key = "layer." + std::to_string(bi) + "." + site_to_name(site);
    auto& entry = active_capture_->buffers[key];
    entry.row_shape = row_shape;
    entry.data.insert(entry.data.end(), host_chunk.begin(), host_chunk.end());
    entry.rows_written += K;
}

void NemoChonkEngine::capture_router_logits_if_needed(int bi, int T, int slot_idx) {
    if (!active_capture_ || !active_capture_->want_router || !active_capture_->wants_layer(bi)) return;
    const int tok_pos_base = slots_[slot_idx].cur_pos;
    std::vector<int> local_rows;
    for (int abs_p : active_capture_->abs_positions) {
        if (abs_p >= tok_pos_base && abs_p < tok_pos_base + T) {
            local_rows.push_back(abs_p - tok_pos_base);
        }
    }
    if (local_rows.empty()) return;

    const int K = static_cast<int>(local_rows.size());
    const int E = weights_.cfg.moe_num_experts;
    int* d_idx = nullptr;
    float* d_out = nullptr;
    NC_CUDA_CHECK(cudaMalloc(&d_idx, static_cast<size_t>(K) * sizeof(int)));
    NC_CUDA_CHECK(cudaMalloc(&d_out, static_cast<size_t>(K) * E * sizeof(float)));
    NC_CUDA_CHECK(cudaMemcpyAsync(d_idx, local_rows.data(), static_cast<size_t>(K) * sizeof(int),
                                  cudaMemcpyHostToDevice, main_stream_));
    launch_glp_capture_f32_rows(scratch_.moe_router_logits, E, d_idx, K, d_out, main_stream_);

    std::vector<float> host_chunk(static_cast<size_t>(K) * E);
    NC_CUDA_CHECK(cudaMemcpyAsync(host_chunk.data(), d_out, host_chunk.size() * sizeof(float),
                                  cudaMemcpyDeviceToHost, main_stream_));
    NC_CUDA_CHECK(cudaStreamSynchronize(main_stream_));
    cudaFree(d_idx);
    cudaFree(d_out);

    std::string key = "layer." + std::to_string(bi) + ".router_logits";
    auto& entry = active_capture_->buffers[key];
    entry.row_shape = {E};
    entry.data.insert(entry.data.end(), host_chunk.begin(), host_chunk.end());
    entry.rows_written += K;
}

void NemoChonkEngine::apply_glp_site_single(
    int bi, GlpHookSite site, __nv_bfloat16* buf,
    int num_streams, int dim, int T, int slot_idx)
{
    auto& st = slots_[slot_idx];
    const int tok_pos_base = st.cur_pos;
    if (st.active_cv.active() && st.active_cv.cv->hook_site == site) {
        const auto& cv = *st.active_cv.cv;
        // Gate-before-steer ordering invariant (GLP v6)
        if (cv.gate_layer == bi && !st.cv_gate_evaluated &&
            st.cv_gate_pos >= tok_pos_base && st.cv_gate_pos < tok_pos_base + T) {
            launch_glp_eval_gate(
                buf, T, num_streams, dim, st.cv_gate_pos - tok_pos_base,
                cv.d_gate_vec, cv.stream_convention,
                cv.gate_bias, cv.gate_beta, cv.gate_floor, cv.gate_ceil,
                st.d_gate_scale, main_stream_);
            st.cv_gate_evaluated = true;
        }
        if (const auto* ld = cv.find_layer(bi)) {
            launch_glp_apply(
                buf, num_streams, dim, 0, T,
                tok_pos_base, st.cv_steer_from_pos,
                cv, *ld, st.active_cv.effective_alpha,
                (cv.gate_layer >= 0) ? st.d_gate_scale : nullptr,
                main_stream_);
        }
    }
    // Capture-after-apply ordering invariant (Protocol §2.2)
    capture_bf16_site_chunk(bi, site, buf, num_streams, dim, T, tok_pos_base);
}

void NemoChonkEngine::apply_glp_site_lanes(
    int bi, GlpHookSite site, __nv_bfloat16* buf,
    int num_streams, int dim, const SpecLane* lanes, int num_lanes)
{
    for (int l = 0; l < num_lanes; ++l) {
        const auto& ln = lanes[l];
        auto& st = slots_[ln.slot_id];
        if (!st.active_cv.active() || st.active_cv.cv->hook_site != site) continue;
        const auto& cv = *st.active_cv.cv;
        if (cv.gate_layer == bi && !st.cv_gate_evaluated &&
            st.cv_gate_pos >= ln.start_pos && st.cv_gate_pos < ln.start_pos + ln.rows) {
            launch_glp_eval_gate(
                buf + static_cast<size_t>(ln.row0) * num_streams * dim,
                ln.rows, num_streams, dim, st.cv_gate_pos - ln.start_pos,
                cv.d_gate_vec, cv.stream_convention,
                cv.gate_bias, cv.gate_beta, cv.gate_floor, cv.gate_ceil,
                st.d_gate_scale, main_stream_);
            st.cv_gate_evaluated = true;
        }
        if (const auto* ld = cv.find_layer(bi)) {
            launch_glp_apply(
                buf, num_streams, dim, ln.row0, ln.rows,
                ln.start_pos, st.cv_steer_from_pos,
                cv, *ld, st.active_cv.effective_alpha,
                (cv.gate_layer >= 0) ? st.d_gate_scale : nullptr,
                main_stream_);
        }
    }
}

bool NemoChonkEngine::slot_needs_residual_hook(int bi, int slot_idx) const {
    const auto& st = slots_[slot_idx];
    if (st.active_cv.active() &&
        st.active_cv.cv->hook_site == GlpHookSite::RESIDUAL_POST &&
        st.active_cv.cv->touches_layer(bi)) {
        return true;
    }
    return plan_wants_site(active_capture_, bi, GlpHookSite::RESIDUAL_POST);
}

bool NemoChonkEngine::lanes_need_site_hook(int bi, GlpHookSite site, const SpecLane* lanes, int num_lanes) const {
    for (int l = 0; l < num_lanes; ++l) {
        const auto& st = slots_[lanes[l].slot_id];
        if (st.active_cv.active() &&
            st.active_cv.cv->hook_site == site &&
            st.active_cv.cv->touches_layer(bi)) {
            return true;
        }
    }
    return false;
}

bool NemoChonkEngine::lanes_have_any_cv(const SpecLane* lanes, int num_lanes) const {
    for (int l = 0; l < num_lanes; ++l) {
        if (slots_[lanes[l].slot_id].active_cv.active()) return true;
    }
    return false;
}

bool NemoChonkEngine::lanes_glp_graph_eligible(
    const SpecLane* lanes, int num_lanes, int total_rows, uint32_t& site_mask_out) const
{
    site_mask_out = 0;
    const int n_blocks = static_cast<int>(weights_.blocks.size());
    bool any_cv = false;
    for (int l = 0; l < num_lanes; ++l) {
        const auto& st = slots_[lanes[l].slot_id];
        if (!st.active_cv.active()) continue;
        any_cv = true;
        const auto& cv = *st.active_cv.cv;
        // Prompt-latched gate must already have been evaluated during prefill.
        if (cv.gate_layer >= 0 && !st.cv_gate_evaluated) return false;
        if (cv.hook_site == GlpHookSite::RESIDUAL_POST) {
            site_mask_out |= 1u;
        } else if (cv.hook_site == GlpHookSite::ATTN_PRE_RESIDUAL) {
            site_mask_out |= 2u;
        } else {
            // FFN_PRE_RESIDUAL falls back cleanly to eager path
            return false;
        }
    }
    if (!any_cv) return true;
    if (!scratch_.d_glp_graph_batch || !scratch_.h_pin_glp_graph_batch) return false;
    if (n_blocks > GlpGraphBatch::MAX_LAYERS ||
        num_lanes > GlpGraphBatch::MAX_LANES ||
        total_rows > GlpGraphBatch::MAX_ROWS) {
        return false;
    }
    return true;
}

void NemoChonkEngine::upload_glp_graph_batch(
    const SpecLane* lanes, int num_lanes, int total_rows)
{
    const int n_blocks = static_cast<int>(weights_.blocks.size());
    GlpGraphBatch& gb = *scratch_.h_pin_glp_graph_batch;
    const size_t copy_bytes =
        offsetof(GlpGraphBatch, layer_lanes) +
        static_cast<size_t>(n_blocks) * sizeof(gb.layer_lanes[0]);
    std::memset(&gb, 0, copy_bytes);
    for (int r = 0; r < GlpGraphBatch::MAX_ROWS; ++r) {
        gb.row_lane[r] = -1;
    }

    for (int l = 0; l < num_lanes; ++l) {
        const auto& ln = lanes[l];
        for (int i = 0; i < ln.rows; ++i) {
            int r = ln.row0 + i;
            if (r >= 0 && r < total_rows && r < GlpGraphBatch::MAX_ROWS) {
                gb.row_lane[r]    = l;
                gb.row_abs_pos[r] = ln.start_pos + i;
            }
        }
        const auto& st = slots_[ln.slot_id];
        if (!st.active_cv.active()) continue;
        const auto& cv = *st.active_cv.cv;

        gb.lane_active[l]          = 1;
        gb.lane_site[l]            = static_cast<uint8_t>(cv.hook_site);
        gb.lane_conv[l]            = static_cast<uint8_t>(cv.stream_convention);
        gb.lane_mode[l]            = (cv.mode == GlpMode::ADD) ? 1 : 0;
        gb.lane_clamp[l]           = (cv.clamp == GlpClamp::RELU) ? 1 : 0;
        gb.lane_preserve_norm[l]   = cv.preserve_norm ? 1 : 0;
        gb.lane_decode_only[l]     = (cv.apply_scope == GlpApplyScope::DECODE_ONLY) ? 1 : 0;
        gb.lane_rank[l]            = cv.rank;
        gb.lane_steer_from_pos[l]  = st.cv_steer_from_pos;
        gb.lane_effective_alpha[l] = st.active_cv.effective_alpha;
        gb.lane_mod_beta[l]        = cv.mod_beta;
        gb.lane_d_gate_scale[l]    = (cv.gate_layer >= 0) ? st.d_gate_scale : nullptr;

        for (int bi : cv.sorted_layers) {
            if (bi < 0 || bi >= n_blocks) continue;
            const auto* ld = cv.find_layer(bi);
            if (!ld) continue;
            GlpGraphLayerLane& dst = gb.layer_lanes[bi][l];
            dst.d_dir        = ld->d_dir;
            dst.d_probe      = ld->d_probe;
            dst.d_biases     = ld->d_biases;
            dst.d_dir_scales = ld->d_dir_scales;
            dst.d_mod        = ld->d_mod;
            dst.tau          = ld->tau;
            dst.knee         = ld->knee;
            dst.mod_bias     = ld->mod_bias;
            dst.active       = 1;
            gb.layer_any_active[bi] = 1;
        }
    }

    NC_CUDA_CHECK(cudaMemcpyAsync(
        scratch_.d_glp_graph_batch,
        scratch_.h_pin_glp_graph_batch,
        copy_bytes,
        cudaMemcpyHostToDevice,
        main_stream_));
}

void NemoChonkEngine::wide_write_hook_and_read_single(
    int bi,
    __nv_bfloat16* wide_buf,
    const __nv_bfloat16* u1,
    const __nv_bfloat16* u2,
    const __nv_bfloat16* write_logit,
    const __nv_bfloat16* retention_logit,
    const __nv_bfloat16* next_r1_logit,
    const __nv_bfloat16* next_n1_w,
    __nv_bfloat16* next_o1,
    const __nv_bfloat16* next_r2_logit,
    const __nv_bfloat16* next_n2_w,
    __nv_bfloat16* next_o2,
    int T, int slot_idx)
{
    const auto& cfg = weights_.cfg;
    if (!slot_needs_residual_hook(bi, slot_idx)) {
        launch_wide_write_dual_read_rmsnorm(
            wide_buf, u1, u2,
            write_logit, retention_logit, cfg.wide_max_forget,
            next_r1_logit, next_n1_w, next_o1,
            next_r2_logit, next_n2_w, next_o2,
            T, cfg.dim, cfg.num_residual_streams, cfg.norm_eps, main_stream_);
        return;
    }
    // Split write-only -> GLP apply + capture-after-apply -> read next block / final norm
    launch_wide_write_dual_read_rmsnorm(
        wide_buf, u1, u2,
        write_logit, retention_logit, cfg.wide_max_forget,
        nullptr, nullptr, nullptr,
        nullptr, nullptr, nullptr,
        T, cfg.dim, cfg.num_residual_streams, cfg.norm_eps, main_stream_);
    apply_glp_site_single(bi, GlpHookSite::RESIDUAL_POST, wide_buf, cfg.num_residual_streams, cfg.dim, T, slot_idx);
    if (next_r1_logit && next_o1) {
        launch_wide_read_rmsnorm(wide_buf, next_r1_logit, next_n1_w, next_o1,
                                 T, cfg.dim, cfg.num_residual_streams, cfg.norm_eps, main_stream_);
    }
    if (next_r2_logit && next_o2) {
        launch_wide_read_rmsnorm(wide_buf, next_r2_logit, next_n2_w, next_o2,
                                 T, cfg.dim, cfg.num_residual_streams, cfg.norm_eps, main_stream_);
    }
}

void NemoChonkEngine::wide_write_hook_and_read_lanes(
    int bi,
    __nv_bfloat16* wide_buf,
    const __nv_bfloat16* u1,
    const __nv_bfloat16* u2,
    const __nv_bfloat16* write_logit,
    const __nv_bfloat16* retention_logit,
    const __nv_bfloat16* next_r1_logit,
    const __nv_bfloat16* next_n1_w,
    __nv_bfloat16* next_o1,
    const __nv_bfloat16* next_r2_logit,
    const __nv_bfloat16* next_n2_w,
    __nv_bfloat16* next_o2,
    const SpecLane* lanes, int num_lanes, int total_rows)
{
    const auto& cfg = weights_.cfg;
    if (!lanes_need_site_hook(bi, GlpHookSite::RESIDUAL_POST, lanes, num_lanes)) {
        launch_wide_write_dual_read_rmsnorm(
            wide_buf, u1, u2,
            write_logit, retention_logit, cfg.wide_max_forget,
            next_r1_logit, next_n1_w, next_o1,
            next_r2_logit, next_n2_w, next_o2,
            total_rows, cfg.dim, cfg.num_residual_streams, cfg.norm_eps, main_stream_);
        return;
    }
    launch_wide_write_dual_read_rmsnorm(
        wide_buf, u1, u2,
        write_logit, retention_logit, cfg.wide_max_forget,
        nullptr, nullptr, nullptr,
        nullptr, nullptr, nullptr,
        total_rows, cfg.dim, cfg.num_residual_streams, cfg.norm_eps, main_stream_);
    apply_glp_site_lanes(bi, GlpHookSite::RESIDUAL_POST, wide_buf, cfg.num_residual_streams, cfg.dim, lanes, num_lanes);
    if (next_r1_logit && next_o1) {
        launch_wide_read_rmsnorm(wide_buf, next_r1_logit, next_n1_w, next_o1,
                                 total_rows, cfg.dim, cfg.num_residual_streams, cfg.norm_eps, main_stream_);
    }
    if (next_r2_logit && next_o2) {
        launch_wide_read_rmsnorm(wide_buf, next_r2_logit, next_n2_w, next_o2,
                                 total_rows, cfg.dim, cfg.num_residual_streams, cfg.norm_eps, main_stream_);
    }
}

bool NemoChonkEngine::execute_diag_capture(
    const std::vector<std::vector<int>>& prompt_ids_list,
    const std::vector<int>& layers,
    const std::vector<std::string>& sites,
    const std::vector<std::vector<int>>& positions_per_prompt,
    bool squeeze_pos,
    GlpStreamConvention stream_mode,
    const ResolvedControlVector& cv,
    const std::string& out_safetensors_path,
    const std::string& position_str,
    const std::string& stream_mode_str,
    double& elapsed_ms_out,
    std::string& err_out)
{
    auto task = std::make_shared<DiagTask>();
    task->kind                 = DiagTask::Kind::CAPTURE;
    task->prompt_ids_list      = prompt_ids_list;
    task->layers               = layers;
    task->sites                = sites;
    task->positions_per_prompt = positions_per_prompt;
    task->squeeze_pos          = squeeze_pos;
    task->stream_mode          = stream_mode;
    task->cv                   = cv;
    task->out_safetensors_path = out_safetensors_path;
    task->position_str         = position_str;
    task->stream_mode_str      = stream_mode_str;

    auto fut = task->done_promise.get_future();
    {
        std::lock_guard<std::mutex> lk(queue_mu_);
        diag_queue_.push_back(task);
    }
    queue_cv_.notify_one();
    fut.wait();

    elapsed_ms_out = task->elapsed_ms;
    err_out        = task->error;
    return task->ok;
}

bool NemoChonkEngine::execute_diag_logprobs(
    const std::vector<int>& full_ids,
    int prompt_len,
    const std::vector<int>& scored_positions,
    const std::vector<int>& scored_token_ids,
    int top_k,
    const std::vector<std::vector<int>>& target_token_ids,
    const ResolvedControlVector& cv,
    int gate_pos,
    int steer_from_pos,
    std::string& json_out,
    std::string& err_out,
    const std::vector<ImageInput>& images)
{
    auto task = std::make_shared<DiagTask>();
    task->kind             = DiagTask::Kind::LOGPROBS;
    task->full_ids         = full_ids;
    task->prompt_len       = prompt_len;
    task->scored_positions = scored_positions;
    task->scored_token_ids = scored_token_ids;
    task->top_k            = top_k;
    task->target_token_ids = target_token_ids;
    task->cv               = cv;
    task->gate_pos         = gate_pos;
    task->steer_from_pos   = steer_from_pos;
    task->images           = images;

    auto fut = task->done_promise.get_future();
    {
        std::lock_guard<std::mutex> lk(queue_mu_);
        diag_queue_.push_back(task);
    }
    queue_cv_.notify_one();
    fut.wait();

    json_out = task->json_out;
    err_out  = task->error;
    return task->ok;
}

void NemoChonkEngine::process_one_diag_task(const std::shared_ptr<DiagTask>& task, int diag_slot) {
    auto t0 = std::chrono::steady_clock::now();
    const auto& cfg = weights_.cfg;
    auto& st = slots_[diag_slot];
    const int max_chunk = std::max(1, weights_.rt.max_batch_tokens);

    diag_deterministic_ = true;
    set_moe_deterministic_mode(true);
    struct DiagDetGuard {
        bool& flag;
        ~DiagDetGuard() { flag = false; set_moe_deterministic_mode(false); }
    } det_guard{diag_deterministic_};
    auto cleanup_slot = [&]() {
        active_capture_ = nullptr;
        st.active_cv = ResolvedControlVector{};
        st.cv_gate_evaluated = false;
        st.cv_gate_pos = -1;
        st.cv_steer_from_pos = 0;
        if (paged_kv_enabled_) {
            kv_pool_.release_slot(diag_slot);
            tp_sync_slot_table(diag_slot, 0, main_stream_);
        }
        st.reset(main_stream_);
        NC_CUDA_CHECK(cudaStreamSynchronize(main_stream_));
    };

    try {
        if (task->kind == DiagTask::Kind::CAPTURE) {
            const int n_blocks = static_cast<int>(weights_.blocks.size());
            std::vector<uint8_t> lmask(static_cast<size_t>(n_blocks), 0);
            if (task->layers.empty()) {
                std::fill(lmask.begin(), lmask.end(), uint8_t(1));
            } else {
                for (int L : task->layers) {
                    if (L < 0 || L >= n_blocks) {
                        task->ok = false;
                        task->error = "Layer index " + std::to_string(L) + " out of bounds [0, " + std::to_string(n_blocks) + ")";
                        task->done_promise.set_value();
                        return;
                    }
                    lmask[L] = 1;
                }
            }

            bool want_res = false, want_attn = false, want_ffn = false, want_router = false;
            for (const auto& s : task->sites) {
                if (s == "residual_stream_post_layer") want_res = true;
                else if (s == "attn_out_pre_residual") want_attn = true;
                else if (s == "ffn_out_pre_residual")  want_ffn = true;
                else if (s == "router_logits")         want_router = true;
                else {
                    task->ok = false;
                    task->error = "Unsupported capture site: " + s;
                    task->done_promise.set_value();
                    return;
                }
            }

            std::vector<std::tuple<std::string, std::vector<int64_t>, std::vector<float>>> out_tensors;
            std::ostringstream tc_json;
            tc_json << "[";

            for (size_t p_idx = 0; p_idx < task->prompt_ids_list.size(); ++p_idx) {
                const auto& pids = task->prompt_ids_list[p_idx];
                const int T_tot = static_cast<int>(pids.size());
                if (p_idx > 0) tc_json << ",";
                tc_json << T_tot;
                if (T_tot <= 0) {
                    task->ok = false;
                    task->error = "Empty prompt in capture request";
                    cleanup_slot();
                    task->done_promise.set_value();
                    return;
                }

                if (paged_kv_enabled_) {
                    kv_pool_.release_slot(diag_slot);
                    if (!ensure_slot_kv_pages(diag_slot, T_tot + 2, main_stream_)) {
                        task->ok = false;
                        task->error = "Insufficient KV cache pages for diagnostic capture";
                        cleanup_slot();
                        task->done_promise.set_value();
                        return;
                    }
                }
                st.reset(main_stream_);
                st.active_cv         = task->cv;
                st.cv_steer_from_pos = T_tot - 1;
                st.cv_gate_pos       = compute_two_stage_gate_pos(pids);
                st.cv_gate_evaluated = false;
                if (st.d_gate_scale) {
                    float one = 1.0f;
                    NC_CUDA_CHECK(cudaMemcpyAsync(st.d_gate_scale, &one, sizeof(float), cudaMemcpyHostToDevice, main_stream_));
                }

                DiagCapturePlan plan;
                plan.active        = true;
                plan.want_residual = want_res;
                plan.want_attn     = want_attn;
                plan.want_ffn      = want_ffn;
                plan.want_router   = want_router;
                plan.layer_mask    = lmask;
                plan.stream_mode   = task->stream_mode;
                plan.abs_positions = task->positions_per_prompt[p_idx];
                plan.squeeze_pos   = task->squeeze_pos;
                active_capture_    = &plan;

                for (int pos = 0; pos < T_tot; pos += max_chunk) {
                    int cur_len = std::min(max_chunk, T_tot - pos);
                    NC_CUDA_CHECK(cudaMemcpyAsync(
                        scratch_.d_tokens, pids.data() + pos,
                        static_cast<size_t>(cur_len) * sizeof(int),
                        cudaMemcpyHostToDevice, main_stream_));
                    forward_trunk(scratch_.d_tokens, cur_len, false, scratch_.final_hidden, nullptr, nullptr, diag_slot);
                }
                NC_CUDA_CHECK(cudaStreamSynchronize(main_stream_));
                active_capture_ = nullptr;

                for (auto& kv : plan.buffers) {
                    std::string full_key = "p" + std::to_string(p_idx) + "." + kv.first;
                    std::vector<int64_t> shape;
                    if (!plan.squeeze_pos || kv.second.rows_written != 1) {
                        shape.push_back(static_cast<int64_t>(kv.second.rows_written));
                    }
                    for (int64_t d : kv.second.row_shape) shape.push_back(d);
                    out_tensors.emplace_back(std::move(full_key), std::move(shape), std::move(kv.second.data));
                }
            }
            tc_json << "]";

            auto t1 = std::chrono::steady_clock::now();
            task->elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

            std::map<std::string, std::string> meta;
            meta["quant_sha256"]   = quant_sha256_;
            meta["kv_cache_quant"] = kv_quant_str_;
            meta["stream_mode"]    = task->stream_mode_str;
            meta["position"]       = task->position_str;
            meta["token_counts"]   = tc_json.str();
            {
                std::ostringstream ms;
                ms << std::fixed << std::setprecision(2) << task->elapsed_ms;
                meta["elapsed_ms"] = ms.str();
            }

            std::string werr;
            if (!write_safetensors_file(task->out_safetensors_path, out_tensors, meta, werr)) {
                task->ok = false;
                task->error = werr;
            } else {
                task->ok = true;
            }
            cleanup_slot();
            task->done_promise.set_value();
            return;
        }

        // ---- LOGPROBS ----
        const int T_tot = static_cast<int>(task->full_ids.size());
        const int M     = static_cast<int>(task->scored_positions.size());
        if (T_tot <= 0 || M <= 0) {
            task->ok = false;
            task->error = "Empty prompt or no scored positions";
            task->done_promise.set_value();
            return;
        }

        if (paged_kv_enabled_) {
            kv_pool_.release_slot(diag_slot);
            if (!ensure_slot_kv_pages(diag_slot, T_tot + 2, main_stream_)) {
                task->ok = false;
                task->error = "Insufficient KV cache pages for diagnostic logprobs";
                cleanup_slot();
                task->done_promise.set_value();
                return;
            }
        }
        st.reset(main_stream_);
        st.active_cv         = task->cv;
        st.cv_steer_from_pos = task->steer_from_pos;
        st.cv_gate_pos       = task->gate_pos;
        st.cv_gate_evaluated = false;
        if (st.d_gate_scale) {
            float one = 1.0f;
            NC_CUDA_CHECK(cudaMemcpyAsync(st.d_gate_scale, &one, sizeof(float), cudaMemcpyHostToDevice, main_stream_));
        }

        const int D = cfg.dim;
        const int V = cfg.vocab_size;

        __nv_bfloat16* d_all_img_embeds = nullptr;
        int* d_img_embed_idx_full = nullptr;
        struct VisionGuard {
            __nv_bfloat16*& embeds;
            int*& idx;
            cudaStream_t stream;
            ~VisionGuard() {
                if (embeds || idx) {
                    cudaStreamSynchronize(stream);
                }
                if (idx) { cudaFree(idx); idx = nullptr; }
                if (embeds) { cudaFree(embeds); embeds = nullptr; }
            }
        } vision_guard{d_all_img_embeds, d_img_embed_idx_full, main_stream_};

        if (!task->images.empty()) {
            if (!has_vision_) {
                task->ok = false;
                task->error = "Vision encoder is not loaded on this engine";
                cleanup_slot();
                task->done_promise.set_value();
                return;
            }
            const auto& vc = vision_cfg_;
            int total_img_tokens = 0;
            for (const auto& img : task->images) {
                int h_m = (img.height / vc.patch_size) / vc.spatial_merge_size;
                int w_m = (img.width  / vc.patch_size) / vc.spatial_merge_size;
                total_img_tokens += h_m * w_m;
            }
            if (total_img_tokens > 0) {
                NC_CUDA_CHECK(cudaMalloc(
                    &d_all_img_embeds,
                    static_cast<size_t>(total_img_tokens) * D * sizeof(__nv_bfloat16)));
                int offset = 0;
                for (const auto& img : task->images) {
                    int n_m = ((img.height / vc.patch_size) / vc.spatial_merge_size) *
                              ((img.width  / vc.patch_size) / vc.spatial_merge_size);
                    if (!encode_vision_image(
                            img,
                            d_all_img_embeds + static_cast<size_t>(offset) * D,
                            main_stream_)) {
                        task->ok = false;
                        task->error = "Vision encoding failed during diag_logprobs";
                        cleanup_slot();
                        task->done_promise.set_value();
                        return;
                    }
                    offset += n_m;
                }
                std::vector<int> h_img_idx(task->full_ids.size(), -1);
                int cur_img_tok = 0;
                for (size_t i = 0; i < task->full_ids.size(); ++i) {
                    if (task->full_ids[i] == vc.image_token_id && cur_img_tok < total_img_tokens) {
                        h_img_idx[i] = cur_img_tok++;
                    }
                }
                NC_CUDA_CHECK(cudaMalloc(&d_img_embed_idx_full, task->full_ids.size() * sizeof(int)));
                NC_CUDA_CHECK(cudaMemcpyAsync(
                    d_img_embed_idx_full, h_img_idx.data(),
                    task->full_ids.size() * sizeof(int),
                    cudaMemcpyHostToDevice, main_stream_));
            }
        }

        __nv_bfloat16* d_scored_h = nullptr;
        NC_CUDA_CHECK(cudaMalloc(&d_scored_h, static_cast<size_t>(M) * D * sizeof(__nv_bfloat16)));

        for (int pos = 0; pos < T_tot; pos += max_chunk) {
            int cur_len = std::min(max_chunk, T_tot - pos);
            NC_CUDA_CHECK(cudaMemcpyAsync(
                scratch_.d_tokens, task->full_ids.data() + pos,
                static_cast<size_t>(cur_len) * sizeof(int),
                cudaMemcpyHostToDevice, main_stream_));
            const int* chunk_img_idx = d_img_embed_idx_full ? (d_img_embed_idx_full + pos) : nullptr;
            forward_trunk(scratch_.d_tokens, cur_len, false, scratch_.final_hidden,
                          chunk_img_idx, d_all_img_embeds, diag_slot);
            for (int mi = 0; mi < M; ++mi) {
                int sp = task->scored_positions[mi];
                if (sp >= pos && sp < pos + cur_len) {
                    int rel = sp - pos;
                    NC_CUDA_CHECK(cudaMemcpyAsync(
                        d_scored_h + static_cast<size_t>(mi) * D,
                        scratch_.final_hidden + static_cast<size_t>(rel) * D,
                        static_cast<size_t>(D) * sizeof(__nv_bfloat16),
                        cudaMemcpyDeviceToDevice, main_stream_));
                }
            }
        }
        // vision_guard synchronizes and frees d_all_img_embeds / d_img_embed_idx_full on scope exit

        const int lbatch_cap = std::max(1, scratch_.max_logits_rows);
        std::vector<float> h_logits(static_cast<size_t>(std::min(M, lbatch_cap)) * V);

        struct PosOut {
            int token_id = 0;
            double token_lp = 0.0;
            std::vector<int> top_ids;
            std::vector<double> top_lps;
        };
        std::vector<PosOut> results(static_cast<size_t>(M));
        double sum_nll = 0.0;

        for (int b0 = 0; b0 < M; b0 += lbatch_cap) {
            int bn = std::min(lbatch_cap, M - b0);
            run_lm_head_logits(d_scored_h + static_cast<size_t>(b0) * D, bn, false, 2, 0);
            NC_CUDA_CHECK(cudaMemcpyAsync(
                h_logits.data(), scratch_.logits_f32,
                static_cast<size_t>(bn) * V * sizeof(float),
                cudaMemcpyDeviceToHost, main_stream_));
            NC_CUDA_CHECK(cudaStreamSynchronize(main_stream_));

            for (int bi = 0; bi < bn; ++bi) {
                const int mi = b0 + bi;
                const float* row = h_logits.data() + static_cast<size_t>(bi) * V;

                // Exact float64 log_softmax
                double max_v = -1e300;
                int argmax_id = 0;
                for (int v = 0; v < V; ++v) {
                    double lv = static_cast<double>(row[v]);
                    if (lv > max_v) { max_v = lv; argmax_id = v; }
                }
                double sum_exp = 0.0;
                for (int v = 0; v < V; ++v) {
                    sum_exp += std::exp(static_cast<double>(row[v]) - max_v);
                }
                double lse = max_v + std::log(sum_exp);

                int raw_tid = task->scored_token_ids[mi];
                int eval_tid = (raw_tid >= 0 && raw_tid < V) ? raw_tid : argmax_id;
                double tlp = static_cast<double>(row[eval_tid]) - lse;
                sum_nll += -tlp;

                PosOut po;
                po.token_id = (raw_tid >= 0 && raw_tid < V) ? raw_tid : -1;
                po.token_lp = tlp;

                // Check fixed-support target_token_ids
                std::vector<int> custom_ids;
                if (!task->target_token_ids.empty()) {
                    const auto& raw_row = (mi < static_cast<int>(task->target_token_ids.size()))
                        ? task->target_token_ids[mi] : task->target_token_ids.back();
                    std::unordered_set<int> seen;
                    for (int cid : raw_row) {
                        if (cid >= 0 && cid < V && seen.insert(cid).second) {
                            custom_ids.push_back(cid);
                        }
                    }
                }

                if (!custom_ids.empty()) {
                    po.top_ids = custom_ids;
                    po.top_lps.reserve(custom_ids.size());
                    for (int cid : custom_ids) {
                        po.top_lps.push_back(static_cast<double>(row[cid]) - lse);
                    }
                } else {
                    int k = std::max(1, std::min(task->top_k, V));
                    std::vector<std::pair<float, int>> top;
                    top.reserve(static_cast<size_t>(k) + 1);
                    for (int v = 0; v < V; ++v) {
                        float lv = row[v];
                        if (static_cast<int>(top.size()) < k) {
                            top.emplace_back(lv, v);
                            if (static_cast<int>(top.size()) == k) {
                                std::make_heap(top.begin(), top.end(),
                                               [](const auto& a, const auto& b) { return a.first > b.first; });
                            }
                        } else if (lv > top.front().first) {
                            std::pop_heap(top.begin(), top.end(),
                                          [](const auto& a, const auto& b) { return a.first > b.first; });
                            top.back() = {lv, v};
                            std::push_heap(top.begin(), top.end(),
                                           [](const auto& a, const auto& b) { return a.first > b.first; });
                        }
                    }
                    std::sort(top.begin(), top.end(),
                              [](const auto& a, const auto& b) { return a.first > b.first; });
                    po.top_ids.reserve(top.size());
                    po.top_lps.reserve(top.size());
                    for (const auto& kv : top) {
                        po.top_ids.push_back(kv.second);
                        po.top_lps.push_back(static_cast<double>(kv.first) - lse);
                    }
                }
                results[mi] = std::move(po);
            }
        }
        cudaFree(d_scored_h);

        auto t1 = std::chrono::steady_clock::now();
        double elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        double mean_nll = sum_nll / std::max(1, M);

        std::ostringstream os;
        os << std::setprecision(10);
        os << "{\"num_tokens\":" << M
           << ",\"mean_nll\":" << mean_nll
           << ",\"elapsed_ms\":" << elapsed_ms
           << ",\"positions\":[";
        for (int mi = 0; mi < M; ++mi) {
            if (mi) os << ",";
            const auto& r = results[mi];
            os << "{\"token_id\":" << r.token_id
               << ",\"token_logprob\":" << r.token_lp
               << ",\"top_k_ids\":[";
            for (size_t j = 0; j < r.top_ids.size(); ++j) {
                if (j) os << ",";
                os << r.top_ids[j];
            }
            os << "],\"top_k_logprobs\":[";
            for (size_t j = 0; j < r.top_lps.size(); ++j) {
                if (j) os << ",";
                os << r.top_lps[j];
            }
            os << "]}";
        }
        os << "]}";
        task->json_out   = os.str();
        task->elapsed_ms = elapsed_ms;
        task->ok         = true;
        cleanup_slot();
        task->done_promise.set_value();
    } catch (const std::exception& ex) {
        task->ok = false;
        task->error = ex.what();
        cleanup_slot();
        task->done_promise.set_value();
    }
}

} // namespace nc
