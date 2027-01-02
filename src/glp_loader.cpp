#include "nc_glp.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <set>
#include <sstream>

namespace nc {

namespace {

// ---- Self-contained SHA-256 (FIPS 180-4) ----
struct Sha256 {
    uint32_t state[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
    };
    uint64_t total_len = 0;
    uint8_t  buf[64]   = {};
    size_t   buf_len   = 0;

    static inline uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32 - n)); }

    void compress(const uint8_t blk[64]) {
        static constexpr uint32_t K[64] = {
            0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
            0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
            0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
            0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
            0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
            0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
            0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
            0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u,
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (uint32_t(blk[i * 4]) << 24) | (uint32_t(blk[i * 4 + 1]) << 16) |
                   (uint32_t(blk[i * 4 + 2]) << 8) | uint32_t(blk[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
        uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t t1 = h + S1 + ch + K[i] + w[i];
            uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t t2 = S0 + maj;
            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        state[0] += a; state[1] += b; state[2] += c; state[3] += d;
        state[4] += e; state[5] += f; state[6] += g; state[7] += h;
    }

    void update(const void* data, size_t len) {
        const uint8_t* p = static_cast<const uint8_t*>(data);
        total_len += len;
        if (buf_len > 0) {
            size_t take = std::min(len, 64 - buf_len);
            std::memcpy(buf + buf_len, p, take);
            buf_len += take;
            p += take;
            len -= take;
            if (buf_len == 64) {
                compress(buf);
                buf_len = 0;
            }
        }
        while (len >= 64) {
            compress(p);
            p += 64;
            len -= 64;
        }
        if (len > 0) {
            std::memcpy(buf, p, len);
            buf_len = len;
        }
    }

    void update_str(const std::string& s) { update(s.data(), s.size()); }

    std::string hex() {
        uint64_t bit_len = total_len * 8ULL;
        uint8_t pad = 0x80;
        update(&pad, 1);
        uint8_t zero = 0x00;
        while (buf_len != 56) update(&zero, 1);
        uint8_t len_be[8];
        for (int i = 0; i < 8; ++i) len_be[i] = static_cast<uint8_t>((bit_len >> (56 - 8 * i)) & 0xffu);
        update(len_be, 8);
        std::ostringstream os;
        os << std::hex << std::setfill('0');
        for (int i = 0; i < 8; ++i) os << std::setw(8) << state[i];
        return os.str();
    }
};

// ---- GGUF v2/v3 Reader ----
enum class GgufType : uint32_t {
    UINT8   = 0,
    INT8    = 1,
    UINT16  = 2,
    INT16   = 3,
    UINT32  = 4,
    INT32   = 5,
    FLOAT32 = 6,
    BOOL    = 7,
    STRING  = 8,
    ARRAY   = 9,
    UINT64  = 10,
    INT64   = 11,
    FLOAT64 = 12,
};

struct GgufVal {
    GgufType type = GgufType::UINT32;
    int64_t  i64  = 0;
    uint64_t u64  = 0;
    double   f64  = 0.0;
    bool     b    = false;
    std::string str;
    std::vector<double> f64_arr;
    std::vector<int64_t> i64_arr;
    std::vector<std::string> str_arr;

    bool is_int() const {
        return type == GgufType::UINT8 || type == GgufType::INT8 ||
               type == GgufType::UINT16 || type == GgufType::INT16 ||
               type == GgufType::UINT32 || type == GgufType::INT32 ||
               type == GgufType::UINT64 || type == GgufType::INT64;
    }
    bool is_float() const { return type == GgufType::FLOAT32 || type == GgufType::FLOAT64; }
    bool is_num() const { return is_int() || is_float(); }
    int64_t as_int() const { return is_int() ? i64 : static_cast<int64_t>(f64); }
    double as_double() const { return is_float() ? f64 : static_cast<double>(i64); }
};

struct GgufTensorInfo {
    std::string          name;
    std::vector<uint64_t> dims;
    uint32_t             ggml_type = 0; // 0=F32, 1=F16, 30=BF16
    uint64_t             offset    = 0;
};

struct BinReader {
    const uint8_t* data = nullptr;
    size_t         size = 0;
    size_t         pos  = 0;

    template <typename T>
    bool read(T& out) {
        if (pos + sizeof(T) > size) return false;
        std::memcpy(&out, data + pos, sizeof(T));
        pos += sizeof(T);
        return true;
    }

    bool read_string(std::string& out) {
        uint64_t len = 0;
        if (!read(len)) return false;
        if (len > size - pos) return false;
        out.assign(reinterpret_cast<const char*>(data + pos), static_cast<size_t>(len));
        pos += static_cast<size_t>(len);
        return true;
    }

    bool read_val(GgufType t, GgufVal& v) {
        v = GgufVal{};
        v.type = t;
        switch (t) {
            case GgufType::UINT8:  { uint8_t  x; if (!read(x)) return false; v.u64 = x; v.i64 = x; return true; }
            case GgufType::INT8:   { int8_t   x; if (!read(x)) return false; v.i64 = x; return true; }
            case GgufType::UINT16: { uint16_t x; if (!read(x)) return false; v.u64 = x; v.i64 = x; return true; }
            case GgufType::INT16:  { int16_t  x; if (!read(x)) return false; v.i64 = x; return true; }
            case GgufType::UINT32: { uint32_t x; if (!read(x)) return false; v.u64 = x; v.i64 = x; return true; }
            case GgufType::INT32:  { int32_t  x; if (!read(x)) return false; v.i64 = x; return true; }
            case GgufType::UINT64: { uint64_t x; if (!read(x)) return false; v.u64 = x; v.i64 = static_cast<int64_t>(x); return true; }
            case GgufType::INT64:  { int64_t  x; if (!read(x)) return false; v.i64 = x; return true; }
            case GgufType::FLOAT32:{ float    x; if (!read(x)) return false; v.f64 = x; return true; }
            case GgufType::FLOAT64:{ double   x; if (!read(x)) return false; v.f64 = x; return true; }
            case GgufType::BOOL:   { uint8_t  x; if (!read(x)) return false; v.b = (x != 0); v.i64 = v.b ? 1 : 0; return true; }
            case GgufType::STRING: return read_string(v.str);
            case GgufType::ARRAY: {
                uint32_t elem_t_raw = 0;
                uint64_t count = 0;
                if (!read(elem_t_raw) || !read(count)) return false;
                if (count > 1000000ULL) return false;
                GgufType et = static_cast<GgufType>(elem_t_raw);
                for (uint64_t i = 0; i < count; ++i) {
                    GgufVal ev;
                    if (!read_val(et, ev)) return false;
                    if (ev.is_float()) v.f64_arr.push_back(ev.f64);
                    else if (ev.is_int()) { v.i64_arr.push_back(ev.i64); v.f64_arr.push_back(static_cast<double>(ev.i64)); }
                    else if (et == GgufType::STRING) v.str_arr.push_back(std::move(ev.str));
                }
                return true;
            }
            default: return false;
        }
    }
};

static inline float fp16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t(h & 0x8000u)) << 16;
    uint32_t exp  = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x03ffu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) bits = sign;
        else {
            float f = static_cast<float>(mant) / 1024.0f * std::ldexp(1.0f, -14);
            return sign ? -f : f;
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &bits, 4);
    return out;
}

static inline float bf16_to_f32(uint16_t b) {
    uint32_t bits = uint32_t(b) << 16;
    float out;
    std::memcpy(&out, &bits, 4);
    return out;
}

static bool parse_strict_uint(const std::string& s, int& out) {
    if (s.empty()) return false;
    for (char c : s) if (c < '0' || c > '9') return false;
    try {
        long long v = std::stoll(s);
        if (v < 0 || v > 1000000) return false;
        out = static_cast<int>(v);
        return true;
    } catch (...) {
        return false;
    }
}

static bool parse_strict_float(const std::string& s, double& out) {
    if (s.empty()) return false;
    char* end = nullptr;
    out = std::strtod(s.c_str(), &end);
    if (end == s.c_str() || *end != '\0' || !std::isfinite(out)) return false;
    return true;
}

static std::string trim_ws(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) ++a;
    size_t b = s.size();
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n')) --b;
    return s.substr(a, b - a);
}

static bool parse_layer_float_map(const std::string& raw, std::map<int, double>& out, std::string& err) {
    out.clear();
    std::string s = trim_ws(raw);
    if (s.empty()) return true;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        item = trim_ws(item);
        if (item.empty()) continue;
        auto colon = item.find(':');
        if (colon == std::string::npos) { err = "Malformed layer:value pair '" + item + "'"; return false; }
        int L = -1;
        double val = 0.0;
        if (!parse_strict_uint(trim_ws(item.substr(0, colon)), L) ||
            !parse_strict_float(trim_ws(item.substr(colon + 1)), val)) {
            err = "Invalid layer:value pair '" + item + "'";
            return false;
        }
        out[L] = val;
    }
    return true;
}

static bool parse_layer_biases_map(const std::string& raw, int rank, std::map<int, std::vector<float>>& out, std::string& err) {
    out.clear();
    std::string s = trim_ws(raw);
    if (s.empty()) return true;
    // Support canonical GLP v4 format `L.j:b,L.j:b` (and `L:b` for rank=1) as well as `L:b0|b1;...`
    if (s.find('|') != std::string::npos || s.find(';') != std::string::npos) {
        char entry_delim = (s.find(';') != std::string::npos) ? ';' : ',';
        std::stringstream ss(s);
        std::string item;
        while (std::getline(ss, item, entry_delim)) {
            item = trim_ws(item);
            if (item.empty()) continue;
            auto colon = item.find(':');
            if (colon == std::string::npos) { err = "Malformed glp.layer_biases entry '" + item + "'"; return false; }
            int L = -1;
            if (!parse_strict_uint(trim_ws(item.substr(0, colon)), L)) {
                err = "Invalid layer index in glp.layer_biases '" + item + "'";
                return false;
            }
            std::string vals_str = trim_ws(item.substr(colon + 1));
            std::vector<float> vals;
            std::stringstream vs(vals_str);
            std::string tok;
            while (std::getline(vs, tok, '|')) {
                double v = 0.0;
                if (!parse_strict_float(trim_ws(tok), v)) {
                    err = "Invalid float in glp.layer_biases '" + item + "'";
                    return false;
                }
                vals.push_back(static_cast<float>(v));
            }
            if (static_cast<int>(vals.size()) != rank) {
                err = "glp.layer_biases rank mismatch at layer " + std::to_string(L);
                return false;
            }
            out[L] = std::move(vals);
        }
        return true;
    }

    std::map<int, std::map<int, float>> grouped;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        item = trim_ws(item);
        if (item.empty()) continue;
        auto colon = item.find(':');
        if (colon == std::string::npos) { err = "Malformed glp.layer_biases entry '" + item + "'"; return false; }
        std::string lhs = trim_ws(item.substr(0, colon));
        double val = 0.0;
        if (!parse_strict_float(trim_ws(item.substr(colon + 1)), val)) {
            err = "Invalid float in glp.layer_biases '" + item + "'";
            return false;
        }
        int L = -1, j = 0;
        auto dot = lhs.find('.');
        if (dot != std::string::npos) {
            if (!parse_strict_uint(trim_ws(lhs.substr(0, dot)), L) ||
                !parse_strict_uint(trim_ws(lhs.substr(dot + 1)), j)) {
                err = "Invalid layer.dir key in glp.layer_biases '" + item + "'";
                return false;
            }
        } else {
            if (!parse_strict_uint(lhs, L)) {
                err = "Invalid layer index in glp.layer_biases '" + item + "'";
                return false;
            }
            j = 0;
        }
        if (j < 0 || j >= rank) {
            err = "Direction index " + std::to_string(j) + " out of range for rank=" + std::to_string(rank);
            return false;
        }
        grouped[L][j] = static_cast<float>(val);
    }
    for (const auto& kv : grouped) {
        std::vector<float> vals(static_cast<size_t>(rank), 0.0f);
        for (int j = 0; j < rank; ++j) {
            auto it = kv.second.find(j);
            if (it == kv.second.end()) {
                err = "glp.layer_biases missing direction index " + std::to_string(j) + " at layer " + std::to_string(kv.first);
                return false;
            }
            vals[j] = it->second;
        }
        out[kv.first] = std::move(vals);
    }
    return true;
}

static bool parse_layer_and_dir_suffix(const std::string& suffix, int& L_out, int& j_out) {
    auto dot = suffix.find('.');
    if (dot == std::string::npos) {
        j_out = 0;
        return parse_strict_uint(suffix, L_out);
    }
    if (suffix.find('.', dot + 1) != std::string::npos) return false;
    return parse_strict_uint(suffix.substr(0, dot), L_out) &&
           parse_strict_uint(suffix.substr(dot + 1), j_out) &&
           j_out >= 1;
}

static bool parse_csv_floats(const std::string& raw, std::vector<float>& out, std::string& err) {
    out.clear();
    std::string s = trim_ws(raw);
    if (s.empty()) return true;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        double v = 0.0;
        if (!parse_strict_float(trim_ws(tok), v)) {
            err = "Invalid float '" + tok + "' in CSV";
            return false;
        }
        out.push_back(static_cast<float>(v));
    }
    return true;
}

static bool read_tensor_f32(
    const uint8_t* data_base,
    size_t data_size,
    const GgufTensorInfo& ti,
    std::vector<float>& out,
    std::string& err)
{
    uint64_t nelems = 1;
    for (uint64_t d : ti.dims) nelems *= d;
    if (nelems == 0 || nelems > 100000000ULL) {
        err = "Invalid tensor element count for " + ti.name;
        return false;
    }
    size_t elem_bytes = (ti.ggml_type == 0) ? 4 : ((ti.ggml_type == 1 || ti.ggml_type == 30) ? 2 : 0);
    if (elem_bytes == 0) {
        err = "Unsupported GGUF tensor dtype " + std::to_string(ti.ggml_type) + " for " + ti.name;
        return false;
    }
    if (ti.offset + nelems * elem_bytes > data_size) {
        err = "Tensor " + ti.name + " extends past EOF";
        return false;
    }
    const uint8_t* ptr = data_base + ti.offset;
    out.resize(static_cast<size_t>(nelems));
    if (ti.ggml_type == 0) {
        std::memcpy(out.data(), ptr, static_cast<size_t>(nelems) * 4);
    } else if (ti.ggml_type == 1) {
        for (size_t i = 0; i < nelems; ++i) {
            uint16_t h; std::memcpy(&h, ptr + i * 2, 2);
            out[i] = fp16_to_f32(h);
        }
    } else {
        for (size_t i = 0; i < nelems; ++i) {
            uint16_t b; std::memcpy(&b, ptr + i * 2, 2);
            out[i] = bf16_to_f32(b);
        }
    }
    for (float f : out) {
        if (!std::isfinite(f)) {
            err = "Non-finite value in tensor " + ti.name;
            return false;
        }
    }
    return true;
}

static bool upload_f32(const std::vector<float>& host, float*& dev_out, std::string& err) {
    dev_out = nullptr;
    if (host.empty()) return true;
    size_t bytes = host.size() * sizeof(float);
    cudaError_t ce = cudaMalloc(&dev_out, bytes);
    if (ce != cudaSuccess) {
        err = std::string("cudaMalloc failed: ") + cudaGetErrorString(ce);
        return false;
    }
    ce = cudaMemcpy(dev_out, host.data(), bytes, cudaMemcpyHostToDevice);
    if (ce != cudaSuccess) {
        cudaFree(dev_out);
        dev_out = nullptr;
        err = std::string("cudaMemcpy failed: ") + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

static std::string json_escape_str(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

} // namespace

GlpControlVector::~GlpControlVector() {
    if (d_gate_vec) cudaFree(d_gate_vec);
    for (auto& kv : layers) {
        auto& ld = kv.second;
        if (ld.d_dir)        cudaFree(ld.d_dir);
        if (ld.d_probe)      cudaFree(ld.d_probe);
        if (ld.d_biases)     cudaFree(ld.d_biases);
        if (ld.d_dir_scales) cudaFree(ld.d_dir_scales);
        if (ld.d_mod)        cudaFree(ld.d_mod);
    }
}

std::string glp_sha256_hex(const void* data, size_t len) {
    Sha256 h;
    h.update(data, len);
    return h.hex();
}

std::shared_ptr<GlpControlVector> load_glp_control_vector(
    const std::string& path,
    const std::string& name,
    int model_num_layers,
    int model_dim,
    int model_num_streams,
    const std::string& model_quant_sha256,
    const std::string& model_kv_quant,
    std::string& err_out)
{
    err_out.clear();
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) { err_out = "Cannot open control vector file: " + path; return nullptr; }
    std::streamsize fsize = ifs.tellg();
    if (fsize < 24) { err_out = "File too small to be GGUF: " + path; return nullptr; }
    ifs.seekg(0, std::ios::beg);
    std::vector<uint8_t> raw(static_cast<size_t>(fsize));
    if (!ifs.read(reinterpret_cast<char*>(raw.data()), fsize)) {
        err_out = "Failed reading control vector file: " + path;
        return nullptr;
    }

    BinReader br{raw.data(), raw.size(), 0};
    char magic[4] = {};
    if (!br.read(magic) || std::memcmp(magic, "GGUF", 4) != 0) {
        err_out = "Invalid GGUF magic header";
        return nullptr;
    }
    uint32_t gguf_ver = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (!br.read(gguf_ver) || !br.read(n_tensors) || !br.read(n_kv)) {
        err_out = "Truncated GGUF header";
        return nullptr;
    }
    if (gguf_ver < 2 || gguf_ver > 3) {
        err_out = "Unsupported GGUF version " + std::to_string(gguf_ver);
        return nullptr;
    }
    if (n_tensors == 0 || n_tensors > 100000ULL || n_kv > 100000ULL) {
        err_out = "Invalid GGUF tensor/KV count";
        return nullptr;
    }

    std::map<std::string, GgufVal> kvs;
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key;
        uint32_t vtype = 0;
        if (!br.read_string(key) || !br.read(vtype)) {
            err_out = "Truncated GGUF metadata key";
            return nullptr;
        }
        GgufVal val;
        if (!br.read_val(static_cast<GgufType>(vtype), val)) {
            err_out = "Failed reading GGUF metadata value for key '" + key + "'";
            return nullptr;
        }
        kvs[key] = std::move(val);
    }

    std::vector<GgufTensorInfo> tinfos;
    tinfos.reserve(static_cast<size_t>(n_tensors));
    for (uint64_t i = 0; i < n_tensors; ++i) {
        GgufTensorInfo ti;
        uint32_t n_dims = 0;
        if (!br.read_string(ti.name) || !br.read(n_dims) || n_dims == 0 || n_dims > 4) {
            err_out = "Invalid tensor header in GGUF";
            return nullptr;
        }
        ti.dims.resize(n_dims);
        for (uint32_t d = 0; d < n_dims; ++d) {
            if (!br.read(ti.dims[d])) { err_out = "Truncated tensor dims"; return nullptr; }
        }
        if (!br.read(ti.ggml_type) || !br.read(ti.offset)) {
            err_out = "Truncated tensor type/offset";
            return nullptr;
        }
        tinfos.push_back(std::move(ti));
    }

    uint64_t alignment = 32;
    auto it_align = kvs.find("general.alignment");
    if (it_align != kvs.end() && it_align->second.is_int() && it_align->second.as_int() > 0) {
        alignment = static_cast<uint64_t>(it_align->second.as_int());
    }
    size_t data_offset = ((br.pos + alignment - 1) / alignment) * alignment;
    if (data_offset > raw.size()) {
        err_out = "GGUF tensor data offset exceeds file size";
        return nullptr;
    }
    const uint8_t* data_base = raw.data() + data_offset;
    const size_t data_size   = raw.size() - data_offset;

    bool has_glp_key = false;
    for (const auto& kv : kvs) {
        if (kv.first.rfind("glp.", 0) == 0) { has_glp_key = true; break; }
    }

    auto cv = std::make_shared<GlpControlVector>();
    cv->name          = name;
    cv->model_dim     = model_dim;
    cv->model_streams = model_num_streams;

    std::map<int, std::map<int, const GgufTensorInfo*>> dir_tensors;
    std::map<int, std::map<int, const GgufTensorInfo*>> probe_tensors;
    std::map<int, const GgufTensorInfo*> gate_tensors;
    std::map<int, const GgufTensorInfo*> mod_tensors;

    for (const auto& ti : tinfos) {
        int L = -1, j = 0;
        if (ti.name.rfind("direction.", 0) == 0) {
            if (!parse_layer_and_dir_suffix(ti.name.substr(10), L, j)) {
                err_out = "Invalid direction tensor name: " + ti.name;
                return nullptr;
            }
            dir_tensors[L][j] = &ti;
        } else if (ti.name.rfind("probe.", 0) == 0) {
            if (!parse_layer_and_dir_suffix(ti.name.substr(6), L, j)) {
                err_out = "Invalid probe tensor name: " + ti.name;
                return nullptr;
            }
            probe_tensors[L][j] = &ti;
        } else if (ti.name.rfind("gate.", 0) == 0) {
            if (!parse_strict_uint(ti.name.substr(5), L)) {
                err_out = "Invalid gate tensor name: " + ti.name;
                return nullptr;
            }
            gate_tensors[L] = &ti;
        } else if (ti.name.rfind("mod.", 0) == 0) {
            if (!parse_strict_uint(ti.name.substr(4), L)) {
                err_out = "Invalid mod tensor name: " + ti.name;
                return nullptr;
            }
            mod_tensors[L] = &ti;
        } else {
            err_out = "Unrecognized tensor name in control vector: " + ti.name;
            return nullptr;
        }
    }
    if (dir_tensors.empty()) {
        err_out = "Control vector contains no direction.<L> tensors";
        return nullptr;
    }

    if (!has_glp_key) {
        if (!probe_tensors.empty() || !gate_tensors.empty() || !mod_tensors.empty()) {
            err_out = "Additive layout cannot contain probe/gate/mod tensors without glp.* metadata";
            return nullptr;
        }
        cv->layout = "additive";
        cv->spec_version = 1;
        cv->mode = GlpMode::ADD;
        cv->hook_point = "residual_stream_post_layer";
        cv->hook_site = GlpHookSite::RESIDUAL_POST;
        cv->stream_convention = GlpStreamConvention::SINGLE;
        cv->rank = 1;
        cv->width = model_dim;
        cv->alpha_default = 1.0f;

        Sha256 dir_hash;
        for (const auto& kv : dir_tensors) {
            int L = kv.first;
            if (L < 0 || L >= model_num_layers) {
                err_out = "Layer index " + std::to_string(L) + " out of range";
                return nullptr;
            }
            if (kv.second.size() != 1 || kv.second.find(0) == kv.second.end()) {
                err_out = "Additive layout requires single rank-1 direction." + std::to_string(L);
                return nullptr;
            }
            std::vector<float> vals;
            if (!read_tensor_f32(data_base, data_size, *kv.second.at(0), vals, err_out)) return nullptr;
            if (static_cast<int>(vals.size()) != model_dim) {
                err_out = "Additive tensor width " + std::to_string(vals.size()) + " != model dim " + std::to_string(model_dim);
                return nullptr;
            }
            dir_hash.update(vals.data(), vals.size() * sizeof(float));
            GlpLayerDevice ld;
            ld.layer_idx = L;
            ld.layer_scale = 1.0f;
            if (!upload_f32(vals, ld.d_dir, err_out)) return nullptr;
            std::vector<float> sc = {1.0f};
            if (!upload_f32(sc, ld.d_dir_scales, err_out)) return nullptr;
            cv->layers[L] = ld;
            cv->sorted_layers.push_back(L);
        }
        cv->content_sha256 = dir_hash.hex();
        cv->runtime_digest = glp_sha256_hex(cv->content_sha256.data(), cv->content_sha256.size());
        return cv;
    }

    cv->layout = "glp";

    auto it_mode = kvs.find("glp.mode");
    if (it_mode == kvs.end() || it_mode->second.type != GgufType::STRING) {
        err_out = "Missing required string key glp.mode";
        return nullptr;
    }
    if (it_mode->second.str == "project") cv->mode = GlpMode::PROJECT;
    else if (it_mode->second.str == "add") cv->mode = GlpMode::ADD;
    else { err_out = "Unknown glp.mode: " + it_mode->second.str; return nullptr; }

    auto it_sv = kvs.find("glp.spec_version");
    if (it_sv == kvs.end() || !it_sv->second.is_int()) {
        err_out = "Missing or non-integer glp.spec_version";
        return nullptr;
    }
    int sv = static_cast<int>(it_sv->second.as_int());
    if (sv < 1 || sv > 6) {
        err_out = "Unsupported glp.spec_version=" + std::to_string(sv) + " (supported: 1..6)";
        return nullptr;
    }
    cv->spec_version = sv;

    auto it_hp = kvs.find("glp.hook_point");
    std::string hp = (it_hp != kvs.end() && it_hp->second.type == GgufType::STRING)
        ? it_hp->second.str : "residual_stream_post_layer";
    cv->hook_point = hp;
    if (hp == "residual_stream_post_layer") {
        cv->hook_site = GlpHookSite::RESIDUAL_POST;
    } else if (hp == "attn_out_pre_residual") {
        cv->hook_site = GlpHookSite::ATTN_PRE_RESIDUAL;
    } else if (hp == "ffn_out_pre_residual") {
        cv->hook_site = GlpHookSite::FFN_PRE_RESIDUAL;
    } else if (hp.find("fold") != std::string::npos || hp == "hc_fold_pre_engram") {
        if (sv < 3) { err_out = "Fold hook_point requires spec_version >= 3"; return nullptr; }
        err_out = "Unsupported fold hook_point '" + hp + "' on this architecture";
        return nullptr;
    } else {
        err_out = "Unknown glp.hook_point: " + hp;
        return nullptr;
    }

    auto has_key = [&](const std::string& k) { return kvs.find(k) != kvs.end(); };
    if (sv < 4) {
        for (const char* k4 : {"glp.clamp", "glp.clamp_tau", "glp.layer_taus", "glp.stream_convention",
                               "glp.layer_biases", "glp.probe_sha256", "glp.orientation_margin"}) {
            if (has_key(k4)) { err_out = std::string(k4) + " requires glp.spec_version >= 4"; return nullptr; }
        }
        if (!probe_tensors.empty()) { err_out = "probe.* tensors require glp.spec_version >= 4"; return nullptr; }
    }
    if (sv < 5) {
        if (has_key("glp.apply_scope") || has_key("glp.preserve_norm")) {
            err_out = "Native glp.apply_scope / glp.preserve_norm require glp.spec_version >= 5";
            return nullptr;
        }
    }
    if (sv < 6) {
        for (const char* k6 : {"glp.response_knee", "glp.layer_knees", "glp.gate_layer",
                               "glp.gate_bias", "glp.gate_beta", "glp.gate_floor", "glp.gate_ceil",
                               "glp.mod_biases", "glp.mod_beta"}) {
            if (has_key(k6)) { err_out = std::string(k6) + " requires glp.spec_version >= 6"; return nullptr; }
        }
        if (!gate_tensors.empty() || !mod_tensors.empty()) {
            err_out = "gate.* / mod.* tensors require glp.spec_version >= 6";
            return nullptr;
        }
    }

    std::string sc_str = "single";
    if (has_key("glp.stream_convention")) {
        if (kvs["glp.stream_convention"].type != GgufType::STRING) {
            err_out = "glp.stream_convention must be string";
            return nullptr;
        }
        sc_str = kvs["glp.stream_convention"].str;
    }
    if (sc_str == "single")          cv->stream_convention = GlpStreamConvention::SINGLE;
    else if (sc_str == "mean")       cv->stream_convention = GlpStreamConvention::MEAN;
    else if (sc_str == "per_stream") cv->stream_convention = GlpStreamConvention::PER_STREAM;
    else if (sc_str == "concat")     cv->stream_convention = GlpStreamConvention::CONCAT;
    else { err_out = "Unknown glp.stream_convention: " + sc_str; return nullptr; }

    int expected_width = (cv->hook_site == GlpHookSite::RESIDUAL_POST &&
                          cv->stream_convention == GlpStreamConvention::CONCAT)
        ? (model_num_streams * model_dim) : model_dim;
    cv->width = expected_width;

    if (has_key("glp.n_embd")) {
        if (!kvs["glp.n_embd"].is_int() || kvs["glp.n_embd"].as_int() != expected_width) {
            err_out = "glp.n_embd mismatch: got " + std::to_string(kvs["glp.n_embd"].as_int()) +
                      ", expected " + std::to_string(expected_width);
            return nullptr;
        }
    }

    if (has_key("glp.alpha_default")) {
        if (!kvs["glp.alpha_default"].is_num() || !std::isfinite(kvs["glp.alpha_default"].as_double())) {
            err_out = "Invalid glp.alpha_default";
            return nullptr;
        }
        cv->alpha_default = static_cast<float>(kvs["glp.alpha_default"].as_double());
    }

    if (has_key("glp.clamp")) {
        if (kvs["glp.clamp"].type != GgufType::STRING) { err_out = "glp.clamp must be string"; return nullptr; }
        const std::string& cl = kvs["glp.clamp"].str;
        if (cl == "none") cv->clamp = GlpClamp::NONE;
        else if (cl == "relu") {
            if (cv->mode != GlpMode::PROJECT) { err_out = "glp.clamp=relu requires glp.mode=project"; return nullptr; }
            cv->clamp = GlpClamp::RELU;
        } else { err_out = "Unknown glp.clamp: " + cl; return nullptr; }
    }
    if (has_key("glp.clamp_tau")) {
        if (!kvs["glp.clamp_tau"].is_num() || !std::isfinite(kvs["glp.clamp_tau"].as_double()) ||
            kvs["glp.clamp_tau"].as_double() < 0.0) {
            err_out = "glp.clamp_tau must be finite >= 0.0";
            return nullptr;
        }
        cv->clamp_tau = static_cast<float>(kvs["glp.clamp_tau"].as_double());
    }

    if (has_key("glp.apply_scope")) {
        if (kvs["glp.apply_scope"].type != GgufType::STRING) { err_out = "glp.apply_scope must be string"; return nullptr; }
        const std::string& eff_scope = kvs["glp.apply_scope"].str;
        if (eff_scope == "all") cv->apply_scope = GlpApplyScope::ALL;
        else if (eff_scope == "decode_only") cv->apply_scope = GlpApplyScope::DECODE_ONLY;
        else { err_out = "Unknown glp.apply_scope: " + eff_scope; return nullptr; }
    } else {
        cv->apply_scope = GlpApplyScope::ALL;
    }

    if (has_key("glp.preserve_norm")) {
        if (kvs["glp.preserve_norm"].type != GgufType::BOOL) {
            err_out = "glp.preserve_norm must be strict bool";
            return nullptr;
        }
        cv->preserve_norm = kvs["glp.preserve_norm"].b;
    } else {
        cv->preserve_norm = false;
    }
    if (cv->preserve_norm && cv->mode == GlpMode::ADD) {
        err_out = "glp.preserve_norm=true is invalid with glp.mode=add";
        return nullptr;
    }

    if (has_key("glp.response_knee")) {
        if (!kvs["glp.response_knee"].is_num() || !std::isfinite(kvs["glp.response_knee"].as_double()) ||
            kvs["glp.response_knee"].as_double() < 0.0) {
            err_out = "glp.response_knee must be finite >= 0.0";
            return nullptr;
        }
        if (kvs["glp.response_knee"].as_double() > 0.0) {
            if (cv->mode != GlpMode::PROJECT) {
                err_out = "glp.response_knee > 0 requires glp.mode=project";
                return nullptr;
            }
            if (cv->clamp != GlpClamp::RELU) {
                err_out = "glp.response_knee > 0 requires glp.clamp=relu";
                return nullptr;
            }
        }
        cv->response_knee = static_cast<float>(kvs["glp.response_knee"].as_double());
    }

    int detected_rank = -1;
    std::map<int, std::vector<float>> raw_dirs;
    Sha256 content_sha;

    for (const auto& kv : dir_tensors) {
        int L = kv.first;
        const auto& jmap = kv.second;
        if (L < 0 || L >= model_num_layers) {
            err_out = "direction." + std::to_string(L) + " out of model layer bounds [0, " +
                      std::to_string(model_num_layers) + ")";
            return nullptr;
        }
        int t_rank = 0;
        std::vector<float> vals;
        if (jmap.size() == 1 && jmap.count(0) && jmap.at(0)->dims.size() == 2) {
            const auto& ti = *jmap.at(0);
            int t_width = static_cast<int>(ti.dims[0]);
            t_rank      = static_cast<int>(ti.dims[1]);
            if (t_width != expected_width) {
                err_out = "direction." + std::to_string(L) + " width " + std::to_string(t_width) +
                          " != expected " + std::to_string(expected_width);
                return nullptr;
            }
            if (!read_tensor_f32(data_base, data_size, ti, vals, err_out)) return nullptr;
        } else {
            t_rank = static_cast<int>(jmap.size());
            vals.reserve(static_cast<size_t>(t_rank) * expected_width);
            for (int r = 0; r < t_rank; ++r) {
                auto it_r = jmap.find(r);
                if (it_r == jmap.end()) {
                    err_out = "Missing direction." + std::to_string(L) + (r ? ("." + std::to_string(r)) : "");
                    return nullptr;
                }
                const auto& ti = *it_r->second;
                if (ti.dims.size() != 1 || static_cast<int>(ti.dims[0]) != expected_width) {
                    err_out = ti.name + " must be 1D of width " + std::to_string(expected_width);
                    return nullptr;
                }
                std::vector<float> row;
                if (!read_tensor_f32(data_base, data_size, ti, row, err_out)) return nullptr;
                vals.insert(vals.end(), row.begin(), row.end());
            }
        }
        if (t_rank < 1 || t_rank > 32) {
            err_out = "Invalid rank " + std::to_string(t_rank) + " at layer " + std::to_string(L);
            return nullptr;
        }
        if (detected_rank < 0) detected_rank = t_rank;
        else if (detected_rank != t_rank) {
            err_out = "Inconsistent rank across layers";
            return nullptr;
        }

        content_sha.update(vals.data(), vals.size() * sizeof(float));
        raw_dirs[L] = std::move(vals);
        cv->sorted_layers.push_back(L);
    }
    cv->rank = detected_rank;

    if (cv->rank > 1 && sv < 2) {
        err_out = "rank > 1 requires glp.spec_version >= 2";
        return nullptr;
    }
    if (has_key("glp.rank") && kvs["glp.rank"].as_int() != cv->rank) {
        err_out = "glp.rank metadata mismatch";
        return nullptr;
    }
    if ((has_key("glp.dir_scales") || has_key("glp.layer_scales")) && sv < 2) {
        err_out = "glp.dir_scales / glp.layer_scales require glp.spec_version >= 2";
        return nullptr;
    }

    std::map<int, std::vector<float>> raw_probes;
    Sha256 probe_sha;
    if (probe_tensors.empty() && has_key("glp.probe_sha256")) {
        err_out = "Orphan glp.probe_sha256 metadata with no probe.* tensors";
        return nullptr;
    }
    if (!probe_tensors.empty()) {
        if (cv->mode != GlpMode::PROJECT) {
            err_out = "probe.* tensors require glp.mode=project";
            return nullptr;
        }
        if (probe_tensors.size() != dir_tensors.size()) {
            err_out = "probe.* layer set does not match direction.* layer set";
            return nullptr;
        }
        for (const auto& kv : probe_tensors) {
            int L = kv.first;
            const auto& jmap = kv.second;
            if (dir_tensors.find(L) == dir_tensors.end()) {
                err_out = "probe." + std::to_string(L) + " has no matching direction." + std::to_string(L);
                return nullptr;
            }
            std::vector<float> pvals;
            if (jmap.size() == 1 && jmap.count(0) && jmap.at(0)->dims.size() == 2) {
                const auto& ti = *jmap.at(0);
                if (static_cast<int>(ti.dims[0]) != expected_width || static_cast<int>(ti.dims[1]) != cv->rank) {
                    err_out = "probe." + std::to_string(L) + " shape mismatch";
                    return nullptr;
                }
                if (!read_tensor_f32(data_base, data_size, ti, pvals, err_out)) return nullptr;
            } else {
                if (static_cast<int>(jmap.size()) != cv->rank) {
                    err_out = "probe." + std::to_string(L) + " rank mismatch";
                    return nullptr;
                }
                pvals.reserve(static_cast<size_t>(cv->rank) * expected_width);
                for (int r = 0; r < cv->rank; ++r) {
                    auto it_r = jmap.find(r);
                    if (it_r == jmap.end()) {
                        err_out = "Missing probe." + std::to_string(L) + (r ? ("." + std::to_string(r)) : "");
                        return nullptr;
                    }
                    const auto& ti = *it_r->second;
                    if (ti.dims.size() != 1 || static_cast<int>(ti.dims[0]) != expected_width) {
                        err_out = ti.name + " must be 1D of width " + std::to_string(expected_width);
                        return nullptr;
                    }
                    std::vector<float> row;
                    if (!read_tensor_f32(data_base, data_size, ti, row, err_out)) return nullptr;
                    pvals.insert(pvals.end(), row.begin(), row.end());
                }
            }
            probe_sha.update(pvals.data(), pvals.size() * sizeof(float));
            content_sha.update(pvals.data(), pvals.size() * sizeof(float));
            raw_probes[L] = std::move(pvals);
        }
    }

    std::string calc_probe_sha = probe_tensors.empty() ? "" : probe_sha.hex();
    cv->probe_sha256 = calc_probe_sha;
    if (has_key("glp.probe_sha256")) {
        if (kvs["glp.probe_sha256"].type != GgufType::STRING || kvs["glp.probe_sha256"].str != calc_probe_sha) {
            err_out = "glp.probe_sha256 mismatch";
            return nullptr;
        }
    }

    // Parse and validate v6 gate.* and mod.* tensors before finalizing canonical grouped content_sha256
    std::vector<float> gate_vec_host;
    if (gate_tensors.size() > 1) {
        err_out = "At most one gate.<L> tensor is allowed";
        return nullptr;
    }
    if (!gate_tensors.empty()) {
        if (cv->apply_scope != GlpApplyScope::DECODE_ONLY) {
            err_out = "gate.<L> requires glp.apply_scope=decode_only";
            return nullptr;
        }
        int gl = gate_tensors.begin()->first;
        const auto& gti = *gate_tensors.begin()->second;
        if (gl < 0 || gl >= model_num_layers) {
            err_out = "gate." + std::to_string(gl) + " out of layer bounds";
            return nullptr;
        }
        if (gl > cv->sorted_layers.front()) {
            err_out = "gate." + std::to_string(gl) + " must be <= min(direction.* layers) (" +
                      std::to_string(cv->sorted_layers.front()) + ")";
            return nullptr;
        }
        if (has_key("glp.gate_layer")) {
            if (!kvs["glp.gate_layer"].is_int() || kvs["glp.gate_layer"].as_int() != gl) {
                err_out = "glp.gate_layer does not match gate.<L> tensor";
                return nullptr;
            }
        }
        if (gti.dims.size() != 1 || static_cast<int>(gti.dims[0]) != expected_width) {
            err_out = "gate." + std::to_string(gl) + " must be 1D of width " + std::to_string(expected_width);
            return nullptr;
        }
        if (!read_tensor_f32(data_base, data_size, gti, gate_vec_host, err_out)) return nullptr;
        content_sha.update(gate_vec_host.data(), gate_vec_host.size() * sizeof(float));
        cv->gate_layer = gl;
        for (const char* gk : {"glp.gate_bias", "glp.gate_beta", "glp.gate_floor", "glp.gate_ceil"}) {
            if (has_key(gk) && !kvs[gk].is_num()) {
                err_out = std::string(gk) + " must be numeric";
                return nullptr;
            }
        }
        if (has_key("glp.gate_bias"))  cv->gate_bias  = static_cast<float>(kvs["glp.gate_bias"].as_double());
        if (has_key("glp.gate_beta"))  cv->gate_beta  = static_cast<float>(kvs["glp.gate_beta"].as_double());
        if (has_key("glp.gate_floor")) cv->gate_floor = static_cast<float>(kvs["glp.gate_floor"].as_double());
        if (has_key("glp.gate_ceil"))  cv->gate_ceil  = static_cast<float>(kvs["glp.gate_ceil"].as_double());
        if (!std::isfinite(cv->gate_bias) || !std::isfinite(cv->gate_beta) || cv->gate_beta < 0.0f ||
            !std::isfinite(cv->gate_floor) || !std::isfinite(cv->gate_ceil) ||
            cv->gate_floor < 0.0f || cv->gate_ceil > 1.0f || cv->gate_floor > cv->gate_ceil) {
            err_out = "Invalid glp.gate_* parameters";
            return nullptr;
        }
    } else {
        for (const char* gk : {"glp.gate_layer", "glp.gate_bias", "glp.gate_beta", "glp.gate_floor", "glp.gate_ceil"}) {
            if (has_key(gk)) {
                err_out = std::string("Orphan ") + gk + " metadata without gate.<L> tensor";
                return nullptr;
            }
        }
    }

    std::map<int, std::vector<float>> raw_mods;
    if (mod_tensors.empty()) {
        if (has_key("glp.mod_beta") || has_key("glp.mod_biases")) {
            err_out = "Orphan glp.mod_beta / glp.mod_biases metadata without mod.<L> tensors";
            return nullptr;
        }
    } else {
        if (cv->mode != GlpMode::PROJECT) { err_out = "mod.* tensors require glp.mode=project"; return nullptr; }
        if (has_key("glp.mod_beta")) {
            if (!kvs["glp.mod_beta"].is_num() || !std::isfinite(kvs["glp.mod_beta"].as_double()) ||
                kvs["glp.mod_beta"].as_double() < 0.0) {
                err_out = "Invalid glp.mod_beta";
                return nullptr;
            }
            cv->mod_beta = static_cast<float>(kvs["glp.mod_beta"].as_double());
        }
        for (const auto& kv : mod_tensors) {
            int L = kv.first;
            if (dir_tensors.find(L) == dir_tensors.end()) {
                err_out = "mod." + std::to_string(L) + " must exist in direction.*";
                return nullptr;
            }
            const auto& mti = *kv.second;
            if (mti.dims.size() != 1 || static_cast<int>(mti.dims[0]) != expected_width) {
                err_out = "mod." + std::to_string(L) + " must be 1D of width " + std::to_string(expected_width);
                return nullptr;
            }
            std::vector<float> mvals;
            if (!read_tensor_f32(data_base, data_size, mti, mvals, err_out)) return nullptr;
            content_sha.update(mvals.data(), mvals.size() * sizeof(float));
            raw_mods[L] = std::move(mvals);
        }
    }

    // Canonical grouped glp.content_sha256 = sha256(directions || probes || gate || mod)
    std::string calc_content_sha = content_sha.hex();
    cv->content_sha256 = calc_content_sha;
    if (has_key("glp.content_sha256")) {
        if (kvs["glp.content_sha256"].type != GgufType::STRING) {
            err_out = "glp.content_sha256 must be string";
            return nullptr;
        }
        const std::string& exp = kvs["glp.content_sha256"].str;
        if (exp != calc_content_sha) {
            err_out = "glp.content_sha256 mismatch (file=" + exp.substr(0, 16) +
                      ", calc=" + calc_content_sha.substr(0, 16) + ")";
            return nullptr;
        }
    }

    if (cv->mode == GlpMode::PROJECT && cv->rank > 1) {
        if (!has_key("glp.orthonormal") || kvs["glp.orthonormal"].type != GgufType::BOOL || !kvs["glp.orthonormal"].b) {
            err_out = "rank > 1 project vector requires glp.orthonormal=true";
            return nullptr;
        }
    }
    double max_probe_norm = 0.0;
    for (int L : cv->sorted_layers) {
        auto& dvec = raw_dirs[L];
        if (cv->mode == GlpMode::PROJECT) {
            for (int r = 0; r < cv->rank; ++r) {
                double n2 = 0.0;
                for (int i = 0; i < expected_width; ++i) {
                    double v = static_cast<double>(dvec[static_cast<size_t>(r) * expected_width + i]);
                    n2 += v * v;
                }
                double n = std::sqrt(n2);
                if (n <= 1e-12) {
                    err_out = "Zero-norm direction row at layer " + std::to_string(L);
                    return nullptr;
                }
                for (int i = 0; i < expected_width; ++i) {
                    dvec[static_cast<size_t>(r) * expected_width + i] =
                        static_cast<float>(dvec[static_cast<size_t>(r) * expected_width + i] / n);
                }
            }
            if (cv->rank > 1) {
                for (int r1 = 0; r1 < cv->rank; ++r1) {
                    for (int r2 = r1 + 1; r2 < cv->rank; ++r2) {
                        double dot = 0.0;
                        for (int i = 0; i < expected_width; ++i) {
                            dot += static_cast<double>(dvec[static_cast<size_t>(r1) * expected_width + i]) *
                                   static_cast<double>(dvec[static_cast<size_t>(r2) * expected_width + i]);
                        }
                        if (std::abs(dot) > 1e-3) {
                            err_out = "Non-orthonormal rank>1 rows at layer " + std::to_string(L) +
                                      " (|cos|=" + std::to_string(std::abs(dot)) + " > 1e-3)";
                            return nullptr;
                        }
                    }
                }
            }
            if (!raw_probes.empty()) {
                const auto& pvec = raw_probes[L];
                for (int r1 = 0; r1 < cv->rank; ++r1) {
                    double pn2 = 0.0;
                    for (int i = 0; i < expected_width; ++i) {
                        double w = static_cast<double>(pvec[static_cast<size_t>(r1) * expected_width + i]);
                        pn2 += w * w;
                    }
                    max_probe_norm = std::max(max_probe_norm, std::sqrt(pn2));
                    for (int r2 = 0; r2 < cv->rank; ++r2) {
                        double dot = 0.0;
                        for (int i = 0; i < expected_width; ++i) {
                            dot += static_cast<double>(pvec[static_cast<size_t>(r1) * expected_width + i]) *
                                   static_cast<double>(dvec[static_cast<size_t>(r2) * expected_width + i]);
                        }
                        double target = (r1 == r2) ? 1.0 : 0.0;
                        if (std::abs(dot - target) > 1e-3) {
                            err_out = "Oblique probe biorthogonality violation at layer " + std::to_string(L) +
                                      " (|W V^T - I|=" + std::to_string(std::abs(dot - target)) + " > 1e-3)";
                            return nullptr;
                        }
                    }
                }
            }
        }
    }
    if (max_probe_norm > 4.0) {
        cv->provenance_warnings.push_back(
            "High oblique probe norm (max ||w||_2=" + std::to_string(max_probe_norm) + " > 4.0)");
    }

    std::vector<float> dir_scales(static_cast<size_t>(cv->rank), 1.0f);
    if (has_key("glp.dir_scales")) {
        const auto& v = kvs["glp.dir_scales"];
        if (v.type == GgufType::ARRAY && !v.f64_arr.empty()) {
            if (static_cast<int>(v.f64_arr.size()) != cv->rank) {
                err_out = "glp.dir_scales length != rank";
                return nullptr;
            }
            for (int r = 0; r < cv->rank; ++r) dir_scales[r] = static_cast<float>(v.f64_arr[r]);
        } else if (v.type == GgufType::STRING) {
            if (!parse_csv_floats(v.str, dir_scales, err_out)) return nullptr;
            if (static_cast<int>(dir_scales.size()) != cv->rank) {
                err_out = "glp.dir_scales CSV length != rank";
                return nullptr;
            }
        } else { err_out = "Invalid glp.dir_scales type"; return nullptr; }
    }

    auto check_layer_subset = [&](const std::map<int, double>& mp, const char* kname) -> bool {
        for (const auto& kv : mp) {
            if (dir_tensors.find(kv.first) == dir_tensors.end()) {
                err_out = std::string(kname) + " references layer " + std::to_string(kv.first) + " not in direction.*";
                return false;
            }
        }
        return true;
    };

    std::map<int, double> layer_scales_map, layer_taus_map, layer_knees_map, mod_biases_map;
    std::map<int, std::vector<float>> layer_biases_map;
    if (has_key("glp.layer_scales")) {
        if (kvs["glp.layer_scales"].type != GgufType::STRING ||
            !parse_layer_float_map(kvs["glp.layer_scales"].str, layer_scales_map, err_out) ||
            !check_layer_subset(layer_scales_map, "glp.layer_scales")) return nullptr;
    }
    if (has_key("glp.layer_taus")) {
        if (kvs["glp.layer_taus"].type != GgufType::STRING ||
            !parse_layer_float_map(kvs["glp.layer_taus"].str, layer_taus_map, err_out) ||
            !check_layer_subset(layer_taus_map, "glp.layer_taus")) return nullptr;
        for (const auto& kv : layer_taus_map) {
            if (kv.second < 0.0) { err_out = "Negative tau in glp.layer_taus"; return nullptr; }
        }
    }
    if (has_key("glp.layer_biases")) {
        if (kvs["glp.layer_biases"].type != GgufType::STRING ||
            !parse_layer_biases_map(kvs["glp.layer_biases"].str, cv->rank, layer_biases_map, err_out)) return nullptr;
        for (const auto& kv : layer_biases_map) {
            if (dir_tensors.find(kv.first) == dir_tensors.end()) {
                err_out = "glp.layer_biases references layer not in direction.*";
                return nullptr;
            }
        }
    }
    if (has_key("glp.layer_knees")) {
        if (cv->mode != GlpMode::PROJECT) { err_out = "glp.layer_knees requires glp.mode=project"; return nullptr; }
        if (kvs["glp.layer_knees"].type != GgufType::STRING ||
            !parse_layer_float_map(kvs["glp.layer_knees"].str, layer_knees_map, err_out) ||
            !check_layer_subset(layer_knees_map, "glp.layer_knees")) return nullptr;
        for (const auto& kv : layer_knees_map) {
            if (kv.second < 0.0) { err_out = "Negative knee in glp.layer_knees"; return nullptr; }
            if (kv.second > 0.0 && cv->clamp != GlpClamp::RELU) {
                err_out = "glp.layer_knees > 0 requires glp.clamp=relu";
                return nullptr;
            }
        }
    }
    if (has_key("glp.mod_biases")) {
        if (kvs["glp.mod_biases"].type != GgufType::STRING ||
            !parse_layer_float_map(kvs["glp.mod_biases"].str, mod_biases_map, err_out)) return nullptr;
        for (const auto& kv : mod_biases_map) {
            if (mod_tensors.find(kv.first) == mod_tensors.end()) {
                err_out = "glp.mod_biases references layer " + std::to_string(kv.first) + " without mod.<L> tensor";
                return nullptr;
            }
        }
    }
    if (!gate_vec_host.empty()) {
        if (!upload_f32(gate_vec_host, cv->d_gate_vec, err_out)) return nullptr;
    }

    if (has_key("controlvector.env.quant_sha256") && !model_quant_sha256.empty() &&
        kvs["controlvector.env.quant_sha256"].str != model_quant_sha256) {
        cv->provenance_warnings.push_back("quant_sha256 mismatch vs live server");
    }
    if (has_key("controlvector.env.kv_cache_quant") && !model_kv_quant.empty() &&
        kvs["controlvector.env.kv_cache_quant"].str != model_kv_quant) {
        cv->provenance_warnings.push_back("kv_cache_quant mismatch vs live server");
    }

    Sha256 rth;
    {
        std::ostringstream hdr;
        hdr << "v6|dir=" << cv->content_sha256
            << "|probe=" << cv->probe_sha256
            << "|mode=" << static_cast<int>(cv->mode)
            << "|hp=" << cv->hook_point
            << "|sc=" << static_cast<int>(cv->stream_convention)
            << "|rank=" << cv->rank
            << "|w=" << cv->width
            << "|a=" << std::setprecision(9) << cv->alpha_default
            << "|cl=" << static_cast<int>(cv->clamp)
            << "|tau=" << cv->clamp_tau
            << "|scope=" << static_cast<int>(cv->apply_scope)
            << "|pn=" << (cv->preserve_norm ? 1 : 0)
            << "|knee=" << cv->response_knee
            << "|gl=" << cv->gate_layer
            << "|gb=" << cv->gate_bias << "|" << cv->gate_beta << "|" << cv->gate_floor << "|" << cv->gate_ceil
            << "|mb=" << cv->mod_beta << "|";
        rth.update_str(hdr.str());
    }
    if (!gate_vec_host.empty()) {
        rth.update(gate_vec_host.data(), gate_vec_host.size() * sizeof(float));
    }

    for (int L : cv->sorted_layers) {
        GlpLayerDevice ld;
        ld.layer_idx   = L;
        ld.layer_scale = layer_scales_map.count(L) ? static_cast<float>(layer_scales_map[L]) : 1.0f;
        ld.tau         = layer_taus_map.count(L) ? static_cast<float>(layer_taus_map[L]) : cv->clamp_tau;
        ld.knee        = layer_knees_map.count(L) ? static_cast<float>(layer_knees_map[L]) : cv->response_knee;
        ld.mod_bias    = mod_biases_map.count(L) ? static_cast<float>(mod_biases_map[L]) : 0.0f;

        if (!upload_f32(raw_dirs[L], ld.d_dir, err_out)) return nullptr;

        std::vector<float> eff_ds(static_cast<size_t>(cv->rank));
        for (int r = 0; r < cv->rank; ++r) eff_ds[r] = dir_scales[r] * ld.layer_scale;
        if (!upload_f32(eff_ds, ld.d_dir_scales, err_out)) return nullptr;

        if (raw_probes.count(L)) {
            ld.has_probe = true;
            if (!upload_f32(raw_probes[L], ld.d_probe, err_out)) return nullptr;
        }
        if (layer_biases_map.count(L)) {
            if (!upload_f32(layer_biases_map[L], ld.d_biases, err_out)) return nullptr;
        }
        if (raw_mods.count(L)) {
            ld.has_mod = true;
            if (!upload_f32(raw_mods[L], ld.d_mod, err_out)) return nullptr;
            rth.update(raw_mods[L].data(), raw_mods[L].size() * sizeof(float));
        }

        std::ostringstream lss;
        lss << "L" << L << ":" << std::setprecision(9) << ld.layer_scale << "," << ld.tau << ","
            << ld.knee << "," << ld.mod_bias;
        for (float ds : eff_ds) lss << "," << ds;
        if (layer_biases_map.count(L)) {
            for (float b : layer_biases_map[L]) lss << "," << b;
        }
        lss << ";";
        rth.update_str(lss.str());

        cv->layers[L] = ld;
    }
    cv->runtime_digest = rth.hex();
    return cv;
}

bool ControlVectorRegistry::register_from_file(
    const std::string& name,
    const std::string& path,
    int model_num_layers,
    int model_dim,
    int model_num_streams,
    const std::string& model_quant_sha256,
    const std::string& model_kv_quant,
    std::shared_ptr<const GlpControlVector>& out_cv,
    std::string& err_out)
{
    if (name.empty() || name == "stock" || name.find('@') != std::string::npos || name.find(':') != std::string::npos) {
        err_out = "Invalid control_vector name '" + name + "' (cannot be empty, 'stock', or contain '@' / ':')";
        return false;
    }
    auto loaded = load_glp_control_vector(
        path, name, model_num_layers, model_dim, model_num_streams,
        model_quant_sha256, model_kv_quant, err_out);
    if (!loaded) return false;
    std::lock_guard<std::mutex> lk(mu_);
    vectors_[name] = loaded;
    out_cv = loaded;
    return true;
}

bool ControlVectorRegistry::remove(const std::string& name) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = vectors_.find(name);
    if (it == vectors_.end()) return false;
    vectors_.erase(it);
    if (default_name_ == name) default_name_.clear();
    return true;
}

bool ControlVectorRegistry::set_default(const std::string& name, std::string& err_out) {
    std::lock_guard<std::mutex> lk(mu_);
    if (name.empty()) { default_name_.clear(); return true; }
    if (vectors_.find(name) == vectors_.end()) {
        err_out = "Default control_vector '" + name + "' is not registered";
        return false;
    }
    default_name_ = name;
    return true;
}

std::string ControlVectorRegistry::default_name() const {
    std::lock_guard<std::mutex> lk(mu_);
    return default_name_;
}

bool ControlVectorRegistry::resolve(const std::string& spec, ResolvedControlVector& out, std::string& err_out) const {
    out = ResolvedControlVector{};
    if (spec.empty()) return true;
    std::string base_name = spec;
    bool has_override = false;
    double alpha_ovr = 1.0;
    auto colon = spec.find(':');
    if (colon != std::string::npos) {
        base_name = spec.substr(0, colon);
        if (!parse_strict_float(spec.substr(colon + 1), alpha_ovr)) {
            err_out = "Invalid alpha override in control_vector '" + spec + "'";
            return false;
        }
        has_override = true;
    }
    std::lock_guard<std::mutex> lk(mu_);
    auto it = vectors_.find(base_name);
    if (it == vectors_.end()) {
        err_out = "Unknown control_vector '" + base_name + "'";
        return false;
    }
    out.cv = it->second;
    out.has_alpha_override = has_override;
    if (has_override) {
        out.effective_alpha = static_cast<float>(alpha_ovr);
        std::ostringstream s;
        s << out.cv->runtime_digest << "|ovr_alpha=" << std::setprecision(9) << out.effective_alpha;
        std::string ss = s.str();
        out.effective_runtime_digest = glp_sha256_hex(ss.data(), ss.size());
    } else {
        out.effective_alpha = out.cv->alpha_default;
        out.effective_runtime_digest = out.cv->runtime_digest;
    }
    return true;
}

std::vector<std::shared_ptr<const GlpControlVector>> ControlVectorRegistry::list_all() const {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<std::shared_ptr<const GlpControlVector>> res;
    res.reserve(vectors_.size());
    for (const auto& kv : vectors_) res.push_back(kv.second);
    std::sort(res.begin(), res.end(), [](const auto& a, const auto& b) { return a->name < b->name; });
    return res;
}

bool write_safetensors_file(
    const std::string& path,
    const std::vector<std::tuple<std::string, std::vector<int64_t>, std::vector<float>>>& tensors,
    const std::map<std::string, std::string>& metadata,
    std::string& err_out)
{
    std::ostringstream hdr;
    hdr << "{";
    bool first = true;
    if (!metadata.empty()) {
        hdr << "\"__metadata__\":{";
        bool mf = true;
        for (const auto& kv : metadata) {
            if (!mf) hdr << ",";
            mf = false;
            hdr << "\"" << json_escape_str(kv.first) << "\":\"" << json_escape_str(kv.second) << "\"";
        }
        hdr << "}";
        first = false;
    }
    uint64_t off = 0;
    for (const auto& t : tensors) {
        const auto& tname = std::get<0>(t);
        const auto& shape = std::get<1>(t);
        const auto& data  = std::get<2>(t);
        uint64_t nbytes = static_cast<uint64_t>(data.size()) * sizeof(float);
        if (!first) hdr << ",";
        first = false;
        hdr << "\"" << json_escape_str(tname) << "\":{\"dtype\":\"F32\",\"shape\":[";
        for (size_t i = 0; i < shape.size(); ++i) {
            if (i) hdr << ",";
            hdr << shape[i];
        }
        hdr << "],\"data_offsets\":[" << off << "," << (off + nbytes) << "]}";
        off += nbytes;
    }
    hdr << "}";
    std::string hdr_str = hdr.str();
    while ((hdr_str.size() % 8) != 0) hdr_str.push_back(' ');
    uint64_t hdr_len = static_cast<uint64_t>(hdr_str.size());

    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) { err_out = "Failed to open safetensors output: " + path; return false; }
    ofs.write(reinterpret_cast<const char*>(&hdr_len), 8);
    ofs.write(hdr_str.data(), static_cast<std::streamsize>(hdr_str.size()));
    for (const auto& t : tensors) {
        const auto& data = std::get<2>(t);
        if (!data.empty()) {
            ofs.write(reinterpret_cast<const char*>(data.data()),
                      static_cast<std::streamsize>(data.size() * sizeof(float)));
        }
    }
    if (!ofs.good()) { err_out = "Failed writing safetensors file: " + path; return false; }
    return true;
}

} // namespace nc
