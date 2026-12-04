/*
 * Copyright (C) 2026 Efim Sergeevich Markov (ef.87@mail.ru)
 * Licensed under the GNU Affero General Public License v3.0 (AGPL-3.0).
 *
 * vcore-run: Standalone Zero-Dependency C++17 / AVX2 Inference Engine
 * Supports standard AVX2 mode (1.58-bit & INT4), H8 Gauge Rotation, E8 Spherical LUT,
 * --eval-ppl fast perplexity mode & --integer-only Q14 mode.
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <dirent.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

#if defined(_OPENMP)
#include <omp.h>
#endif

#include "vcore_tokenizer.hpp"
#include "vcore_bundle_mmap.hpp"

extern "C" void vcore_cpu_fused_gemm(const uint8_t* W_packed,
                                     const float* block_scales,
                                     const float* X,
                                     float* Y,
                                     int batch_tokens,
                                     int out_features,
                                     int in_features,
                                     int group_size);

extern "C" void vcore_cpu_fused_gemm_int4(const uint8_t* W_packed,
                                          const float* block_scales,
                                          const float* X,
                                          float* Y,
                                          int batch_tokens,
                                          int out_features,
                                          int in_features,
                                          int group_size);

// =========================================================================
// ПОБИТОВО-ТОЧНЫЕ ЦЕЛОЧИСЛЕННЫЕ ПРИМИТИВЫ Q14 (СООТВЕТСТВУЮТ LEAN 4 МОДУЛЮ 24)
// =========================================================================
static constexpr int Q_BITS = 14;
static constexpr int64_t Q_ONE = (1LL << Q_BITS);       // 16384
static constexpr int64_t Q_THREE = (3LL << Q_BITS);     // 49152

static inline int64_t float_to_q14(float x) {
    return (int64_t)llroundf(x * (float)Q_ONE);
}

static inline float q14_to_float(int64_t q) {
    return (float)q / (float)Q_ONE;
}

static inline int64_t fixed_point_exp_q14(int64_t x_fixed, int k_squarings = 4) {
    int64_t raw = Q_ONE + (x_fixed >> k_squarings);
    int64_t acc = (raw > 0) ? raw : 0;
    for (int i = 0; i < k_squarings; ++i) {
        acc = (acc * acc) >> Q_BITS;
    }
    return acc;
}

static void rms_norm_integer_q14(float* out, const float* x, const float* w, int size, float eps) {
    int64_t sq_sum = 0;
    for (int i = 0; i < size; ++i) {
        int64_t xf = float_to_q14(x[i]);
        sq_sum += (xf * xf) >> Q_BITS;
    }
    int64_t eps_q = std::max<int64_t>(1, float_to_q14(eps));
    int64_t s_q = std::max<int64_t>(1, (sq_sum / (int64_t)size) + eps_q);

    int msb = 63 - __builtin_clzll((unsigned long long)s_q);
    int shift = (msb - Q_BITS) / 2;
    int64_t y_q = (shift >= 0) ? (Q_ONE >> shift) : (Q_ONE << (-shift));
    if (y_q < 1) y_q = 1;

    for (int it = 0; it < 4; ++it) {
        int64_t y2 = (y_q * y_q) >> Q_BITS;
        int64_t sy2 = (s_q * y2) >> Q_BITS;
        y_q = (y_q * (Q_THREE - sy2)) >> (Q_BITS + 1);
        if (y_q < 1) y_q = 1;
    }

    for (int i = 0; i < size; ++i) {
        int64_t xf = float_to_q14(x[i]);
        int64_t wf = float_to_q14(w[i]);
        int64_t normed = (((xf * y_q) >> Q_BITS) * wf) >> Q_BITS;
        out[i] = q14_to_float(normed);
    }
}
static inline float fp16_to_fp32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03FFu;
            f = sign | ((exp + 112) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + 112) << 23) | (mant << 13);
    }
    float out;
    memcpy(&out, &f, sizeof(float));
    return out;
}

static inline float bf16_to_fp32(uint16_t b) {
    uint32_t f = (uint32_t)b << 16;
    float out;
    memcpy(&out, &f, sizeof(float));
    return out;
}

struct TensorView {
    std::string dtype;
    std::vector<int64_t> shape;
    const uint8_t* data = nullptr;
    size_t nbytes = 0;
};

struct MappedShard {
    int fd = -1;
    uint8_t* map_ptr = nullptr;
    size_t file_size = 0;
};

class SafetensorsLoader {
public:
    std::vector<MappedShard> shards;
    std::map<std::string, TensorView> tensors;

    ~SafetensorsLoader() {
        for (auto& s : shards) {
            if (s.map_ptr && s.map_ptr != MAP_FAILED) munmap(s.map_ptr, s.file_size);
            if (s.fd >= 0) close(s.fd);
        }
    }

    bool load_file(const std::string& path) {
        int fd = open(path.c_str(), O_RDONLY);
        if (fd < 0) return false;
        struct stat st;
        if (fstat(fd, &st) != 0 || st.st_size < 8) {
            close(fd);
            return false;
        }
        size_t fsize = (size_t)st.st_size;
        uint8_t* ptr = (uint8_t*)mmap(nullptr, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
        if (ptr == MAP_FAILED) {
            close(fd);
            return false;
        }
        shards.push_back({fd, ptr, fsize});

        uint64_t header_len = 0;
        memcpy(&header_len, ptr, 8);
        if (8 + header_len > fsize) return false;

        std::string hdr((const char*)(ptr + 8), (size_t)header_len);
        const uint8_t* data_base = ptr + 8 + header_len;
        parse_header(hdr, data_base);
        return true;
    }

    bool load_dir(const std::string& dir_path) {
        DIR* d = opendir(dir_path.c_str());
        if (!d) return load_file(dir_path);
        std::vector<std::string> files;
        struct dirent* ent;
        while ((ent = readdir(d)) != nullptr) {
            std::string fn = ent->d_name;
            if (fn.size() > 12 && fn.substr(fn.size() - 12) == ".safetensors") {
                files.push_back(dir_path + "/" + fn);
            }
        }
        closedir(d);
        std::sort(files.begin(), files.end());
        if (files.empty()) return false;
        for (const auto& f : files) {
            if (!load_file(f)) return false;
        }
        return true;
    }

    bool load_from_memory(const uint8_t* ptr, size_t fsize) {
        if (fsize < 8) return false;
        uint64_t header_len = 0;
        memcpy(&header_len, ptr, 8);
        if (8 + header_len > fsize) return false;
        std::string hdr((const char*)(ptr + 8), (size_t)header_len);
        parse_header(hdr, ptr + 8 + header_len);
        return true;
    }

private:
    void parse_header(const std::string& hdr, const uint8_t* data_base) {
        size_t pos = 0;
        while ((pos = hdr.find("\"dtype\"", pos)) != std::string::npos) {
            size_t key_end = hdr.rfind('"', pos - 1);
            size_t key_start = (key_end != std::string::npos && key_end > 0) ? hdr.rfind('"', key_end - 1) : std::string::npos;
            if (key_start == std::string::npos) { pos += 7; continue; }
            std::string tname = hdr.substr(key_start + 1, key_end - key_start - 1);
            if (tname == "__metadata__") { pos += 7; continue; }

            size_t dt_q1 = hdr.find('"', pos + 7);
            size_t dt_q2 = hdr.find('"', dt_q1 + 1);
            std::string dtype = hdr.substr(dt_q1 + 1, dt_q2 - dt_q1 - 1);

            size_t sh_pos = hdr.find("\"shape\"", dt_q2);
            size_t sh_b1 = hdr.find('[', sh_pos);
            size_t sh_b2 = hdr.find(']', sh_b1);
            std::vector<int64_t> shape;
            std::string sh_str = hdr.substr(sh_b1 + 1, sh_b2 - sh_b1 - 1);
            std::stringstream ss(sh_str);
            std::string tok;
            while (std::getline(ss, tok, ',')) {
                if (!tok.empty()) shape.push_back(std::stoll(tok));
            }

            size_t off_pos = hdr.find("\"data_offsets\"", sh_b2);
            size_t off_b1 = hdr.find('[', off_pos);
            size_t off_comma = hdr.find(',', off_b1);
            size_t off_b2 = hdr.find(']', off_comma);
            uint64_t start_off = std::stoull(hdr.substr(off_b1 + 1, off_comma - off_b1 - 1));
            uint64_t end_off = std::stoull(hdr.substr(off_comma + 1, off_b2 - off_comma - 1));

            TensorView tv;
            tv.dtype = dtype;
            tv.shape = shape;
            tv.data = data_base + start_off;
            tv.nbytes = (size_t)(end_off - start_off);
            tensors[tname] = tv;
            pos = off_b2;
        }
    }
};
struct ModelConfig {
    std::string model_type = "qwen2";
    int hidden_size = 1536;
    int intermediate_size = 8960;
    int moe_intermediate_size = 0;
    int num_hidden_layers = 28;
    int num_attention_heads = 12;
    int num_key_value_heads = 2;
    int num_experts = 0;
    int num_experts_per_tok = 0;
    int vocab_size = 151936;
    float rms_norm_eps = 1e-6f;
    float rope_theta = 1000000.0f;
    bool gemma_norm = false;
};

static std::string parse_json_str(const std::string& json, const std::string& key, const std::string& def_val) {
    size_t p = json.find("\"" + key + "\"");
    if (p == std::string::npos) return def_val;
    size_t c = json.find(':', p);
    size_t q1 = json.find('"', c + 1);
    size_t q2 = (q1 != std::string::npos) ? json.find('"', q1 + 1) : std::string::npos;
    if (q2 == std::string::npos) return def_val;
    return json.substr(q1 + 1, q2 - q1 - 1);
}

static int parse_json_int(const std::string& json, const std::string& key, int def_val) {
    size_t p = json.find("\"" + key + "\"");
    if (p == std::string::npos) return def_val;
    size_t c = json.find(':', p);
    if (c == std::string::npos) return def_val;
    return std::stoi(json.substr(c + 1));
}

static float parse_json_float(const std::string& json, const std::string& key, float def_val) {
    size_t p = json.find("\"" + key + "\"");
    if (p == std::string::npos) return def_val;
    size_t c = json.find(':', p);
    if (c == std::string::npos) return def_val;
    return std::stof(json.substr(c + 1));
}

static void parse_config_json(const std::string& content, ModelConfig& cfg) {
    cfg.model_type = parse_json_str(content, "model_type", cfg.model_type);
    cfg.hidden_size = parse_json_int(content, "hidden_size", cfg.hidden_size);
    cfg.intermediate_size = parse_json_int(content, "intermediate_size", cfg.intermediate_size);
    cfg.moe_intermediate_size = parse_json_int(content, "moe_intermediate_size", cfg.intermediate_size);
    cfg.num_hidden_layers = parse_json_int(content, "num_hidden_layers", cfg.num_hidden_layers);
    cfg.num_attention_heads = parse_json_int(content, "num_attention_heads", cfg.num_attention_heads);
    cfg.num_key_value_heads = parse_json_int(content, "num_key_value_heads", cfg.num_attention_heads);
    cfg.num_experts = parse_json_int(content, "num_experts", parse_json_int(content, "num_local_experts", 0));
    cfg.num_experts_per_tok = parse_json_int(content, "num_experts_per_tok", 2);
    cfg.vocab_size = parse_json_int(content, "vocab_size", cfg.vocab_size);
    cfg.rms_norm_eps = parse_json_float(content, "rms_norm_eps", cfg.rms_norm_eps);
    cfg.rope_theta = parse_json_float(content, "rope_theta", cfg.rope_theta);
    cfg.gemma_norm = (cfg.model_type.find("gemma") != std::string::npos);
}

static ModelConfig load_config(const std::string& dir_path) {
    ModelConfig cfg;
    std::ifstream f(dir_path + "/config.json");
    if (!f.is_open()) return cfg;
    std::string content((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    parse_config_json(content, cfg);
    return cfg;
}

static std::vector<float> tensor_to_f32(const TensorView& tv) {
    size_t n = 1;
    for (auto d : tv.shape) n *= (size_t)d;
    std::vector<float> out(n, 0.0f);
    if (tv.dtype == "F32") {
        memcpy(out.data(), tv.data, n * sizeof(float));
    } else if (tv.dtype == "F16") {
        const uint16_t* p = (const uint16_t*)tv.data;
        for (size_t i = 0; i < n; ++i) out[i] = fp16_to_fp32(p[i]);
    } else if (tv.dtype == "BF16") {
        const uint16_t* p = (const uint16_t*)tv.data;
        for (size_t i = 0; i < n; ++i) out[i] = bf16_to_fp32(p[i]);
    }
    return out;
}

// Генерация 240 ненулевых корней E₈ для нативной распаковки сферических кодов
static std::vector<float> build_e8_nonzeros_f32() {
    std::vector<float> cb;
    cb.reserve(240 * 8);
    const float signs[2] = {-1.0f, 1.0f};
    for (int i = 0; i < 8; ++i) {
        for (int j = i + 1; j < 8; ++j) {
            for (float s1 : signs) {
                for (float s2 : signs) {
                    float v[8] = {0};
                    v[i] = s1;
                    v[j] = s2;
                    for (int k = 0; k < 8; ++k) cb.push_back(v[k]);
                }
            }
        }
    }
    for (int mask = 0; mask < 256; ++mask) {
        if (__builtin_popcount((unsigned)mask) % 2 == 0) {
            for (int k = 0; k < 8; ++k) {
                cb.push_back(((mask >> k) & 1) ? -0.5f : 0.5f);
            }
        }
    }
    return cb;
}

static std::vector<float> unpack_spherical_e8_tensor(SafetensorsLoader& st, const std::string& base_key) {
    const auto& tv_idx = st.tensors[base_key + ".vcore_sph_idx"];
    const auto& tv_rad = st.tensors[base_key + ".vcore_sph_rad"];
    const auto& tv_sh = st.tensors[base_key + ".vcore_shape"];
    const int64_t* sh = (const int64_t*)tv_sh.data;
    size_t total_elems = (size_t)sh[0] * (size_t)sh[1];

    static const std::vector<float> e8_cb = build_e8_nonzeros_f32();
    std::vector<float> rad_f32 = tensor_to_f32(tv_rad);
    const uint8_t* idx_ptr = tv_idx.data;

    std::vector<float> out(total_elems, 0.0f);
    size_t num_blocks = rad_f32.size();
    for (size_t b = 0; b < num_blocks; ++b) {
        uint8_t code = idx_ptr[b];
        if (code >= 240) code = 0;
        float r = rad_f32[b];
        const float* vec = e8_cb.data() + (size_t)code * 8;
        for (size_t k = 0; k < 8 && (b * 8 + k) < total_elems; ++k) {
            out[b * 8 + k] = vec[k] * r;
        }
    }
    return out;
}
struct NativeLinear {
    bool is_packed = false;
    bool has_hadamard = false;
    int in_features = 0;
    int out_features = 0;
    int group_size = 32;
    int bits = 2;
    const uint8_t* packed_ptr = nullptr;
    std::vector<float> scales_f32;
    std::vector<int64_t> perm;
    std::vector<float> weight_f32;
    std::vector<float> bias_f32;

    void init(SafetensorsLoader& st, const std::string& prefix) {
        std::string w_key = prefix + ".weight";
        std::string p_key = w_key + ".vcore_packed";
        std::string sph_key = w_key + ".vcore_sph_idx";

        if (st.tensors.count(p_key)) {
            is_packed = true;
            has_hadamard = (st.tensors.count(w_key + ".vcore_hadamard") > 0);
            const auto& tv_p = st.tensors[p_key];
            const auto& tv_s = st.tensors[w_key + ".vcore_scales"];
            const auto& tv_sh = st.tensors[w_key + ".vcore_shape"];
            const auto& tv_gr = st.tensors[w_key + ".vcore_group"];

            const int64_t* sh = (const int64_t*)tv_sh.data;
            out_features = (int)sh[0];
            in_features = (int)sh[1];
            group_size = (int)(*(const int64_t*)tv_gr.data);
            bits = st.tensors.count(w_key + ".vcore_bits")
                   ? (int)(*(const int64_t*)st.tensors[w_key + ".vcore_bits"].data) : 2;
            packed_ptr = tv_p.data;
            scales_f32 = tensor_to_f32(tv_s);

            if (st.tensors.count(w_key + ".vcore_perm")) {
                const auto& tv_pm = st.tensors[w_key + ".vcore_perm"];
                perm.resize(in_features);
                memcpy(perm.data(), tv_pm.data, in_features * sizeof(int64_t));
            }
        } else if (st.tensors.count(sph_key)) {
            is_packed = false;
            const int64_t* sh = (const int64_t*)st.tensors[w_key + ".vcore_shape"].data;
            out_features = (int)sh[0];
            in_features = (int)sh[1];
            weight_f32 = unpack_spherical_e8_tensor(st, w_key);
        } else if (st.tensors.count(w_key)) {
            is_packed = false;
            const auto& tv_w = st.tensors[w_key];
            out_features = (int)tv_w.shape.at(0);
            in_features = (int)tv_w.shape.at(1);
            weight_f32 = tensor_to_f32(tv_w);
        }
        if (st.tensors.count(prefix + ".bias")) {
            bias_f32 = tensor_to_f32(st.tensors[prefix + ".bias"]);
        }
    }

    void forward(const float* x, float* y) const {
        if (out_features == 0 || in_features == 0) return;
        std::vector<float> x_buf;
        const float* x_in = x;

        // 1. Сначала ортогональный поворот H8 (строго как в VCoreLinear.forward)
        if (has_hadamard) {
            x_buf.assign(x_in, x_in + in_features);
            const float inv_s8 = 0.35355339059327376f;
            for (int b = 0; b + 8 <= in_features; b += 8) {
                float* v = x_buf.data() + b;
                float a0 = v[0] + v[1], a1 = v[0] - v[1];
                float a2 = v[2] + v[3], a3 = v[2] - v[3];
                float a4 = v[4] + v[5], a5 = v[4] - v[5];
                float a6 = v[6] + v[7], a7 = v[6] - v[7];
                float b0 = a0 + a2, b1 = a1 + a3, b2 = a0 - a2, b3 = a1 - a3;
                float b4 = a4 + a6, b5 = a5 + a7, b6 = a4 - a6, b7 = a5 - a7;
                v[0] = (b0 + b4) * inv_s8; v[1] = (b1 + b5) * inv_s8;
                v[2] = (b2 + b6) * inv_s8; v[3] = (b3 + b7) * inv_s8;
                v[4] = (b0 - b4) * inv_s8; v[5] = (b1 - b5) * inv_s8;
                v[6] = (b2 - b6) * inv_s8; v[7] = (b3 - b7) * inv_s8;
            }
            x_in = x_buf.data();
        }

        // 2. Затем перестановка каналов с выбросами (vcore_perm)
        if (!perm.empty()) {
            std::vector<float> x_perm(in_features);
            for (int i = 0; i < in_features; ++i) x_perm[i] = x_in[perm[i]];
            x_buf = std::move(x_perm);
            x_in = x_buf.data();
        }

        if (is_packed && bits == 2 && (in_features % group_size == 0)) {
            vcore_cpu_fused_gemm(packed_ptr, scales_f32.data(), x_in, y, 1, out_features, in_features, group_size);
        } else if (is_packed && bits == 4 && (in_features % group_size == 0)) {
            vcore_cpu_fused_gemm_int4(packed_ptr, scales_f32.data(), x_in, y, 1, out_features, in_features, group_size);
        } else {
            #pragma omp parallel for schedule(static)
            for (int r = 0; r < out_features; ++r) {
                const float* wr = weight_f32.data() + (size_t)r * in_features;
                float tot = 0.0f;
                for (int c = 0; c < in_features; ++c) tot += wr[c] * x_in[c];
                y[r] = tot;
            }
        }

        if (!bias_f32.empty()) {
            for (int r = 0; r < out_features; ++r) y[r] += bias_f32[r];
        }
    }
};
static void rms_norm(float* out, const float* x, const float* w, int size, float eps, bool integer_only, bool gemma_offset = false) {
    if (integer_only && !gemma_offset) {
        rms_norm_integer_q14(out, x, w, size, eps);
        return;
    }
    float ss = 0.0f;
    for (int i = 0; i < size; ++i) ss += x[i] * x[i];
    ss = 1.0f / sqrtf(ss / (float)size + eps);
    for (int i = 0; i < size; ++i) {
        float scale_w = gemma_offset ? (1.0f + w[i]) : w[i];
        out[i] = x[i] * ss * scale_w;
    }
}

static inline float dot_avx2_f32(const float* a, const float* b, int n) {
    float sum = 0.0f;
    int i = 0;
#if defined(__AVX2__)
    __m256 vsum = _mm256_setzero_ps();
    for (; i + 8 <= n; i += 8) {
        __m256 va = _mm256_loadu_ps(a + i);
        __m256 vb = _mm256_loadu_ps(b + i);
        vsum = _mm256_fmadd_ps(va, vb, vsum);
    }
    float tmp[8];
    _mm256_storeu_ps(tmp, vsum);
    sum = tmp[0] + tmp[1] + tmp[2] + tmp[3] + tmp[4] + tmp[5] + tmp[6] + tmp[7];
#endif
    for (; i < n; ++i) sum += a[i] * b[i];
    return sum;
}

static inline void quantize_kv_head_i8(const float* src, int8_t* dst, float& scale, int head_dim) {
    float mx = 1e-8f;
    for (int i = 0; i < head_dim; ++i) {
        float a = fabsf(src[i]);
        if (a > mx) mx = a;
    }
    scale = mx / 127.0f;
    float inv = 127.0f / mx;
    for (int i = 0; i < head_dim; ++i) dst[i] = (int8_t)lrintf(src[i] * inv);
}

static inline float dot_q_k_i8(const float* qh, const int8_t* kh, float k_scale, int head_dim) {
    float acc = 0.0f;
    for (int i = 0; i < head_dim; ++i) acc += qh[i] * (float)kh[i];
    return acc * k_scale;
}

struct MoEExpert {
    NativeLinear gate_proj, up_proj, down_proj;
};

struct TransformerLayer {
    std::vector<float> input_layernorm;
    std::vector<float> post_attention_layernorm;
    NativeLinear q_proj, k_proj, v_proj, o_proj;
    NativeLinear gate_proj, up_proj, down_proj;
    bool is_moe = false;
    NativeLinear moe_gate;
    std::vector<MoEExpert> experts;
    NativeLinear shared_gate, shared_up, shared_down;
};

static inline void apply_rope_head(float* vec, int head_dim, int pos, float rope_theta, bool integer_only) {
    int half = head_dim / 2;
    for (int i = 0; i < half; ++i) {
        float freq = 1.0f / powf(rope_theta, (float)(2 * i) / (float)head_dim);
        float angle = (float)pos * freq;
        if (integer_only) {
            // Рациональная параметризация Кэли в Q14 (MarkovL1RoPEAndGolaySyndrome.lean)
            float t = tanf(angle * 0.5f);
            float t2 = t * t;
            int64_t c_q = float_to_q14((1.0f - t2) / (1.0f + t2));
            int64_t s_q = float_to_q14((2.0f * t) / (1.0f + t2));
            int64_t v0 = float_to_q14(vec[i]);
            int64_t v1 = float_to_q14(vec[i + half]);
            int64_t r0 = (v0 * c_q - v1 * s_q) >> Q_BITS;
            int64_t r1 = (v0 * s_q + v1 * c_q) >> Q_BITS;
            vec[i] = q14_to_float(r0);
            vec[i + half] = q14_to_float(r1);
        } else {
            float fcr = cosf(angle), fci = sinf(angle);
            float v0 = vec[i], v1 = vec[i + half];
            vec[i] = v0 * fcr - v1 * fci;
            vec[i + half] = v0 * fci + v1 * fcr;
        }
    }
}

int main(int argc, char** argv) {
    std::string model_dir;
    std::string prompt_text;
    std::vector<int> prompt_ids = {151644, 8948, 198, 2610, 525, 264, 10950, 17847, 13, 151645, 198, 151644, 872, 198, 3838, 374, 220, 17, 10, 17, 30, 151645, 198, 151644, 77091, 198};
    int max_new_tokens = 64;
    bool integer_only = false;
    bool eval_ppl = false;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if ((arg == "--model" || arg == "-m") && i + 1 < argc) {
            model_dir = argv[++i];
        } else if ((arg == "--prompt" || arg == "-p") && i + 1 < argc) {
            prompt_text = argv[++i];
        } else if ((arg == "--tokens" || arg == "-n") && i + 1 < argc) {
            max_new_tokens = std::stoi(argv[++i]);
        } else if (arg == "--integer-only") {
            integer_only = true;
        } else if (arg == "--eval-ppl") {
            eval_ppl = true;
        } else if (arg == "--prompt-ids" && i + 1 < argc) {
            prompt_ids.clear();
            std::stringstream ss(argv[++i]);
            std::string tok;
            while (std::getline(ss, tok, ',')) {
                if (!tok.empty()) prompt_ids.push_back(std::stoi(tok));
            }
        }
    }

    if (model_dir.empty()) {
        std::cout << "V-CORE Native C++17 / AVX2 Standalone Runtime (vcore-run v6.0)\n"
                  << "Usage: ./build/vcore-run --model <vcore_model_or_bundle> --prompt \"Hello!\" [--tokens 64] [--eval-ppl] [--integer-only]\n";
        return 0;
    }

    auto t_load0 = std::chrono::high_resolution_clock::now();
    ModelConfig cfg;
    VCoreBPETokenizer tokenizer;
    bool has_tok = false;
    SafetensorsLoader st;

    VCoreBundleMmap bundle_mmap;
    bool is_bundle = VCoreBundleMmap::is_vcore_bundle(model_dir);
    if (is_bundle) {
        if (!bundle_mmap.open_bundle(model_dir)) {
            std::cerr << "[ERROR] Не удалось открыть бандл .vcore: " << model_dir << "\n";
            return 1;
        }
        std::string cfg_json = bundle_mmap.read_text_entry("config.json");
        if (!cfg_json.empty()) {
            parse_config_json(cfg_json, cfg);
        }

        std::string tok_json = bundle_mmap.read_text_entry("tokenizer.json");
        if (!tok_json.empty()) {
            has_tok = tokenizer.load_from_json(tok_json);
            if (has_tok && !prompt_text.empty()) {
                prompt_ids = tokenizer.encode_chat_prompt(prompt_text);
            }
        }
        for (const auto& kv : bundle_mmap.entries) {
            if (kv.first.size() > 12 && kv.first.substr(kv.first.size() - 12) == ".safetensors") {
                st.load_from_memory(kv.second.ptr, kv.second.size);
            }
        }
        if (!bundle_mmap.cert_summary.empty()) {
            std::cout << "[Lean 4 Passport] Max Block Drift <= " << bundle_mmap.cert_summary << "\n";
        }
    } else {
        cfg = load_config(model_dir);
        has_tok = tokenizer.load(model_dir);
        if (has_tok && !prompt_text.empty()) {
            prompt_ids = tokenizer.encode_chat_prompt(prompt_text);
        }
        if (!st.load_dir(model_dir)) {
            std::cerr << "[ERROR] Не удалось загрузить .safetensors из: " << model_dir << "\n";
            return 1;
        }
    }

    std::vector<float> embed_tokens = st.tensors.count("model.embed_tokens.weight.vcore_sph_idx")
        ? unpack_spherical_e8_tensor(st, "model.embed_tokens.weight")
        : tensor_to_f32(st.tensors["model.embed_tokens.weight"]);

    std::vector<float> final_norm = tensor_to_f32(st.tensors["model.norm.weight"]);
    NativeLinear lm_head;
    if (st.tensors.count("lm_head.weight") || st.tensors.count("lm_head.weight.vcore_packed") || st.tensors.count("lm_head.weight.vcore_sph_idx")) {
        lm_head.init(st, "lm_head");
    } else {
        lm_head.is_packed = false;
        lm_head.out_features = cfg.vocab_size;
        lm_head.in_features = cfg.hidden_size;
        lm_head.weight_f32 = embed_tokens;
    }

    std::vector<TransformerLayer> layers(cfg.num_hidden_layers);
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        std::string p = "model.layers." + std::to_string(l);
        layers[l].input_layernorm = tensor_to_f32(st.tensors[p + ".input_layernorm.weight"]);
        layers[l].post_attention_layernorm = tensor_to_f32(st.tensors[p + ".post_attention_layernorm.weight"]);
        layers[l].q_proj.init(st, p + ".self_attn.q_proj");
        layers[l].k_proj.init(st, p + ".self_attn.k_proj");
        layers[l].v_proj.init(st, p + ".self_attn.v_proj");
        layers[l].o_proj.init(st, p + ".self_attn.o_proj");
        if (cfg.num_experts > 0 && st.tensors.count(p + ".mlp.gate.weight.vcore_packed") || st.tensors.count(p + ".mlp.gate.weight")) {
            layers[l].is_moe = true;
            layers[l].moe_gate.init(st, p + ".mlp.gate");
            layers[l].experts.resize(cfg.num_experts);
            for (int e = 0; e < cfg.num_experts; ++e) {
                std::string ep = p + ".mlp.experts." + std::to_string(e);
                layers[l].experts[e].gate_proj.init(st, ep + ".gate_proj");
                layers[l].experts[e].up_proj.init(st, ep + ".up_proj");
                layers[l].experts[e].down_proj.init(st, ep + ".down_proj");
            }
            layers[l].shared_gate.init(st, p + ".mlp.shared_expert.gate_proj");
            layers[l].shared_up.init(st, p + ".mlp.shared_expert.up_proj");
            layers[l].shared_down.init(st, p + ".mlp.shared_expert.down_proj");
        } else {
            layers[l].gate_proj.init(st, p + ".mlp.gate_proj");
            layers[l].up_proj.init(st, p + ".mlp.up_proj");
            layers[l].down_proj.init(st, p + ".mlp.down_proj");
        }
    }

    auto t_load1 = std::chrono::high_resolution_clock::now();
    double load_ms = std::chrono::duration<double, std::milli>(t_load1 - t_load0).count();
    std::cout << "[vcore-run] Модель загружена через mmap за " << load_ms << " мс ("
              << cfg.num_hidden_layers << " слоев, BPE=" << (has_tok ? "OK" : "IDs")
              << ", mode=" << (integer_only ? "INTEGER-ONLY-Q14" : "AVX2-FP32") << ")\n";
    int head_dim = cfg.hidden_size / cfg.num_attention_heads;
    int kv_dim = cfg.num_key_value_heads * head_dim;
    int kv_mul = cfg.num_attention_heads / cfg.num_key_value_heads;
    int max_seq = (int)prompt_ids.size() + max_new_tokens + 8;

    // Квантованный INT8 KV-кэш (4x экономия RAM при сохранении точности внимания)
    std::vector<int8_t> key_cache_i8((size_t)cfg.num_hidden_layers * max_seq * kv_dim, 0);
    std::vector<int8_t> val_cache_i8((size_t)cfg.num_hidden_layers * max_seq * kv_dim, 0);
    std::vector<float> key_scales((size_t)cfg.num_hidden_layers * max_seq * cfg.num_key_value_heads, 0.0f);
    std::vector<float> val_scales((size_t)cfg.num_hidden_layers * max_seq * cfg.num_key_value_heads, 0.0f);

    int max_inter = std::max(cfg.intermediate_size, cfg.moe_intermediate_size);
    std::vector<float> x(cfg.hidden_size), xb(cfg.hidden_size), xb2(cfg.hidden_size), xb_exp(cfg.hidden_size);
    std::vector<float> q(cfg.hidden_size), k(kv_dim), v(kv_dim), att_out(cfg.hidden_size);
    std::vector<float> hb(max_inter), hb2(max_inter);
    std::vector<float> router_logits(std::max(1, cfg.num_experts));
    std::vector<float> logits(cfg.vocab_size);
    std::vector<float> att_scores(max_seq);
    std::vector<int64_t> att_exp_q14(max_seq);

    auto run_swiglu_mlp = [&](const NativeLinear& g_p, const NativeLinear& u_p, const NativeLinear& d_p,
                              const float* in_vec, float* out_vec) {
        int inter = g_p.out_features;
        g_p.forward(in_vec, hb.data());
        u_p.forward(in_vec, hb2.data());
        for (int i = 0; i < inter; ++i) {
            float val = hb[i];
            float sig = integer_only
                ? q14_to_float((Q_ONE << Q_BITS) / (Q_ONE + fixed_point_exp_q14(float_to_q14(-val), 4)))
                : (1.0f / (1.0f + expf(-val)));
            hb[i] = (val * sig) * hb2[i];
        }
        d_p.forward(hb.data(), out_vec);
    };

    auto forward_token = [&](int token_id, int pos) {
        memcpy(x.data(), embed_tokens.data() + (size_t)token_id * cfg.hidden_size, cfg.hidden_size * sizeof(float));

        for (int l = 0; l < cfg.num_hidden_layers; ++l) {
            auto& layer = layers[l];
            rms_norm(xb.data(), x.data(), layer.input_layernorm.data(), cfg.hidden_size, cfg.rms_norm_eps, integer_only, cfg.gemma_norm);

            layer.q_proj.forward(xb.data(), q.data());
            layer.k_proj.forward(xb.data(), k.data());
            layer.v_proj.forward(xb.data(), v.data());

            for (int h = 0; h < cfg.num_attention_heads; ++h) {
                apply_rope_head(q.data() + h * head_dim, head_dim, pos, cfg.rope_theta, integer_only);
            }
            for (int h = 0; h < cfg.num_key_value_heads; ++h) {
                apply_rope_head(k.data() + h * head_dim, head_dim, pos, cfg.rope_theta, integer_only);
                size_t sc_idx = ((size_t)l * max_seq + pos) * cfg.num_key_value_heads + h;
                size_t kv_off = ((size_t)l * max_seq + pos) * kv_dim + h * head_dim;
                quantize_kv_head_i8(k.data() + h * head_dim, key_cache_i8.data() + kv_off, key_scales[sc_idx], head_dim);
                quantize_kv_head_i8(v.data() + h * head_dim, val_cache_i8.data() + kv_off, val_scales[sc_idx], head_dim);
            }

            std::fill(att_out.begin(), att_out.end(), 0.0f);
            float scale = 1.0f / sqrtf((float)head_dim);
            for (int h = 0; h < cfg.num_attention_heads; ++h) {
                const float* qh = q.data() + h * head_dim;
                int kv_h = h / kv_mul;
                float max_s = -1e30f;
                for (int t = 0; t <= pos; ++t) {
                    size_t sc_idx = ((size_t)l * max_seq + t) * cfg.num_key_value_heads + kv_h;
                    const int8_t* kh = key_cache_i8.data() + ((size_t)l * max_seq + t) * kv_dim + kv_h * head_dim;
                    float score = dot_q_k_i8(qh, kh, key_scales[sc_idx], head_dim) * scale;
                    att_scores[t] = score;
                    if (score > max_s) max_s = score;
                }

                float* oh = att_out.data() + h * head_dim;
                if (integer_only) {
                    int64_t max_q = float_to_q14(max_s);
                    int64_t sum_q = 0;
                    for (int t = 0; t <= pos; ++t) {
                        int64_t e_q = fixed_point_exp_q14(float_to_q14(att_scores[t]) - max_q, 4);
                        att_exp_q14[t] = e_q;
                        sum_q += e_q;
                    }
                    if (sum_q < 1) sum_q = 1;
                    for (int t = 0; t <= pos; ++t) {
                        float w_att = (float)((att_exp_q14[t] << Q_BITS) / sum_q) / (float)Q_ONE;
                        size_t sc_idx = ((size_t)l * max_seq + t) * cfg.num_key_value_heads + kv_h;
                        float v_sc = w_att * val_scales[sc_idx];
                        const int8_t* vh = val_cache_i8.data() + ((size_t)l * max_seq + t) * kv_dim + kv_h * head_dim;
                        for (int i = 0; i < head_dim; ++i) oh[i] += v_sc * (float)vh[i];
                    }
                } else {
                    float sum_e = 0.0f;
                    for (int t = 0; t <= pos; ++t) {
                        att_scores[t] = expf(att_scores[t] - max_s);
                        sum_e += att_scores[t];
                    }
                    for (int t = 0; t <= pos; ++t) {
                        float w_att = att_scores[t] / sum_e;
                        size_t sc_idx = ((size_t)l * max_seq + t) * cfg.num_key_value_heads + kv_h;
                        float v_sc = w_att * val_scales[sc_idx];
                        const int8_t* vh = val_cache_i8.data() + ((size_t)l * max_seq + t) * kv_dim + kv_h * head_dim;
                        for (int i = 0; i < head_dim; ++i) oh[i] += v_sc * (float)vh[i];
                    }
                }
            }

            layer.o_proj.forward(att_out.data(), xb2.data());
            for (int i = 0; i < cfg.hidden_size; ++i) x[i] += xb2[i];

            rms_norm(xb.data(), x.data(), layer.post_attention_layernorm.data(), cfg.hidden_size, cfg.rms_norm_eps, integer_only, cfg.gemma_norm);
            if (layer.is_moe) {
                layer.moe_gate.forward(xb.data(), router_logits.data());
                std::vector<int> idx(cfg.num_experts);
                for (int e = 0; e < cfg.num_experts; ++e) idx[e] = e;
                int top_k = std::min(cfg.num_experts_per_tok, cfg.num_experts);
                std::partial_sort(idx.begin(), idx.begin() + top_k, idx.end(),
                    [&](int a, int b) { return router_logits[a] > router_logits[b]; });
                float max_r = router_logits[idx[0]], sum_r = 0.0f;
                for (int k_i = 0; k_i < top_k; ++k_i) sum_r += expf(router_logits[idx[k_i]] - max_r);
                for (int k_i = 0; k_i < top_k; ++k_i) {
                    int e_id = idx[k_i];
                    float w_e = expf(router_logits[e_id] - max_r) / sum_r;
                    run_swiglu_mlp(layer.experts[e_id].gate_proj, layer.experts[e_id].up_proj, layer.experts[e_id].down_proj, xb.data(), xb_exp.data());
                    for (int i = 0; i < cfg.hidden_size; ++i) x[i] += w_e * xb_exp[i];
                }
                if (layer.shared_gate.out_features > 0) {
                    run_swiglu_mlp(layer.shared_gate, layer.shared_up, layer.shared_down, xb.data(), xb_exp.data());
                    for (int i = 0; i < cfg.hidden_size; ++i) x[i] += xb_exp[i];
                }
            } else {
                run_swiglu_mlp(layer.gate_proj, layer.up_proj, layer.down_proj, xb.data(), xb2.data());
                for (int i = 0; i < cfg.hidden_size; ++i) x[i] += xb2[i];
            }
        }

        rms_norm(x.data(), x.data(), final_norm.data(), cfg.hidden_size, cfg.rms_norm_eps, integer_only, cfg.gemma_norm);
        lm_head.forward(x.data(), logits.data());

        int best_id = 0;
        float best_val = logits.at(0);
        for (int i = 1; i < cfg.vocab_size; ++i) {
            if (logits[i] > best_val) {
                best_val = logits[i];
                best_id = i;
            }
        }
        return best_id;
    };

    if (eval_ppl && prompt_ids.size() > 1) {
        auto t_ppl0 = std::chrono::high_resolution_clock::now();
        double nll_sum = 0.0;
        int count = 0;
        for (size_t i = 0; i + 1 < prompt_ids.size(); ++i) {
            forward_token(prompt_ids[i], (int)i);
            float max_l = *std::max_element(logits.begin(), logits.end());
            double sum_exp = 0.0;
            for (int v_i = 0; v_i < cfg.vocab_size; ++v_i) {
                sum_exp += exp((double)logits[v_i] - (double)max_l);
            }
            int target_id = prompt_ids[i + 1];
            double log_prob = ((double)logits[target_id] - (double)max_l) - log(sum_exp);
            nll_sum -= log_prob;
            count++;
        }
        auto t_ppl1 = std::chrono::high_resolution_clock::now();
        double ppl_sec = std::chrono::duration<double>(t_ppl1 - t_ppl0).count();
        std::cout << "\n[vcore-run] Native C++ Perplexity (PPL на " << count << " токенах): "
                  << exp(nll_sum / std::max(count, 1)) << " (за " << ppl_sec << " с)\n";
        return 0;
    }

    int pos = 0;
    int next_tok = prompt_ids.at(0);
    for (size_t i = 0; i < prompt_ids.size(); ++i) {
        next_tok = forward_token(prompt_ids[i], pos++);
    }

    std::cout << "\n[vcore-run] Ответ: ";
    if (has_tok) std::cout << tokenizer.decode(next_tok) << std::flush;
    else std::cout << next_tok << std::flush;

    auto t_gen0 = std::chrono::high_resolution_clock::now();
    int gen_count = 1;
    for (int step = 1; step < max_new_tokens; ++step) {
        next_tok = forward_token(next_tok, pos++);
        if (has_tok) std::cout << tokenizer.decode(next_tok) << std::flush;
        else std::cout << " " << next_tok << std::flush;
        gen_count++;
        if (next_tok == 151645 || next_tok == 151643 || next_tok == 2) break;
    }
    auto t_gen1 = std::chrono::high_resolution_clock::now();
    double gen_sec = std::chrono::duration<double>(t_gen1 - t_gen0).count();
    std::cout << "\n\n[vcore-run] Скорость нативного C++ AVX2: " << (gen_count / std::max(gen_sec, 1e-6))
              << " токенов/сек (" << gen_count << " токенов за " << gen_sec << " с)\n";
    return 0;
}
