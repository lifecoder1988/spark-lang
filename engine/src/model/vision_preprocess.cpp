#include "spark/vision.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>

namespace spark {

namespace {

inline uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    const uint32_t lsb = (u >> 16) & 1u;
    return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16);
}

inline uint8_t clamp_u8(int v) {
    return static_cast<uint8_t>(v < 0 ? 0 : (v > 255 ? 255 : v));
}

}  // namespace

bool decode_base64(std::string_view b64, std::vector<uint8_t>& out) {
    static const auto dec_tbl = []() {
        std::array<int8_t, 256> t{};
        t.fill(-1);
        for (int i = 0; i < 26; ++i) {
            t['A' + i] = static_cast<int8_t>(i);
            t['a' + i] = static_cast<int8_t>(26 + i);
        }
        for (int i = 0; i < 10; ++i) t['0' + i] = static_cast<int8_t>(52 + i);
        t['+'] = 62;
        t['/'] = 63;
        t['-'] = 62;
        t['_'] = 63;
        return t;
    }();

    out.clear();
    out.reserve((b64.size() * 3) / 4);
    uint32_t acc = 0;
    int bits = 0;
    for (unsigned char c : b64) {
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') continue;
        if (c == '=') break;
        const int8_t v = dec_tbl[c];
        if (v < 0) return false;
        acc = (acc << 6) | static_cast<uint32_t>(v);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(static_cast<uint8_t>((acc >> bits) & 0xFFu));
        }
    }
    return !out.empty();
}

void plan_image_grid(int orig_w,
                     int orig_h,
                     const ModelConfig& cfg,
                     int& out_best_w,
                     int& out_best_h,
                     int& out_n_vit_h,
                     int& out_n_vit_w,
                     int& out_n_llm_h,
                     int& out_n_llm_w) {
    const int p = std::max(1, cfg.vision_patch_size);
    const int r = std::max(1, cfg.vision_downsample_ratio);
    const int max_tok = std::max(8, cfg.vision_max_n_token);
    const double min_pix = static_cast<double>(std::max(0, cfg.vision_min_pixels));
    const double max_ratio = (cfg.vision_max_wh_ratio > 0) ? static_cast<double>(cfg.vision_max_wh_ratio) : 200.0;
    constexpr int kMaxVitGridSide = 512;

    double w = static_cast<double>(std::max(1, orig_w));
    double h = static_cast<double>(std::max(1, orig_h));
    if (w > h * max_ratio) h = std::max(1.0, w / max_ratio);
    else if (h > w * max_ratio) w = std::max(1.0, h / max_ratio);

    if (min_pix > 0.0 && w * h < min_pix) {
        const double scale = std::sqrt(min_pix / (w * h));
        w = std::max(1.0, std::floor(w * scale));
        h = std::max(1.0, std::floor(h * scale));
    }

    auto eval_grid = [&](double tw, double th, int& bw, int& bh, int& vh, int& vw, int& lh, int& lw) -> int {
        vw = std::max(1, static_cast<int>(std::ceil(tw / p)));
        vh = std::max(1, static_cast<int>(std::ceil(th / p)));
        bw = vw * p;
        bh = vh * p;
        lw = (vw + r - 1) / r;
        lh = (vh + r - 1) / r;
        return lh * (lw + 1) + 2;
    };

    const int n_tok = eval_grid(w, h, out_best_w, out_best_h, out_n_vit_h, out_n_vit_w, out_n_llm_h, out_n_llm_w);
    if (n_tok > max_tok || out_n_vit_h > kMaxVitGridSide || out_n_vit_w > kMaxVitGridSide) {
        double lo = 0.0, hi = 1.0;
        for (int iter = 0; iter < 40; ++iter) {
            const double mid = 0.5 * (lo + hi);
            int bw, bh, vh, vw, lh, lw;
            const int nt = eval_grid(w * mid, h * mid, bw, bh, vh, vw, lh, lw);
            if (nt <= max_tok && vh <= kMaxVitGridSide && vw <= kMaxVitGridSide) lo = mid;
            else hi = mid;
        }
        eval_grid(w * lo, h * lo, out_best_w, out_best_h, out_n_vit_h, out_n_vit_w, out_n_llm_h, out_n_llm_w);
    }
    if (out_n_vit_h > kMaxVitGridSide || out_n_vit_w > kMaxVitGridSide) {
        out_n_vit_h = std::clamp(out_n_vit_h, 1, kMaxVitGridSide);
        out_n_vit_w = std::clamp(out_n_vit_w, 1, kMaxVitGridSide);
        out_best_w = out_n_vit_w * p;
        out_best_h = out_n_vit_h * p;
        out_n_llm_w = (out_n_vit_w + r - 1) / r;
        out_n_llm_h = (out_n_vit_h + r - 1) / r;
    }
}

bool preprocess_image(const RgbImage& img,
                      const ModelConfig& cfg,
                      ImageInput& out,
                      std::string* err) {
    if (img.width <= 0 || img.height <= 0 ||
        img.rgb.size() != static_cast<size_t>(img.width) * static_cast<size_t>(img.height) * 3) {
        if (err) *err = "Invalid RGB image dimensions or buffer size";
        return false;
    }

    int best_w = 0, best_h = 0, n_vit_h = 0, n_vit_w = 0, n_llm_h = 0, n_llm_w = 0;
    plan_image_grid(img.width, img.height, cfg, best_w, best_h, n_vit_h, n_vit_w, n_llm_h, n_llm_w);
    if (best_w <= 0 || best_h <= 0 || n_vit_h <= 0 || n_vit_w <= 0 || n_vit_h > 512 || n_vit_w > 512) {
        if (err) {
            *err = "Planned ViT patch grid (" + std::to_string(n_vit_w) + "x" + std::to_string(n_vit_h) +
                   ") exceeds 512x512 maximum";
        }
        return false;
    }

    const double scale = std::min(static_cast<double>(best_w) / img.width,
                                  static_cast<double>(best_h) / img.height);
    const int rw = std::max(1, std::min(best_w, static_cast<int>(std::lround(img.width * scale))));
    const int rh = std::max(1, std::min(best_h, static_cast<int>(std::lround(img.height * scale))));
    const int pad_x = (best_w - rw) / 2;
    const int pad_y = (best_h - rh) / 2;

    std::vector<uint8_t> canvas(static_cast<size_t>(best_w) * static_cast<size_t>(best_h) * 3, 127);
    for (int y = 0; y < rh; ++y) {
        const double sy = (static_cast<double>(y) + 0.5) * (static_cast<double>(img.height) / rh) - 0.5;
        const int y0 = std::clamp(static_cast<int>(std::floor(sy)), 0, img.height - 1);
        const int y1 = std::min(img.height - 1, y0 + 1);
        const double fy = std::clamp(sy - y0, 0.0, 1.0);
        for (int x = 0; x < rw; ++x) {
            const double sx = (static_cast<double>(x) + 0.5) * (static_cast<double>(img.width) / rw) - 0.5;
            const int x0 = std::clamp(static_cast<int>(std::floor(sx)), 0, img.width - 1);
            const int x1 = std::min(img.width - 1, x0 + 1);
            const double fx = std::clamp(sx - x0, 0.0, 1.0);

            const size_t dst_off = (static_cast<size_t>(pad_y + y) * best_w + (pad_x + x)) * 3;
            const uint8_t* p00 = img.rgb.data() + (static_cast<size_t>(y0) * img.width + x0) * 3;
            const uint8_t* p10 = img.rgb.data() + (static_cast<size_t>(y0) * img.width + x1) * 3;
            const uint8_t* p01 = img.rgb.data() + (static_cast<size_t>(y1) * img.width + x0) * 3;
            const uint8_t* p11 = img.rgb.data() + (static_cast<size_t>(y1) * img.width + x1) * 3;
            for (int c = 0; c < 3; ++c) {
                const double top = p00[c] * (1.0 - fx) + p10[c] * fx;
                const double bot = p01[c] * (1.0 - fx) + p11[c] * fx;
                canvas[dst_off + c] = clamp_u8(static_cast<int>(std::lround(top * (1.0 - fy) + bot * fy)));
            }
        }
    }

    const int p = std::max(1, cfg.vision_patch_size);
    const int patch_dim = 3 * p * p;
    out = ImageInput{};
    out.n_vit_h = n_vit_h;
    out.n_vit_w = n_vit_w;
    out.n_llm_h = n_llm_h;
    out.n_llm_w = n_llm_w;
    out.patches_bf16.resize(static_cast<size_t>(n_vit_h * n_vit_w) * static_cast<size_t>(patch_dim));

    for (int py = 0; py < n_vit_h; ++py) {
        for (int px = 0; px < n_vit_w; ++px) {
            uint16_t* dst = out.patches_bf16.data() +
                            static_cast<size_t>(py * n_vit_w + px) * static_cast<size_t>(patch_dim);
            for (int c = 0; c < 3; ++c) {
                for (int dy = 0; dy < p; ++dy) {
                    const int cy = py * p + dy;
                    for (int dx = 0; dx < p; ++dx) {
                        const uint8_t pix = canvas[(static_cast<size_t>(cy) * best_w + (px * p + dx)) * 3 + c];
                        const float norm = (static_cast<float>(pix) / 255.0f - 0.5f) / 0.5f;
                        dst[(c * p + dy) * p + dx] = f32_to_bf16(norm);
                    }
                }
            }
        }
    }

    out.types.reserve(static_cast<size_t>(n_llm_h) * (n_llm_w + 1) + 2);
    out.types.push_back(kTokenTypeImageStart);
    for (int lh = 0; lh < n_llm_h; ++lh) {
        for (int lw = 0; lw < n_llm_w; ++lw) out.types.push_back(kTokenTypeImage);
        out.types.push_back(kTokenTypeImageNewline);
    }
    out.types.push_back(kTokenTypeImageEnd);
    return true;
}

void serialize_images(const std::vector<ImageInput>& images, std::vector<uint8_t>& out_bytes) {
    out_bytes.clear();
    auto push_pod = [&](const auto& v) {
        const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
        out_bytes.insert(out_bytes.end(), p, p + sizeof(v));
    };
    const uint32_t cnt = static_cast<uint32_t>(images.size());
    push_pod(cnt);
    for (const auto& img : images) {
        push_pod(img.start);
        push_pod(img.n_vit_h);
        push_pod(img.n_vit_w);
        push_pod(img.n_llm_h);
        push_pod(img.n_llm_w);
        const uint32_t tlen = static_cast<uint32_t>(img.types.size());
        const uint32_t plen = static_cast<uint32_t>(img.patches_bf16.size());
        push_pod(tlen);
        push_pod(plen);
        if (tlen > 0) {
            const uint8_t* tp = reinterpret_cast<const uint8_t*>(img.types.data());
            out_bytes.insert(out_bytes.end(), tp, tp + tlen);
        }
        if (plen > 0) {
            const uint8_t* pp = reinterpret_cast<const uint8_t*>(img.patches_bf16.data());
            out_bytes.insert(out_bytes.end(), pp, pp + static_cast<size_t>(plen) * sizeof(uint16_t));
        }
    }
}

bool deserialize_images(const uint8_t* data, size_t len, std::vector<ImageInput>& out_images) {
    out_images.clear();
    size_t pos = 0;
    auto pop_pod = [&](auto& v) -> bool {
        if (pos + sizeof(v) > len) return false;
        std::memcpy(&v, data + pos, sizeof(v));
        pos += sizeof(v);
        return true;
    };
    uint32_t cnt = 0;
    if (!pop_pod(cnt) || cnt > 64) return false;
    out_images.resize(cnt);
    for (uint32_t i = 0; i < cnt; ++i) {
        auto& img = out_images[i];
        uint32_t tlen = 0, plen = 0;
        if (!pop_pod(img.start) || !pop_pod(img.n_vit_h) || !pop_pod(img.n_vit_w) ||
            !pop_pod(img.n_llm_h) || !pop_pod(img.n_llm_w) || !pop_pod(tlen) || !pop_pod(plen)) {
            return false;
        }
        if (img.start < 0 || img.n_vit_h <= 0 || img.n_vit_w <= 0 ||
            img.n_llm_h <= 0 || img.n_llm_w <= 0 ||
            img.n_vit_h > 512 || img.n_vit_w > 512 ||
            tlen != static_cast<uint32_t>(img.n_llm_h * (img.n_llm_w + 1) + 2)) {
            return false;
        }
        const uint64_t n_vit = static_cast<uint64_t>(img.n_vit_h) * static_cast<uint64_t>(img.n_vit_w);
        const uint64_t patch_denom = n_vit * 3ULL;
        if (plen == 0 || patch_denom == 0 || (static_cast<uint64_t>(plen) % patch_denom) != 0ULL) {
            return false;
        }
        const uint64_t pp = static_cast<uint64_t>(plen) / patch_denom;
        const uint64_t p_root = static_cast<uint64_t>(std::llround(std::sqrt(static_cast<double>(pp))));
        if (p_root == 0 || p_root > 128 || p_root * p_root != pp) return false;
        const size_t patch_bytes = static_cast<size_t>(plen) * sizeof(uint16_t);
        if (tlen > len - pos || patch_bytes > (len - pos - tlen)) return false;
        img.types.resize(tlen);
        if (tlen > 0) {
            std::memcpy(img.types.data(), data + pos, tlen);
            pos += tlen;
        }
        int img_tok_cnt = 0;
        for (int8_t t : img.types) {
            if (t != kTokenTypeImage && t != kTokenTypeImageStart &&
                t != kTokenTypeImageNewline && t != kTokenTypeImageEnd) {
                return false;
            }
            if (t == kTokenTypeImage) ++img_tok_cnt;
        }
        if (img_tok_cnt != img.n_llm_h * img.n_llm_w) return false;
        img.patches_bf16.resize(plen);
        if (plen > 0) {
            std::memcpy(img.patches_bf16.data(), data + pos, patch_bytes);
            pos += patch_bytes;
        }
    }
    return pos == len;
}

}  // namespace spark
