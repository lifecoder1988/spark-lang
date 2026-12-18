#include "spark/vision.hpp"
#include "spark/kernels.cuh"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <stdexcept>

#ifdef SPARK_HAS_ZLIB
#include <zlib.h>
#endif

namespace spark {

namespace {

inline uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1u;
    return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16);
}

inline uint8_t clamp_u8(int v) {
    return static_cast<uint8_t>(v < 0 ? 0 : (v > 255 ? 255 : v));
}

inline uint32_t read_be32(const uint8_t* p) {
    return (static_cast<uint32_t>(p[0]) << 24) |
           (static_cast<uint32_t>(p[1]) << 16) |
           (static_cast<uint32_t>(p[2]) << 8) |
           static_cast<uint32_t>(p[3]);
}

inline uint16_t read_be16(const uint8_t* p) {
    return static_cast<uint16_t>((static_cast<uint16_t>(p[0]) << 8) | p[1]);
}

inline uint32_t read_le32(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

inline uint16_t read_le16(const uint8_t* p) {
    return static_cast<uint16_t>(p[0] | (static_cast<uint16_t>(p[1]) << 8));
}

constexpr int kMaxDecodedImageDim = 8192;
constexpr uint64_t kMaxDecodedPixels = 16ULL * 1024 * 1024;  // 16 MP max (~64 MiB RGB / prevents 1.2 GiB PNG heap bombs)

// ---- PPM (P6 binary / P3 ASCII) decoder ----
bool decode_ppm(const uint8_t* data, size_t len, RgbImage& out, std::string* err) {
    if (len < 3 || data[0] != 'P' || (data[1] != '6' && data[1] != '3')) return false;
    bool is_bin = (data[1] == '6');
    size_t pos = 2;
    auto skip_ws_comments = [&]() {
        while (pos < len) {
            if (data[pos] == '#') {
                while (pos < len && data[pos] != '\n') ++pos;
            } else if (data[pos] == ' ' || data[pos] == '\t' || data[pos] == '\r' || data[pos] == '\n') {
                ++pos;
            } else {
                break;
            }
        }
    };
    auto read_uint = [&](int& val) -> bool {
        skip_ws_comments();
        if (pos >= len || data[pos] < '0' || data[pos] > '9') return false;
        long long v = 0;
        while (pos < len && data[pos] >= '0' && data[pos] <= '9') {
            v = v * 10 + (data[pos++] - '0');
            if (v > 1000000) return false;
        }
        val = static_cast<int>(v);
        return true;
    };
    int w = 0, h = 0, maxv = 0;
    if (!read_uint(w) || !read_uint(h) || !read_uint(maxv) || w <= 0 || h <= 0 || maxv <= 0 || maxv > 255) {
        if (err) *err = "Invalid PPM header";
        return false;
    }
    if (w > kMaxDecodedImageDim || h > kMaxDecodedImageDim ||
        static_cast<uint64_t>(w) * static_cast<uint64_t>(h) > kMaxDecodedPixels) {
        if (err) *err = "PPM image dimensions exceed limit";
        return false;
    }
    if (pos >= len) {
        if (err) *err = "Truncated PPM";
        return false;
    }
    if (is_bin) {
        // P6: consume single whitespace separator (handle \r\n cleanly)
        if (data[pos] == '\r' && pos + 1 < len && data[pos + 1] == '\n') pos += 2;
        else ++pos;
    } else {
        skip_ws_comments();
    }
    size_t npix = static_cast<size_t>(w) * static_cast<size_t>(h) * 3;
    out.width = w;
    out.height = h;
    out.rgb.resize(npix);
    if (is_bin) {
        if (pos + npix > len) {
            if (err) *err = "Truncated binary PPM payload";
            return false;
        }
        if (maxv == 255) {
            std::memcpy(out.rgb.data(), data + pos, npix);
        } else {
            for (size_t i = 0; i < npix; ++i) {
                out.rgb[i] = static_cast<uint8_t>((static_cast<int>(data[pos + i]) * 255) / maxv);
            }
        }
    } else {
        for (size_t i = 0; i < npix; ++i) {
            int c = 0;
            if (!read_uint(c)) {
                if (err) *err = "Truncated ASCII PPM payload";
                return false;
            }
            out.rgb[i] = static_cast<uint8_t>((std::clamp(c, 0, maxv) * 255) / maxv);
        }
    }
    return true;
}

// ---- BMP (24-bit & 32-bit uncompressed) decoder ----
bool decode_bmp(const uint8_t* data, size_t len, RgbImage& out, std::string* err) {
    if (len < 54 || data[0] != 'B' || data[1] != 'M') return false;
    uint32_t pix_off = read_le32(data + 10);
    uint32_t dib_sz = read_le32(data + 14);
    if (dib_sz < 40 || pix_off >= len) {
        if (err) *err = "Unsupported BMP DIB header";
        return false;
    }
    int32_t w = static_cast<int32_t>(read_le32(data + 18));
    int32_t h_raw = static_cast<int32_t>(read_le32(data + 22));
    uint16_t bpp = read_le16(data + 28);
    uint32_t comp = read_le32(data + 30);
    if (w <= 0 || h_raw == 0 || (bpp != 24 && bpp != 32) || comp != 0) {
        if (err) *err = "Only uncompressed 24/32-bit BI_RGB BMP is supported";
        return false;
    }
    int64_t h64 = static_cast<int64_t>(h_raw);
    bool top_down = (h64 < 0);
    int64_t h_abs = top_down ? -h64 : h64;
    if (w > kMaxDecodedImageDim || h_abs > kMaxDecodedImageDim ||
        static_cast<uint64_t>(w) * static_cast<uint64_t>(h_abs) > kMaxDecodedPixels) {
        if (err) *err = "BMP dimensions exceed limit";
        return false;
    }
    int h = static_cast<int>(h_abs);
    int bytes_pp = bpp / 8;
    size_t row_stride = ((static_cast<size_t>(w) * bytes_pp + 3u) & ~3u);
    if (pix_off + row_stride * static_cast<size_t>(h) > len) {
        if (err) *err = "Truncated BMP pixel payload";
        return false;
    }
    out.width = w;
    out.height = h;
    out.rgb.resize(static_cast<size_t>(w) * static_cast<size_t>(h) * 3);
    for (int y = 0; y < h; ++y) {
        int src_y = top_down ? y : (h - 1 - y);
        const uint8_t* src = data + pix_off + static_cast<size_t>(src_y) * row_stride;
        uint8_t* dst = out.rgb.data() + static_cast<size_t>(y) * static_cast<size_t>(w) * 3;
        for (int x = 0; x < w; ++x) {
            dst[x * 3 + 0] = src[x * bytes_pp + 2];  // R
            dst[x * 3 + 1] = src[x * bytes_pp + 1];  // G
            dst[x * 3 + 2] = src[x * bytes_pp + 0];  // B
        }
    }
    return true;
}

#ifdef SPARK_HAS_ZLIB
// ---- PNG decoder (zlib inflate + all 5 scanline filters + color types 0,2,3,4,6, 8/16-bit) ----
inline uint8_t paeth_pred(uint8_t a, uint8_t b, uint8_t c) {
    int p = static_cast<int>(a) + static_cast<int>(b) - static_cast<int>(c);
    int pa = std::abs(p - static_cast<int>(a));
    int pb = std::abs(p - static_cast<int>(b));
    int pc = std::abs(p - static_cast<int>(c));
    if (pa <= pb && pa <= pc) return a;
    if (pb <= pc) return b;
    return c;
}

bool decode_png(const uint8_t* data, size_t len, RgbImage& out, std::string* err) {
    static constexpr uint8_t kSig[8] = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};
    if (len < 33 || std::memcmp(data, kSig, 8) != 0) return false;

    uint32_t w = 0, h = 0;
    uint8_t bit_depth = 0, color_type = 0, interlace = 0;
    bool got_ihdr = false;
    std::vector<uint8_t> palette;
    std::vector<uint8_t> idat;

    size_t pos = 8;
    while (pos + 12 <= len) {
        uint32_t clen = read_be32(data + pos);
        const char* ctype = reinterpret_cast<const char*>(data + pos + 4);
        pos += 8;
        if (clen > len - pos - 4) {
            if (err) *err = "Truncated PNG chunk";
            return false;
        }
        if (std::memcmp(ctype, "IHDR", 4) == 0 && clen >= 13) {
            w = read_be32(data + pos);
            h = read_be32(data + pos + 4);
            bit_depth = data[pos + 8];
            color_type = data[pos + 9];
            interlace = data[pos + 12];
            got_ihdr = true;
        } else if (std::memcmp(ctype, "PLTE", 4) == 0) {
            palette.assign(data + pos, data + pos + clen);
        } else if (std::memcmp(ctype, "IDAT", 4) == 0) {
            idat.insert(idat.end(), data + pos, data + pos + clen);
        } else if (std::memcmp(ctype, "IEND", 4) == 0) {
            break;
        }
        pos += clen + 4;  // skip data + CRC
    }

    if (!got_ihdr || w == 0 || h == 0 || idat.empty()) {
        if (err) *err = "Invalid PNG missing IHDR or IDAT";
        return false;
    }
    if (interlace != 0) {
        if (err) *err = "Interlaced Adam7 PNG is not supported";
        return false;
    }
    if (bit_depth != 8 && bit_depth != 16) {
        if (err) *err = "Only 8-bit and 16-bit PNG are supported";
        return false;
    }
    if (color_type == 3 && bit_depth != 8) {
        if (err) *err = "PNG indexed palette requires 8-bit depth";
        return false;
    }
    if (w > kMaxDecodedImageDim || h > kMaxDecodedImageDim ||
        static_cast<uint64_t>(w) * static_cast<uint64_t>(h) > kMaxDecodedPixels) {
        if (err) *err = "PNG dimensions exceed limit";
        return false;
    }

    int channels = 0;
    if (color_type == 0) channels = 1;       // Grayscale
    else if (color_type == 2) channels = 3;  // RGB
    else if (color_type == 3) channels = 1;  // Palette
    else if (color_type == 4) channels = 2;  // Gray + Alpha
    else if (color_type == 6) channels = 4;  // RGBA
    else {
        if (err) *err = "Unsupported PNG color type";
        return false;
    }

    int bpp = channels * (bit_depth / 8);
    size_t row_bytes = static_cast<size_t>(w) * static_cast<size_t>(bpp);
    size_t raw_size = static_cast<size_t>(h) * (1 + row_bytes);

    std::vector<uint8_t> raw(raw_size);
    z_stream zs{};
    if (inflateInit(&zs) != Z_OK) {
        if (err) *err = "zlib inflateInit failed";
        return false;
    }
    zs.next_in = idat.data();
    zs.avail_in = static_cast<uInt>(idat.size());
    zs.next_out = raw.data();
    zs.avail_out = static_cast<uInt>(raw.size());
    int zret = inflate(&zs, Z_FINISH);
    inflateEnd(&zs);
    if (zret != Z_STREAM_END || zs.total_out < raw_size) {
        if (err) *err = "PNG zlib decompression failed or truncated";
        return false;
    }

    // Reconstruct filtered scanlines
    std::vector<uint8_t> recon(static_cast<size_t>(h) * row_bytes, 0);
    for (uint32_t y = 0; y < h; ++y) {
        uint8_t filt = raw[static_cast<size_t>(y) * (1 + row_bytes)];
        if (filt > 4) {
            if (err) *err = "Unsupported PNG scanline filter type";
            return false;
        }
        const uint8_t* src = raw.data() + static_cast<size_t>(y) * (1 + row_bytes) + 1;
        uint8_t* dst = recon.data() + static_cast<size_t>(y) * row_bytes;
        const uint8_t* prev = (y > 0) ? (recon.data() + static_cast<size_t>(y - 1) * row_bytes) : nullptr;
        for (size_t i = 0; i < row_bytes; ++i) {
            uint8_t a = (i >= static_cast<size_t>(bpp)) ? dst[i - bpp] : 0;
            uint8_t b = prev ? prev[i] : 0;
            uint8_t c = (prev && i >= static_cast<size_t>(bpp)) ? prev[i - bpp] : 0;
            uint8_t v = src[i];
            if (filt == 1) v = static_cast<uint8_t>(v + a);
            else if (filt == 2) v = static_cast<uint8_t>(v + b);
            else if (filt == 3) v = static_cast<uint8_t>(v + ((static_cast<int>(a) + static_cast<int>(b)) >> 1));
            else if (filt == 4) v = static_cast<uint8_t>(v + paeth_pred(a, b, c));
            dst[i] = v;
        }
    }
    // Release raw inflated buffer before allocating out.rgb to minimize peak heap footprint.
    { std::vector<uint8_t>().swap(raw); }

    out.width = static_cast<int>(w);
    out.height = static_cast<int>(h);
    out.rgb.assign(static_cast<size_t>(w) * static_cast<size_t>(h) * 3, 0);
    int sample_stride = bit_depth / 8;
    for (uint32_t y = 0; y < h; ++y) {
        const uint8_t* src = recon.data() + static_cast<size_t>(y) * row_bytes;
        uint8_t* dst = out.rgb.data() + static_cast<size_t>(y) * static_cast<size_t>(w) * 3;
        for (uint32_t x = 0; x < w; ++x) {
            const uint8_t* px = src + static_cast<size_t>(x) * bpp;
            if (color_type == 0) {
                uint8_t g = px[0];
                dst[x * 3 + 0] = g;
                dst[x * 3 + 1] = g;
                dst[x * 3 + 2] = g;
            } else if (color_type == 2) {
                dst[x * 3 + 0] = px[0];
                dst[x * 3 + 1] = px[sample_stride];
                dst[x * 3 + 2] = px[2 * sample_stride];
            } else if (color_type == 3) {
                size_t pi = static_cast<size_t>(px[0]) * 3;
                if (pi + 2 < palette.size()) {
                    dst[x * 3 + 0] = palette[pi + 0];
                    dst[x * 3 + 1] = palette[pi + 1];
                    dst[x * 3 + 2] = palette[pi + 2];
                }
            } else if (color_type == 4) {
                uint8_t g = px[0];
                dst[x * 3 + 0] = g;
                dst[x * 3 + 1] = g;
                dst[x * 3 + 2] = g;
            } else if (color_type == 6) {
                dst[x * 3 + 0] = px[0];
                dst[x * 3 + 1] = px[sample_stride];
                dst[x * 3 + 2] = px[2 * sample_stride];
            }
        }
    }
    return true;
}
#endif

// ---- Self-contained Baseline DCT JPEG decoder (SOF0, DQT, DHT, DRI, SOS, 4:4:4/4:2:2/4:2:0/Gray) ----
struct JpegHuffTable {
    bool valid = false;
    int min_code[17] = {};
    int max_code[17] = {};
    int val_ptr[17] = {};
    std::vector<uint8_t> symbols;
};

struct JpegComp {
    int id = 0;
    int h_samp = 1;
    int v_samp = 1;
    int q_idx = 0;
    int dc_tbl = 0;
    int ac_tbl = 0;
    int dc_pred = 0;
};

static constexpr int kJpegZigZag[64] = {
     0,  1,  8, 16,  9,  2,  3, 10,
    17, 24, 32, 25, 18, 11,  4,  5,
    12, 19, 26, 33, 40, 48, 41, 34,
    27, 20, 13,  6,  7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36,
    29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46,
    53, 60, 61, 54, 47, 55, 62, 63
};

void jpeg_idct_8x8(const int block[64], uint8_t out[64]) {
    static const auto cos_tbl = []() {
        std::array<std::array<float, 8>, 8> t{};
        constexpr float kPi = 3.14159265358979323846f;
        for (int u = 0; u < 8; ++u) {
            float cu = (u == 0) ? (1.0f / std::sqrt(2.0f)) : 1.0f;
            for (int x = 0; x < 8; ++x) {
                t[u][x] = 0.5f * cu * std::cos(((2.0f * x + 1.0f) * u * kPi) / 16.0f);
            }
        }
        return t;
    }();

    float tmp[64];
    for (int y = 0; y < 8; ++y) {
        for (int x = 0; x < 8; ++x) {
            float s = 0.0f;
            for (int u = 0; u < 8; ++u) {
                s += static_cast<float>(block[y * 8 + u]) * cos_tbl[u][x];
            }
            tmp[y * 8 + x] = s;
        }
    }
    for (int x = 0; x < 8; ++x) {
        for (int y = 0; y < 8; ++y) {
            float s = 0.0f;
            for (int v = 0; v < 8; ++v) {
                s += tmp[v * 8 + x] * cos_tbl[v][y];
            }
            out[y * 8 + x] = clamp_u8(static_cast<int>(std::lround(s + 128.0f)));
        }
    }
}

bool decode_jpeg(const uint8_t* data, size_t len, RgbImage& out, std::string* err) {
    if (len < 4 || data[0] != 0xFF || data[1] != 0xD8) return false;

    int qtable[4][64] = {};
    bool qvalid[4] = {};
    JpegHuffTable dc_huff[4];
    JpegHuffTable ac_huff[4];
    int w = 0, h = 0, ncomp = 0;
    int max_h = 1, max_v = 1;
    int restart_interval = 0;
    JpegComp comps[4];

    size_t pos = 2;
    size_t sos_data_pos = 0;
    bool found_sof = false, found_sos = false;

    while (pos + 2 <= len) {
        if (data[pos] != 0xFF) { ++pos; continue; }
        while (pos < len && data[pos] == 0xFF) ++pos;
        if (pos >= len) break;
        uint8_t marker = data[pos++];
        if (marker == 0xD9) break;  // EOI
        if (marker == 0x01 || (marker >= 0xD0 && marker <= 0xD7)) continue;
        if (pos + 2 > len) break;
        uint16_t seglen = read_be16(data + pos);
        if (seglen < 2 || pos + seglen > len) break;
        const uint8_t* seg = data + pos + 2;
        size_t slen = seglen - 2;
        pos += seglen;

        if (marker == 0xDB) {  // DQT
            size_t p = 0;
            while (p < slen) {
                uint8_t pq_tq = seg[p++];
                int pq = (pq_tq >> 4) & 0xF;
                int tq = pq_tq & 0xF;
                if (tq >= 4) break;
                if (pq == 0 && p + 64 <= slen) {
                    for (int i = 0; i < 64; ++i) qtable[tq][i] = seg[p++];
                    qvalid[tq] = true;
                } else if (pq == 1 && p + 128 <= slen) {
                    for (int i = 0; i < 64; ++i) { qtable[tq][i] = read_be16(seg + p); p += 2; }
                    qvalid[tq] = true;
                } else {
                    break;
                }
            }
        } else if (marker == 0xC4) {  // DHT
            size_t p = 0;
            while (p + 17 <= slen) {
                uint8_t tc_th = seg[p++];
                int tc = (tc_th >> 4) & 0xF;
                int th = tc_th & 0xF;
                if (th >= 4 || tc > 1) break;
                int counts[17] = {};
                int tot = 0;
                for (int i = 1; i <= 16; ++i) { counts[i] = seg[p++]; tot += counts[i]; }
                if (p + static_cast<size_t>(tot) > slen) break;
                JpegHuffTable& ht = (tc == 0) ? dc_huff[th] : ac_huff[th];
                ht.symbols.assign(seg + p, seg + p + tot);
                p += static_cast<size_t>(tot);
                int code = 0, si = 0;
                for (int l = 1; l <= 16; ++l) {
                    if (counts[l] == 0) {
                        ht.max_code[l] = -1;
                    } else {
                        ht.val_ptr[l] = si;
                        ht.min_code[l] = code;
                        si += counts[l];
                        code += counts[l];
                        ht.max_code[l] = code - 1;
                    }
                    code <<= 1;
                }
                ht.valid = true;
            }
        } else if (marker == 0xDD && slen >= 2) {  // DRI
            restart_interval = read_be16(seg);
        } else if (marker == 0xC0) {  // SOF0 Baseline DCT
            if (slen < 6 || seg[0] != 8) {
                if (err) *err = "Only 8-bit baseline JPEG (SOF0) is supported";
                return false;
            }
            h = read_be16(seg + 1);
            w = read_be16(seg + 3);
            ncomp = seg[5];
            if ((ncomp != 1 && ncomp != 3) || slen < static_cast<size_t>(6 + ncomp * 3)) {
                if (err) *err = "Unsupported JPEG component count";
                return false;
            }
            max_h = max_v = 1;
            for (int c = 0; c < ncomp; ++c) {
                comps[c].id = seg[6 + c * 3];
                comps[c].h_samp = (seg[6 + c * 3 + 1] >> 4) & 0xF;
                comps[c].v_samp = seg[6 + c * 3 + 1] & 0xF;
                comps[c].q_idx = seg[6 + c * 3 + 2];
                if (comps[c].h_samp < 1 || comps[c].h_samp > 2 || comps[c].v_samp < 1 || comps[c].v_samp > 2 ||
                    comps[c].q_idx >= 4) {
                    if (err) *err = "Unsupported JPEG subsampling or quantization index";
                    return false;
                }
                max_h = std::max(max_h, comps[c].h_samp);
                max_v = std::max(max_v, comps[c].v_samp);
            }
            found_sof = true;
        } else if (marker == 0xC2) {
            if (err) *err = "Progressive JPEG (SOF2) is not supported; re-encode as baseline JPEG or PNG";
            return false;
        } else if (marker == 0xDA) {  // SOS
            if (!found_sof || slen < 1) break;
            int ns = seg[0];
            if (ns != ncomp || slen < static_cast<size_t>(1 + ns * 2)) break;
            for (int i = 0; i < ns; ++i) {
                int cid = seg[1 + i * 2];
                uint8_t td_ta = seg[1 + i * 2 + 1];
                for (int c = 0; c < ncomp; ++c) {
                    if (comps[c].id == cid) {
                        comps[c].dc_tbl = (td_ta >> 4) & 0xF;
                        comps[c].ac_tbl = td_ta & 0xF;
                    }
                }
            }
            sos_data_pos = pos;
            found_sos = true;
            break;
        }
    }

    if (!found_sof || !found_sos || w <= 0 || h <= 0) {
        if (err) *err = "Incomplete or unsupported JPEG stream";
        return false;
    }
    if (w > kMaxDecodedImageDim || h > kMaxDecodedImageDim ||
        static_cast<uint64_t>(w) * static_cast<uint64_t>(h) > kMaxDecodedPixels) {
        if (err) *err = "JPEG dimensions exceed limit";
        return false;
    }
    for (int c = 0; c < ncomp; ++c) {
        if (!qvalid[comps[c].q_idx] || comps[c].dc_tbl >= 4 || comps[c].ac_tbl >= 4 ||
            !dc_huff[comps[c].dc_tbl].valid || !ac_huff[comps[c].ac_tbl].valid) {
            if (err) *err = "Missing JPEG Huffman or quantization table";
            return false;
        }
    }

    // Bit reader with JPEG 0xFF 0x00 byte-unstuffing and hard EOF abort (prevents truncated-JPEG CPU DoS!)
    size_t bpos = sos_data_pos;
    uint32_t bitbuf = 0;
    int bitcnt = 0;
    bool eof_err = false;
    auto next_bit = [&]() -> int {
        if (eof_err) return -1;
        if (bitcnt == 0) {
            if (bpos >= len) {
                eof_err = true;
                return -1;
            }
            uint8_t byte = data[bpos++];
            if (byte == 0xFF) {
                while (bpos < len && data[bpos] == 0xFF) ++bpos;  // skip 0xFF fill bytes
                if (bpos >= len) {
                    eof_err = true;
                    return -1;
                }
                if (data[bpos] == 0x00) {
                    ++bpos;  // stuffed 0xFF
                } else if (data[bpos] >= 0xD0 && data[bpos] <= 0xD7) {
                    ++bpos;  // restart marker
                    if (bpos >= len) { eof_err = true; return -1; }
                    byte = data[bpos++];
                } else {
                    // EOI (0xD9) or unexpected marker before scan finished
                    eof_err = true;
                    return -1;
                }
            }
            bitbuf = byte;
            bitcnt = 8;
        }
        --bitcnt;
        return static_cast<int>((bitbuf >> bitcnt) & 1u);
    };
    auto read_bits = [&](int n) -> int {
        int v = 0;
        for (int i = 0; i < n; ++i) {
            int b = next_bit();
            if (b < 0) return 0;
            v = (v << 1) | b;
        }
        return v;
    };
    auto extend_sign = [](int v, int n) -> int {
        if (n == 0) return 0;
        int vt = 1 << (n - 1);
        return (v < vt) ? (v + ((-1) << n) + 1) : v;
    };
    auto decode_huff = [&](const JpegHuffTable& ht) -> int {
        int code = 0;
        for (int l = 1; l <= 16; ++l) {
            int b = next_bit();
            if (b < 0) return -1;
            code = (code << 1) | b;
            if (ht.max_code[l] >= 0 && code <= ht.max_code[l]) {
                int idx = ht.val_ptr[l] + (code - ht.min_code[l]);
                if (idx >= 0 && static_cast<size_t>(idx) < ht.symbols.size()) {
                    return ht.symbols[idx];
                }
                return -1;
            }
        }
        return -1;
    };

    const int mcu_w = max_h * 8;
    const int mcu_h = max_v * 8;
    const int n_mcu_x = (w + mcu_w - 1) / mcu_w;
    const int n_mcu_y = (h + mcu_h - 1) / mcu_h;

    out.width = w;
    out.height = h;
    out.rgb.assign(static_cast<size_t>(w) * static_cast<size_t>(h) * 3, 0);

    int mcu_count = 0;
    uint8_t comp_buf[3][16][16] = {};  // up to 2x2 8x8 blocks per MCU

    for (int my = 0; my < n_mcu_y; ++my) {
        for (int mx = 0; mx < n_mcu_x; ++mx) {
            if (restart_interval > 0 && mcu_count > 0 && (mcu_count % restart_interval) == 0) {
                bitcnt = 0;
                for (int c = 0; c < ncomp; ++c) comps[c].dc_pred = 0;
                // Skip RST marker if sitting right at bpos
                if (bpos + 1 < len && data[bpos] == 0xFF && data[bpos + 1] >= 0xD0 && data[bpos + 1] <= 0xD7) {
                    bpos += 2;
                }
            }
            for (int c = 0; c < ncomp; ++c) {
                const auto& dc_t = dc_huff[comps[c].dc_tbl];
                const auto& ac_t = ac_huff[comps[c].ac_tbl];
                const int* qt = qtable[comps[c].q_idx];
                for (int bv = 0; bv < comps[c].v_samp; ++bv) {
                    for (int bh = 0; bh < comps[c].h_samp; ++bh) {
                        int coeff[64] = {};
                        int s = decode_huff(dc_t);
                        if (eof_err || s < 0 || s > 15) {
                            if (err) *err = eof_err ? "Truncated JPEG entropy stream" : "Corrupt JPEG DC Huffman symbol";
                            return false;
                        }
                        int diff = extend_sign(read_bits(s), s);
                        if (eof_err) {
                            if (err) *err = "Truncated JPEG DC bits";
                            return false;
                        }
                        int64_t next_dc = static_cast<int64_t>(comps[c].dc_pred) + diff;
                        next_dc = std::clamp<int64_t>(next_dc, -32768, 32767);
                        comps[c].dc_pred = static_cast<int>(next_dc);
                        int64_t dc_prod = static_cast<int64_t>(comps[c].dc_pred) * static_cast<int64_t>(qt[0]);
                        coeff[0] = static_cast<int>(std::clamp<int64_t>(dc_prod, -1000000, 1000000));
                        for (int k = 1; k < 64; ) {
                            int rs = decode_huff(ac_t);
                            if (eof_err || rs < 0) {
                                if (err) *err = eof_err ? "Truncated JPEG AC stream" : "Corrupt JPEG AC Huffman symbol";
                                return false;
                            }
                            int r = (rs >> 4) & 0xF;
                            int sz = rs & 0xF;
                            if (sz == 0) {
                                if (r == 15) { k += 16; continue; }
                                break;  // EOB
                            }
                            k += r;
                            if (k >= 64) break;
                            int val = extend_sign(read_bits(sz), sz);
                            if (eof_err) {
                                if (err) *err = "Truncated JPEG AC bits";
                                return false;
                            }
                            int64_t ac_prod = static_cast<int64_t>(val) * static_cast<int64_t>(qt[k]);
                            coeff[kJpegZigZag[k]] = static_cast<int>(std::clamp<int64_t>(ac_prod, -1000000, 1000000));
                            ++k;
                        }
                        uint8_t blk[64];
                        jpeg_idct_8x8(coeff, blk);
                        for (int y = 0; y < 8; ++y) {
                            for (int x = 0; x < 8; ++x) {
                                comp_buf[c][bv * 8 + y][bh * 8 + x] = blk[y * 8 + x];
                            }
                        }
                    }
                }
            }

            // Write MCU pixels to RGB output
            for (int y = 0; y < mcu_h; ++y) {
                int py = my * mcu_h + y;
                if (py >= h) break;
                uint8_t* dst = out.rgb.data() + static_cast<size_t>(py) * static_cast<size_t>(w) * 3;
                for (int x = 0; x < mcu_w; ++x) {
                    int px = mx * mcu_w + x;
                    if (px >= w) break;
                    if (ncomp == 1) {
                        uint8_t g = comp_buf[0][y][x];
                        dst[px * 3 + 0] = g;
                        dst[px * 3 + 1] = g;
                        dst[px * 3 + 2] = g;
                    } else {
                        int y_v = comp_buf[0][(y * comps[0].v_samp) / max_v][(x * comps[0].h_samp) / max_h];
                        int cb = comp_buf[1][(y * comps[1].v_samp) / max_v][(x * comps[1].h_samp) / max_h] - 128;
                        int cr = comp_buf[2][(y * comps[2].v_samp) / max_v][(x * comps[2].h_samp) / max_h] - 128;
                        int r = y_v + static_cast<int>(1.402f * cr);
                        int g = y_v - static_cast<int>(0.344136f * cb + 0.714136f * cr);
                        int b = y_v + static_cast<int>(1.772f * cb);
                        dst[px * 3 + 0] = clamp_u8(r);
                        dst[px * 3 + 1] = clamp_u8(g);
                        dst[px * 3 + 2] = clamp_u8(b);
                    }
                }
            }
            ++mcu_count;
        }
    }
    return true;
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
        t['-'] = 62;  // URL-safe variant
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
        int8_t v = dec_tbl[c];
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

bool decode_image_bytes(const uint8_t* data, size_t len, RgbImage& out, std::string* err) {
    if (!data || len < 4) {
        if (err) *err = "Empty or truncated image payload";
        return false;
    }
    if (len >= 8 && data[0] == 0x89 && data[1] == 'P' && data[2] == 'N' && data[3] == 'G') {
#ifdef SPARK_HAS_ZLIB
        return decode_png(data, len, out, err);
#else
        if (err) *err = "PNG decoding requires zlib (build with zlib1g-dev)";
        return false;
#endif
    }
    if (data[0] == 0xFF && data[1] == 0xD8) {
        return decode_jpeg(data, len, out, err);
    }
    if (data[0] == 'B' && data[1] == 'M') {
        return decode_bmp(data, len, out, err);
    }
    if (data[0] == 'P' && (data[1] == '6' || data[1] == '3')) {
        return decode_ppm(data, len, out, err);
    }
    if (err) *err = "Unsupported image format (supported: PNG, baseline JPEG, BMP, PPM)";
    return false;
}

bool decode_image_url(std::string_view url, RgbImage& out, std::string* err) {
    if (url.empty()) {
        if (err) *err = "Empty image_url";
        return false;
    }
    if (url.rfind("http://", 0) == 0 || url.rfind("https://", 0) == 0) {
        if (err) *err = "Remote HTTP(S) image_url fetching is disabled; pass a data:image/<type>;base64,... URI";
        return false;
    }
    std::string_view b64 = url;
    if (url.rfind("data:", 0) == 0) {
        size_t comma = url.find(',');
        if (comma == std::string_view::npos) {
            if (err) *err = "Malformed data: URI in image_url";
            return false;
        }
        b64 = url.substr(comma + 1);
    }
    std::vector<uint8_t> raw;
    if (!decode_base64(b64, raw)) {
        if (err) *err = "Invalid base64 payload in image_url";
        return false;
    }
    return decode_image_bytes(raw.data(), raw.size(), out, err);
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

    // 0. Enforce maximum aspect ratio (target box pads extreme strips via centered gray padding)
    if (w > h * max_ratio) {
        h = std::max(1.0, w / max_ratio);
    } else if (h > w * max_ratio) {
        w = std::max(1.0, h / max_ratio);
    }

    // 1. Scale up if total pixels < min_pixels (matching image_processor.py)
    if (min_pix > 0.0 && w * h < min_pix) {
        double scale = std::sqrt(min_pix / (w * h));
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

    int n_tok = eval_grid(w, h, out_best_w, out_best_h, out_n_vit_h, out_n_vit_w, out_n_llm_h, out_n_llm_w);
    if (n_tok > max_tok || out_n_vit_h > kMaxVitGridSide || out_n_vit_w > kMaxVitGridSide) {
        // Binary search largest ratio in (0, 1] whose LLM token count <= max_tok and ViT grid <= 512x512
        double lo = 0.0, hi = 1.0;
        for (int iter = 0; iter < 40; ++iter) {
            double mid = 0.5 * (lo + hi);
            int bw, bh, vh, vw, lh, lw;
            int nt = eval_grid(w * mid, h * mid, bw, bh, vh, vw, lh, lw);
            if (nt <= max_tok && vh <= kMaxVitGridSide && vw <= kMaxVitGridSide) lo = mid;
            else hi = mid;
        }
        eval_grid(w * lo, h * lo, out_best_w, out_best_h, out_n_vit_h, out_n_vit_w, out_n_llm_h, out_n_llm_w);
    }
    // Hard clamp safety against floating-point edge cases so Rank 0 never emits > 512 ViT grid side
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

    // Aspect-preserving bilinear resize + centered pad with RGB (127, 127, 127) (matching ImageOps.pad)
    double scale = std::min(static_cast<double>(best_w) / img.width,
                            static_cast<double>(best_h) / img.height);
    int rw = std::max(1, std::min(best_w, static_cast<int>(std::lround(img.width * scale))));
    int rh = std::max(1, std::min(best_h, static_cast<int>(std::lround(img.height * scale))));
    int pad_x = (best_w - rw) / 2;
    int pad_y = (best_h - rh) / 2;

    std::vector<uint8_t> canvas(static_cast<size_t>(best_w) * static_cast<size_t>(best_h) * 3, 127);
    for (int y = 0; y < rh; ++y) {
        double sy = (static_cast<double>(y) + 0.5) * (static_cast<double>(img.height) / rh) - 0.5;
        int y0 = std::clamp(static_cast<int>(std::floor(sy)), 0, img.height - 1);
        int y1 = std::min(img.height - 1, y0 + 1);
        double fy = std::clamp(sy - y0, 0.0, 1.0);
        for (int x = 0; x < rw; ++x) {
            double sx = (static_cast<double>(x) + 0.5) * (static_cast<double>(img.width) / rw) - 0.5;
            int x0 = std::clamp(static_cast<int>(std::floor(sx)), 0, img.width - 1);
            int x1 = std::min(img.width - 1, x0 + 1);
            double fx = std::clamp(sx - x0, 0.0, 1.0);

            size_t dst_off = (static_cast<size_t>(pad_y + y) * best_w + (pad_x + x)) * 3;
            const uint8_t* p00 = img.rgb.data() + (static_cast<size_t>(y0) * img.width + x0) * 3;
            const uint8_t* p10 = img.rgb.data() + (static_cast<size_t>(y0) * img.width + x1) * 3;
            const uint8_t* p01 = img.rgb.data() + (static_cast<size_t>(y1) * img.width + x0) * 3;
            const uint8_t* p11 = img.rgb.data() + (static_cast<size_t>(y1) * img.width + x1) * 3;
            for (int c = 0; c < 3; ++c) {
                double top = p00[c] * (1.0 - fx) + p10[c] * fx;
                double bot = p01[c] * (1.0 - fx) + p11[c] * fx;
                canvas[dst_off + c] = clamp_u8(static_cast<int>(std::lround(top * (1.0 - fy) + bot * fy)));
            }
        }
    }

    // Patchify [n_vit_h * n_vit_w, 3, p, p] BF16 with ((x / 255.0) - 0.5) / 0.5 normalization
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
                    int cy = py * p + dy;
                    for (int dx = 0; dx < p; ++dx) {
                        int cx = px * p + dx;
                        uint8_t pix = canvas[(static_cast<size_t>(cy) * best_w + cx) * 3 + c];
                        float norm = (static_cast<float>(pix) / 255.0f - 0.5f) / 0.5f;
                        dst[(c * p + dy) * p + dx] = f32_to_bf16(norm);
                    }
                }
            }
        }
    }

    // Build token_types: [IMAGE_START] + ([IMAGE]*n_llm_w + [IMAGE_NEWLINE]) * n_llm_h + [IMAGE_END]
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
    uint32_t cnt = static_cast<uint32_t>(images.size());
    push_pod(cnt);
    for (const auto& img : images) {
        push_pod(img.start);
        push_pod(img.n_vit_h);
        push_pod(img.n_vit_w);
        push_pod(img.n_llm_h);
        push_pod(img.n_llm_w);
        uint32_t tlen = static_cast<uint32_t>(img.types.size());
        uint32_t plen = static_cast<uint32_t>(img.patches_bf16.size());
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
        if (p_root == 0 || p_root > 128 || p_root * p_root != pp) {
            return false;
        }
        const size_t patch_bytes = static_cast<size_t>(plen) * sizeof(uint16_t);
        if (tlen > len - pos || patch_bytes > (len - pos - tlen)) return false;
        img.types.resize(tlen);
        if (tlen > 0) {
            std::memcpy(img.types.data(), data + pos, tlen);
            pos += tlen;
        }
        int img_tok_cnt = 0;
        for (int8_t t : img.types) {
            if (t != kTokenTypeImage &&
                t != kTokenTypeImageStart &&
                t != kTokenTypeImageNewline &&
                t != kTokenTypeImageEnd) {
                return false;
            }
            if (t == kTokenTypeImage) ++img_tok_cnt;
        }
        if (img_tok_cnt != img.n_llm_h * img.n_llm_w) {
            return false;
        }
        img.patches_bf16.resize(plen);
        if (plen > 0) {
            std::memcpy(img.patches_bf16.data(), data + pos, static_cast<size_t>(plen) * sizeof(uint16_t));
            pos += static_cast<size_t>(plen) * sizeof(uint16_t);
        }
    }
    return pos == len;
}

VisionEncoder::VisionEncoder(const WeightStore& weights, const ModelConfig& cfg)
    : weights_(weights), cfg_(cfg) {
    if (!weights_.has("vision.patch_embed.proj.weight") || !weights_.has("aligner.w2.weight")) {
        available_ = false;
        return;
    }
    int detected = 0;
    while (weights_.has("vision.blocks." + std::to_string(detected) + ".norm1.weight")) {
        ++detected;
    }
    n_layers_ = (cfg_.vision_n_layers > 0 && detected >= cfg_.vision_n_layers)
                    ? cfg_.vision_n_layers
                    : detected;
    available_ = (n_layers_ > 0);
}

void VisionEncoder::encode(const ImageInput& img,
                           __nv_bfloat16* out_aligner_dev,
                           ScratchArena& scratch,
                           cudaStream_t stream) const {
    if (!available_) {
        throw std::runtime_error("VisionEncoder::encode called without vision weights loaded in .spkw");
    }
    const int n_h = img.n_vit_h;
    const int n_w = img.n_vit_w;
    const int N = n_h * n_w;
    const int Vdim = cfg_.vision_dim;
    const int n_heads = cfg_.vision_n_heads;
    const int head_dim = Vdim / n_heads;
    const int inter = cfg_.vision_inter_dim;
    const int p = cfg_.vision_patch_size;
    const int r = cfg_.vision_downsample_ratio;
    const int patch_dim = 3 * p * p;
    const int n_llm = img.n_llm_h * img.n_llm_w;
    const int llm_dim = cfg_.hidden_size;
    constexpr float kVisionNormEps = 1e-6f;

    if (n_h <= 0 || n_w <= 0 || r <= 0 || n_heads <= 0 || (Vdim % n_heads) != 0 ||
        img.n_llm_h != (n_h + r - 1) / r || img.n_llm_w != (n_w + r - 1) / r ||
        N <= 0 || img.patches_bf16.size() != static_cast<size_t>(N) * patch_dim) {
        throw std::invalid_argument("VisionEncoder::encode: malformed patch/aligner dimensions");
    }

    auto apply_norm = [&](const __nv_bfloat16* in, const std::string& wname, __nv_bfloat16* dst, int rows, int d) {
        const auto& nw = weights_.get(wname);
        kernels::launch_rmsnorm(in,
                                nw.dtype == TensorDType::BF16 ? static_cast<const __nv_bfloat16*>(nw.data) : nullptr,
                                nw.dtype == TensorDType::FP32 ? static_cast<const float*>(nw.data) : nullptr,
                                dst, rows, d, kVisionNormEps, stream);
    };
    auto apply_bias = [&](__nv_bfloat16* buf, const std::string& bname, int rows, int d) {
        const auto* bw = weights_.find(bname);
        if (!bw) return;
        kernels::launch_add_bias_bf16(buf,
                                      bw->dtype == TensorDType::BF16 ? static_cast<const __nv_bfloat16*>(bw->data) : nullptr,
                                      bw->dtype == TensorDType::FP32 ? static_cast<const float*>(bw->data) : nullptr,
                                      rows, d, stream);
    };

    const size_t base_mark = scratch.mark();

    // 1. Patch embedding: [N, 3*p*p] -> [N, Vdim] (free patches_dev immediately after linear projection)
    auto* x = scratch.alloc<__nv_bfloat16>(static_cast<size_t>(N) * Vdim);
    {
        const size_t patch_mark = scratch.mark();
        auto* patches_dev = scratch.alloc<__nv_bfloat16>(static_cast<size_t>(N) * patch_dim);
        SPARK_CUDA_CHECK(cudaMemcpyAsync(patches_dev, img.patches_bf16.data(),
                                         img.patches_bf16.size() * sizeof(uint16_t),
                                         cudaMemcpyHostToDevice, stream));
        kernels::launch_linear(patches_dev, weights_.get("vision.patch_embed.proj.weight"), x, N, Vdim, patch_dim, false, stream);
        apply_bias(x, "vision.patch_embed.proj.bias", N, Vdim);
        scratch.restore(patch_mark);
    }

    auto* x_norm = scratch.alloc<__nv_bfloat16>(static_cast<size_t>(N) * Vdim);
    {
        const size_t vit_mark = scratch.mark();
        // 2. Precompute 2D RoPE cos/sin [N, head_dim / 2]
        auto* cos_2d = scratch.alloc<float>(static_cast<size_t>(N) * (head_dim / 2));
        auto* sin_2d = scratch.alloc<float>(static_cast<size_t>(N) * (head_dim / 2));
        kernels::launch_vision_precompute_2d_rope(cos_2d, sin_2d, n_h, n_w, head_dim, cfg_.vision_rope_theta, stream);

        auto* sub_o = scratch.alloc<__nv_bfloat16>(static_cast<size_t>(N) * Vdim);
        const float sdpa_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
        const size_t layer_mark = scratch.mark();

        // 3. Run all ViT blocks, scoping Attention vs SwiGLU MLP temporaries independently (~50% lower peak scratch!)
        for (int l = 0; l < n_layers_; ++l) {
            const std::string pfx = "vision.blocks." + std::to_string(l) + ".";
            {
                apply_norm(x, pfx + "norm1.weight", x_norm, N, Vdim);
                auto* qkv    = scratch.alloc<__nv_bfloat16>(static_cast<size_t>(N) * 3 * Vdim);
                auto* q      = scratch.alloc<__nv_bfloat16>(static_cast<size_t>(N) * Vdim);
                auto* k      = scratch.alloc<__nv_bfloat16>(static_cast<size_t>(N) * Vdim);
                auto* v      = scratch.alloc<__nv_bfloat16>(static_cast<size_t>(N) * Vdim);
                auto* attn_o = scratch.alloc<__nv_bfloat16>(static_cast<size_t>(N) * Vdim);
                kernels::launch_linear(x_norm, weights_.get(pfx + "attn.wqkv.weight"), qkv, N, 3 * Vdim, Vdim, false, stream);
                apply_bias(qkv, pfx + "attn.wqkv.bias", N, 3 * Vdim);
                kernels::launch_vision_qkv_split_2d_rope(qkv, cos_2d, sin_2d, q, k, v, N, n_heads, head_dim, stream);
                kernels::launch_vision_sdpa(q, k, v, attn_o, N, n_heads, head_dim, sdpa_scale, stream);
                kernels::launch_linear(attn_o, weights_.get(pfx + "attn.wo.weight"), sub_o, N, Vdim, Vdim, false, stream);
                apply_bias(sub_o, pfx + "attn.wo.bias", N, Vdim);
                kernels::launch_add_bf16_inplace(x, sub_o, static_cast<size_t>(N) * Vdim, stream);
                scratch.restore(layer_mark);
            }

            {
                apply_norm(x, pfx + "norm2.weight", x_norm, N, Vdim);
                auto* mlp_gu = scratch.alloc<__nv_bfloat16>(static_cast<size_t>(N) * 2 * inter);
                auto* mlp_a  = scratch.alloc<__nv_bfloat16>(static_cast<size_t>(N) * inter);
                kernels::launch_linear(x_norm, weights_.get(pfx + "mlp.w1.weight"), mlp_gu, N, 2 * inter, Vdim, false, stream);
                kernels::launch_vision_swiglu_chunk(mlp_gu, mlp_a, N, inter, stream);
                kernels::launch_linear(mlp_a, weights_.get(pfx + "mlp.w2.weight"), sub_o, N, Vdim, inter, false, stream);
                kernels::launch_add_bf16_inplace(x, sub_o, static_cast<size_t>(N) * Vdim, stream);
                scratch.restore(layer_mark);
            }
        }

        // 4. Final ViT RMSNorm (writes x_norm, allowing vit_mark temporaries to be released before Aligner)
        apply_norm(x, "vision.norm.weight", x_norm, N, Vdim);
        scratch.restore(vit_mark);
    }

    // 5. 3x3 Aligner: unfold -> w1 + bias -> exact GELU -> w2 + bias -> [n_llm, llm_dim]
    const int unfold_dim = Vdim * r * r;
    auto* unfolded = scratch.alloc<__nv_bfloat16>(static_cast<size_t>(n_llm) * unfold_dim);
    auto* al_mid   = scratch.alloc<__nv_bfloat16>(static_cast<size_t>(n_llm) * llm_dim);
    kernels::launch_vision_aligner_unfold(x_norm, unfolded, n_h, n_w, Vdim, r, stream);
    kernels::launch_linear(unfolded, weights_.get("aligner.w1.weight"), al_mid, n_llm, llm_dim, unfold_dim, false, stream);
    apply_bias(al_mid, "aligner.w1.bias", n_llm, llm_dim);
    kernels::launch_gelu_exact_bf16(al_mid, static_cast<size_t>(n_llm) * llm_dim, stream);
    kernels::launch_linear(al_mid, weights_.get("aligner.w2.weight"), out_aligner_dev, n_llm, llm_dim, llm_dim, false, stream);
    apply_bias(out_aligner_dev, "aligner.w2.bias", n_llm, llm_dim);

    scratch.restore(base_mark);
}

}  // namespace spark
