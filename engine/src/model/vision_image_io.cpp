#include "spark/vision.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>

#ifdef SPARK_HAS_ZLIB
#include <zlib.h>
#endif

namespace spark {

namespace {

inline uint8_t clamp_u8(int v) {
    return static_cast<uint8_t>(v < 0 ? 0 : (v > 255 ? 255 : v));
}

inline uint32_t read_be32(const uint8_t* p) {
    return (static_cast<uint32_t>(p[0]) << 24) | (static_cast<uint32_t>(p[1]) << 16) |
           (static_cast<uint32_t>(p[2]) << 8) | static_cast<uint32_t>(p[3]);
}

inline uint16_t read_be16(const uint8_t* p) {
    return static_cast<uint16_t>((static_cast<uint16_t>(p[0]) << 8) | p[1]);
}

inline uint32_t read_le32(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

inline uint16_t read_le16(const uint8_t* p) {
    return static_cast<uint16_t>(p[0] | (static_cast<uint16_t>(p[1]) << 8));
}

constexpr int kMaxDecodedImageDim = 8192;
constexpr uint64_t kMaxDecodedPixels = 16ULL * 1024 * 1024;  // 16 MP max (~64 MiB RGB)

// ---- PPM (P6 binary / P3 ASCII) decoder ----
bool decode_ppm(const uint8_t* data, size_t len, RgbImage& out, std::string* err) {
    if (len < 3 || data[0] != 'P' || (data[1] != '6' && data[1] != '3')) return false;
    const bool is_bin = (data[1] == '6');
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
        if (data[pos] == '\r' && pos + 1 < len && data[pos + 1] == '\n') pos += 2;
        else ++pos;
    } else {
        skip_ws_comments();
    }
    const size_t npix = static_cast<size_t>(w) * static_cast<size_t>(h) * 3;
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
    const uint32_t pix_off = read_le32(data + 10);
    const uint32_t dib_sz = read_le32(data + 14);
    if (dib_sz < 40 || pix_off >= len) {
        if (err) *err = "Unsupported BMP DIB header";
        return false;
    }
    const int32_t w = static_cast<int32_t>(read_le32(data + 18));
    const int32_t h_raw = static_cast<int32_t>(read_le32(data + 22));
    const uint16_t bpp = read_le16(data + 28);
    const uint32_t comp = read_le32(data + 30);
    if (w <= 0 || h_raw == 0 || (bpp != 24 && bpp != 32) || comp != 0) {
        if (err) *err = "Only uncompressed 24/32-bit BI_RGB BMP is supported";
        return false;
    }
    const int64_t h64 = static_cast<int64_t>(h_raw);
    const bool top_down = (h64 < 0);
    const int64_t h_abs = top_down ? -h64 : h64;
    if (w > kMaxDecodedImageDim || h_abs > kMaxDecodedImageDim ||
        static_cast<uint64_t>(w) * static_cast<uint64_t>(h_abs) > kMaxDecodedPixels) {
        if (err) *err = "BMP dimensions exceed limit";
        return false;
    }
    const int h = static_cast<int>(h_abs);
    const int bytes_pp = bpp / 8;
    const size_t row_stride = ((static_cast<size_t>(w) * bytes_pp + 3u) & ~3u);
    if (pix_off + row_stride * static_cast<size_t>(h) > len) {
        if (err) *err = "Truncated BMP pixel payload";
        return false;
    }
    out.width = w;
    out.height = h;
    out.rgb.resize(static_cast<size_t>(w) * static_cast<size_t>(h) * 3);
    for (int y = 0; y < h; ++y) {
        const int src_y = top_down ? y : (h - 1 - y);
        const uint8_t* src = data + pix_off + static_cast<size_t>(src_y) * row_stride;
        uint8_t* dst = out.rgb.data() + static_cast<size_t>(y) * static_cast<size_t>(w) * 3;
        for (int x = 0; x < w; ++x) {
            dst[x * 3 + 0] = src[x * bytes_pp + 2];
            dst[x * 3 + 1] = src[x * bytes_pp + 1];
            dst[x * 3 + 2] = src[x * bytes_pp + 0];
        }
    }
    return true;
}

#ifdef SPARK_HAS_ZLIB
// ---- PNG decoder (zlib inflate + all 5 scanline filters + color types 0,2,3,4,6, 8/16-bit) ----
inline uint8_t paeth_pred(uint8_t a, uint8_t b, uint8_t c) {
    const int p = static_cast<int>(a) + static_cast<int>(b) - static_cast<int>(c);
    const int pa = std::abs(p - static_cast<int>(a));
    const int pb = std::abs(p - static_cast<int>(b));
    const int pc = std::abs(p - static_cast<int>(c));
    if (pa <= pb && pa <= pc) return a;
    return (pb <= pc) ? b : c;
}

struct PngHeaderAndData {
    uint32_t w = 0;
    uint32_t h = 0;
    uint8_t bit_depth = 0;
    uint8_t color_type = 0;
    uint8_t interlace = 0;
    int channels = 0;
    std::vector<uint8_t> palette;
    std::vector<uint8_t> idat;
};

bool parse_and_inflate_png(const uint8_t* data,
                           size_t len,
                           PngHeaderAndData& hdr,
                           std::vector<uint8_t>& raw,
                           std::string* err) {
    bool got_ihdr = false;
    size_t pos = 8;
    while (pos + 12 <= len) {
        const uint32_t clen = read_be32(data + pos);
        const char* ctype = reinterpret_cast<const char*>(data + pos + 4);
        pos += 8;
        if (clen > len - pos - 4) {
            if (err) *err = "Truncated PNG chunk";
            return false;
        }
        if (std::memcmp(ctype, "IHDR", 4) == 0 && clen >= 13) {
            hdr.w = read_be32(data + pos);
            hdr.h = read_be32(data + pos + 4);
            hdr.bit_depth = data[pos + 8];
            hdr.color_type = data[pos + 9];
            hdr.interlace = data[pos + 12];
            got_ihdr = true;
        } else if (std::memcmp(ctype, "PLTE", 4) == 0) {
            hdr.palette.assign(data + pos, data + pos + clen);
        } else if (std::memcmp(ctype, "IDAT", 4) == 0) {
            hdr.idat.insert(hdr.idat.end(), data + pos, data + pos + clen);
        } else if (std::memcmp(ctype, "IEND", 4) == 0) {
            break;
        }
        pos += clen + 4;
    }

    if (!got_ihdr || hdr.w == 0 || hdr.h == 0 || hdr.idat.empty()) {
        if (err) *err = "Invalid PNG missing IHDR or IDAT";
        return false;
    }
    if (hdr.interlace != 0) {
        if (err) *err = "Interlaced Adam7 PNG is not supported";
        return false;
    }
    if (hdr.bit_depth != 8 && hdr.bit_depth != 16) {
        if (err) *err = "Only 8-bit and 16-bit PNG are supported";
        return false;
    }
    if (hdr.color_type == 3 && hdr.bit_depth != 8) {
        if (err) *err = "PNG indexed palette requires 8-bit depth";
        return false;
    }
    if (hdr.w > kMaxDecodedImageDim || hdr.h > kMaxDecodedImageDim ||
        static_cast<uint64_t>(hdr.w) * static_cast<uint64_t>(hdr.h) > kMaxDecodedPixels) {
        if (err) *err = "PNG dimensions exceed limit";
        return false;
    }

    if (hdr.color_type == 0 || hdr.color_type == 3) hdr.channels = 1;
    else if (hdr.color_type == 2) hdr.channels = 3;
    else if (hdr.color_type == 4) hdr.channels = 2;
    else if (hdr.color_type == 6) hdr.channels = 4;
    else {
        if (err) *err = "Unsupported PNG color type";
        return false;
    }

    const int bpp = hdr.channels * (hdr.bit_depth / 8);
    const size_t row_bytes = static_cast<size_t>(hdr.w) * static_cast<size_t>(bpp);
    const size_t raw_size = static_cast<size_t>(hdr.h) * (1 + row_bytes);
    raw.resize(raw_size);

    z_stream zs{};
    if (inflateInit(&zs) != Z_OK) {
        if (err) *err = "zlib inflateInit failed";
        return false;
    }
    zs.next_in = hdr.idat.data();
    zs.avail_in = static_cast<uInt>(hdr.idat.size());
    zs.next_out = raw.data();
    zs.avail_out = static_cast<uInt>(raw.size());
    const int zret = inflate(&zs, Z_FINISH);
    inflateEnd(&zs);
    if (zret != Z_STREAM_END || zs.total_out < raw_size) {
        if (err) *err = "PNG zlib decompression failed or truncated";
        return false;
    }
    return true;
}

bool unfilter_and_convert_png(const PngHeaderAndData& hdr,
                              std::vector<uint8_t>& raw,
                              RgbImage& out,
                              std::string* err) {
    const int bpp = hdr.channels * (hdr.bit_depth / 8);
    const size_t row_bytes = static_cast<size_t>(hdr.w) * static_cast<size_t>(bpp);
    std::vector<uint8_t> recon(static_cast<size_t>(hdr.h) * row_bytes, 0);
    for (uint32_t y = 0; y < hdr.h; ++y) {
        const uint8_t filt = raw[static_cast<size_t>(y) * (1 + row_bytes)];
        if (filt > 4) {
            if (err) *err = "Unsupported PNG scanline filter type";
            return false;
        }
        const uint8_t* src = raw.data() + static_cast<size_t>(y) * (1 + row_bytes) + 1;
        uint8_t* dst = recon.data() + static_cast<size_t>(y) * row_bytes;
        const uint8_t* prev = (y > 0) ? (recon.data() + static_cast<size_t>(y - 1) * row_bytes) : nullptr;
        for (size_t i = 0; i < row_bytes; ++i) {
            const uint8_t a = (i >= static_cast<size_t>(bpp)) ? dst[i - bpp] : 0;
            const uint8_t b = prev ? prev[i] : 0;
            const uint8_t c = (prev && i >= static_cast<size_t>(bpp)) ? prev[i - bpp] : 0;
            uint8_t v = src[i];
            if (filt == 1) v = static_cast<uint8_t>(v + a);
            else if (filt == 2) v = static_cast<uint8_t>(v + b);
            else if (filt == 3) v = static_cast<uint8_t>(v + ((static_cast<int>(a) + static_cast<int>(b)) >> 1));
            else if (filt == 4) v = static_cast<uint8_t>(v + paeth_pred(a, b, c));
            dst[i] = v;
        }
    }
    { std::vector<uint8_t>().swap(raw); }

    out.width = static_cast<int>(hdr.w);
    out.height = static_cast<int>(hdr.h);
    out.rgb.assign(static_cast<size_t>(hdr.w) * static_cast<size_t>(hdr.h) * 3, 0);
    const int sample_stride = hdr.bit_depth / 8;
    for (uint32_t y = 0; y < hdr.h; ++y) {
        const uint8_t* src = recon.data() + static_cast<size_t>(y) * row_bytes;
        uint8_t* dst = out.rgb.data() + static_cast<size_t>(y) * static_cast<size_t>(hdr.w) * 3;
        for (uint32_t x = 0; x < hdr.w; ++x) {
            const uint8_t* px = src + static_cast<size_t>(x) * bpp;
            if (hdr.color_type == 0 || hdr.color_type == 4) {
                dst[x * 3 + 0] = px[0];
                dst[x * 3 + 1] = px[0];
                dst[x * 3 + 2] = px[0];
            } else if (hdr.color_type == 2 || hdr.color_type == 6) {
                dst[x * 3 + 0] = px[0];
                dst[x * 3 + 1] = px[sample_stride];
                dst[x * 3 + 2] = px[2 * sample_stride];
            } else if (hdr.color_type == 3) {
                const size_t pi = static_cast<size_t>(px[0]) * 3;
                if (pi + 2 < hdr.palette.size()) {
                    dst[x * 3 + 0] = hdr.palette[pi + 0];
                    dst[x * 3 + 1] = hdr.palette[pi + 1];
                    dst[x * 3 + 2] = hdr.palette[pi + 2];
                }
            }
        }
    }
    return true;
}

bool decode_png(const uint8_t* data, size_t len, RgbImage& out, std::string* err) {
    static constexpr uint8_t kSig[8] = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};
    if (len < 33 || std::memcmp(data, kSig, 8) != 0) return false;
    PngHeaderAndData hdr;
    std::vector<uint8_t> raw;
    if (!parse_and_inflate_png(data, len, hdr, raw, err)) return false;
    return unfilter_and_convert_png(hdr, raw, out, err);
}
#endif

// ---- Self-contained Baseline DCT JPEG decoder (SOF0, DQT, DHT, DRI, SOS, 4:4:4/4:2:2/4:2:0/Gray) ----
struct JpegHuffTable {
    bool valid = false;
    int min_code[17] = {}, max_code[17] = {}, val_ptr[17] = {};
    std::vector<uint8_t> symbols;
};

struct JpegComp {
    int id = 0, h_samp = 1, v_samp = 1, q_idx = 0, dc_tbl = 0, ac_tbl = 0, dc_pred = 0;
};

struct JpegStreamState {
    int qtable[4][64] = {};
    bool qvalid[4] = {};
    JpegHuffTable dc_huff[4], ac_huff[4];
    int w = 0, h = 0, ncomp = 0, max_h = 1, max_v = 1, restart_interval = 0;
    JpegComp comps[4];
    size_t sos_data_pos = 0;
    bool found_sof = false, found_sos = false;
};

static constexpr int kJpegZigZag[64] = {
     0,  1,  8, 16,  9,  2,  3, 10, 17, 24, 32, 25, 18, 11,  4,  5,
    12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13,  6,  7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63
};

void jpeg_idct_8x8(const int block[64], uint8_t out[64]) {
    static const auto cos_tbl = []() {
        std::array<std::array<float, 8>, 8> t{};
        constexpr float kPi = 3.14159265358979323846f;
        for (int u = 0; u < 8; ++u) {
            const float cu = (u == 0) ? (1.0f / std::sqrt(2.0f)) : 1.0f;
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
            for (int u = 0; u < 8; ++u) s += static_cast<float>(block[y * 8 + u]) * cos_tbl[u][x];
            tmp[y * 8 + x] = s;
        }
    }
    for (int x = 0; x < 8; ++x) {
        for (int y = 0; y < 8; ++y) {
            float s = 0.0f;
            for (int v = 0; v < 8; ++v) s += tmp[v * 8 + x] * cos_tbl[v][y];
            out[y * 8 + x] = clamp_u8(static_cast<int>(std::lround(s + 128.0f)));
        }
    }
}

void parse_jpeg_dqt_dht(uint8_t marker, const uint8_t* seg, size_t slen, JpegStreamState& st) {
    size_t p = 0;
    if (marker == 0xDB) {
        while (p < slen) {
            const uint8_t pq_tq = seg[p++];
            const int pq = (pq_tq >> 4) & 0xF;
            const int tq = pq_tq & 0xF;
            if (tq >= 4) break;
            if (pq == 0 && p + 64 <= slen) {
                for (int i = 0; i < 64; ++i) st.qtable[tq][i] = seg[p++];
                st.qvalid[tq] = true;
            } else if (pq == 1 && p + 128 <= slen) {
                for (int i = 0; i < 64; ++i) { st.qtable[tq][i] = read_be16(seg + p); p += 2; }
                st.qvalid[tq] = true;
            } else {
                break;
            }
        }
    } else {
        while (p + 17 <= slen) {
            const uint8_t tc_th = seg[p++];
            const int tc = (tc_th >> 4) & 0xF;
            const int th = tc_th & 0xF;
            if (th >= 4 || tc > 1) break;
            int counts[17] = {};
            int tot = 0;
            for (int i = 1; i <= 16; ++i) { counts[i] = seg[p++]; tot += counts[i]; }
            if (p + static_cast<size_t>(tot) > slen) break;
            JpegHuffTable& ht = (tc == 0) ? st.dc_huff[th] : st.ac_huff[th];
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
    }
}

bool parse_jpeg_markers(const uint8_t* data, size_t len, JpegStreamState& st, std::string* err) {
    size_t pos = 2;
    while (pos + 2 <= len) {
        if (data[pos] != 0xFF) { ++pos; continue; }
        while (pos < len && data[pos] == 0xFF) ++pos;
        if (pos >= len) break;
        const uint8_t marker = data[pos++];
        if (marker == 0xD9) break;
        if (marker == 0x01 || (marker >= 0xD0 && marker <= 0xD7)) continue;
        if (pos + 2 > len) break;
        const uint16_t seglen = read_be16(data + pos);
        if (seglen < 2 || pos + seglen > len) break;
        const uint8_t* seg = data + pos + 2;
        const size_t slen = seglen - 2;
        pos += seglen;

        if (marker == 0xDB || marker == 0xC4) {
            parse_jpeg_dqt_dht(marker, seg, slen, st);
        } else if (marker == 0xDD && slen >= 2) {
            st.restart_interval = read_be16(seg);
        } else if (marker == 0xC0) {
            if (slen < 6 || seg[0] != 8) {
                if (err) *err = "Only 8-bit baseline JPEG (SOF0) is supported";
                return false;
            }
            st.h = read_be16(seg + 1);
            st.w = read_be16(seg + 3);
            st.ncomp = seg[5];
            if ((st.ncomp != 1 && st.ncomp != 3) || slen < static_cast<size_t>(6 + st.ncomp * 3)) {
                if (err) *err = "Unsupported JPEG component count";
                return false;
            }
            st.max_h = st.max_v = 1;
            for (int c = 0; c < st.ncomp; ++c) {
                st.comps[c].id = seg[6 + c * 3];
                st.comps[c].h_samp = (seg[6 + c * 3 + 1] >> 4) & 0xF;
                st.comps[c].v_samp = seg[6 + c * 3 + 1] & 0xF;
                st.comps[c].q_idx = seg[6 + c * 3 + 2];
                if (st.comps[c].h_samp < 1 || st.comps[c].h_samp > 2 ||
                    st.comps[c].v_samp < 1 || st.comps[c].v_samp > 2 || st.comps[c].q_idx >= 4) {
                    if (err) *err = "Unsupported JPEG subsampling or quantization index";
                    return false;
                }
                st.max_h = std::max(st.max_h, st.comps[c].h_samp);
                st.max_v = std::max(st.max_v, st.comps[c].v_samp);
            }
            st.found_sof = true;
        } else if (marker == 0xC2) {
            if (err) *err = "Progressive JPEG (SOF2) is not supported; re-encode as baseline JPEG or PNG";
            return false;
        } else if (marker == 0xDA) {
            if (!st.found_sof || slen < 1) break;
            const int ns = seg[0];
            if (ns != st.ncomp || slen < static_cast<size_t>(1 + ns * 2)) break;
            for (int i = 0; i < ns; ++i) {
                const int cid = seg[1 + i * 2];
                const uint8_t td_ta = seg[1 + i * 2 + 1];
                for (int c = 0; c < st.ncomp; ++c) {
                    if (st.comps[c].id == cid) {
                        st.comps[c].dc_tbl = (td_ta >> 4) & 0xF;
                        st.comps[c].ac_tbl = td_ta & 0xF;
                    }
                }
            }
            st.sos_data_pos = pos;
            st.found_sos = true;
            break;
        }
    }

    if (!st.found_sof || !st.found_sos || st.w <= 0 || st.h <= 0) {
        if (err) *err = "Incomplete or unsupported JPEG stream";
        return false;
    }
    if (st.w > kMaxDecodedImageDim || st.h > kMaxDecodedImageDim ||
        static_cast<uint64_t>(st.w) * static_cast<uint64_t>(st.h) > kMaxDecodedPixels) {
        if (err) *err = "JPEG dimensions exceed limit";
        return false;
    }
    for (int c = 0; c < st.ncomp; ++c) {
        if (!st.qvalid[st.comps[c].q_idx] || st.comps[c].dc_tbl >= 4 || st.comps[c].ac_tbl >= 4 ||
            !st.dc_huff[st.comps[c].dc_tbl].valid || !st.ac_huff[st.comps[c].ac_tbl].valid) {
            if (err) *err = "Missing JPEG Huffman or quantization table";
            return false;
        }
    }
    return true;
}

struct JpegBitReader {
    const uint8_t* data = nullptr;
    size_t len = 0;
    size_t bpos = 0;
    uint32_t bitbuf = 0;
    int bitcnt = 0;
    bool eof_err = false;

    int next_bit() {
        if (eof_err) return -1;
        if (bitcnt == 0) {
            if (bpos >= len) { eof_err = true; return -1; }
            uint8_t byte = data[bpos++];
            if (byte == 0xFF) {
                while (bpos < len && data[bpos] == 0xFF) ++bpos;
                if (bpos >= len) { eof_err = true; return -1; }
                if (data[bpos] == 0x00) {
                    ++bpos;
                } else if (data[bpos] >= 0xD0 && data[bpos] <= 0xD7) {
                    ++bpos;
                    if (bpos >= len) { eof_err = true; return -1; }
                    byte = data[bpos++];
                } else {
                    eof_err = true;
                    return -1;
                }
            }
            bitbuf = byte;
            bitcnt = 8;
        }
        --bitcnt;
        return static_cast<int>((bitbuf >> bitcnt) & 1u);
    }

    int read_bits(int n) {
        int v = 0;
        for (int i = 0; i < n; ++i) {
            const int b = next_bit();
            if (b < 0) return 0;
            v = (v << 1) | b;
        }
        return v;
    }

    int decode_huff(const JpegHuffTable& ht) {
        int code = 0;
        for (int l = 1; l <= 16; ++l) {
            const int b = next_bit();
            if (b < 0) return -1;
            code = (code << 1) | b;
            if (ht.max_code[l] >= 0 && code <= ht.max_code[l]) {
                const int idx = ht.val_ptr[l] + (code - ht.min_code[l]);
                return (idx >= 0 && static_cast<size_t>(idx) < ht.symbols.size()) ? ht.symbols[idx] : -1;
            }
        }
        return -1;
    }
};

inline int jpeg_extend_sign(int v, int n) {
    if (n == 0) return 0;
    const int vt = 1 << (n - 1);
    return (v < vt) ? (v + ((-1) << n) + 1) : v;
}

bool decode_jpeg_block(JpegBitReader& br,
                       JpegComp& comp,
                       const JpegHuffTable& dc_t,
                       const JpegHuffTable& ac_t,
                       const int* qt,
                       uint8_t blk_out[64],
                       std::string* err) {
    int coeff[64] = {};
    const int s = br.decode_huff(dc_t);
    if (br.eof_err || s < 0 || s > 15) {
        if (err) *err = br.eof_err ? "Truncated JPEG entropy stream" : "Corrupt JPEG DC Huffman symbol";
        return false;
    }
    const int diff = jpeg_extend_sign(br.read_bits(s), s);
    if (br.eof_err) {
        if (err) *err = "Truncated JPEG DC bits";
        return false;
    }
    const int64_t next_dc = std::clamp<int64_t>(static_cast<int64_t>(comp.dc_pred) + diff, -32768, 32767);
    comp.dc_pred = static_cast<int>(next_dc);
    const int64_t dc_prod = static_cast<int64_t>(comp.dc_pred) * static_cast<int64_t>(qt[0]);
    coeff[0] = static_cast<int>(std::clamp<int64_t>(dc_prod, -1000000, 1000000));

    for (int k = 1; k < 64;) {
        const int rs = br.decode_huff(ac_t);
        if (br.eof_err || rs < 0) {
            if (err) *err = br.eof_err ? "Truncated JPEG AC stream" : "Corrupt JPEG AC Huffman symbol";
            return false;
        }
        const int r = (rs >> 4) & 0xF;
        const int sz = rs & 0xF;
        if (sz == 0) {
            if (r == 15) { k += 16; continue; }
            break;
        }
        k += r;
        if (k >= 64) break;
        const int val = jpeg_extend_sign(br.read_bits(sz), sz);
        if (br.eof_err) {
            if (err) *err = "Truncated JPEG AC bits";
            return false;
        }
        const int64_t ac_prod = static_cast<int64_t>(val) * static_cast<int64_t>(qt[k]);
        coeff[kJpegZigZag[k]] = static_cast<int>(std::clamp<int64_t>(ac_prod, -1000000, 1000000));
        ++k;
    }
    jpeg_idct_8x8(coeff, blk_out);
    return true;
}

void write_jpeg_mcu_rgb(const JpegStreamState& st,
                        const uint8_t comp_buf[3][16][16],
                        int mx,
                        int my,
                        RgbImage& out) {
    const int mcu_w = st.max_h * 8;
    const int mcu_h = st.max_v * 8;
    for (int y = 0; y < mcu_h; ++y) {
        const int py = my * mcu_h + y;
        if (py >= st.h) break;
        uint8_t* dst = out.rgb.data() + static_cast<size_t>(py) * static_cast<size_t>(st.w) * 3;
        for (int x = 0; x < mcu_w; ++x) {
            const int px = mx * mcu_w + x;
            if (px >= st.w) break;
            if (st.ncomp == 1) {
                const uint8_t g = comp_buf[0][y][x];
                dst[px * 3 + 0] = g;
                dst[px * 3 + 1] = g;
                dst[px * 3 + 2] = g;
            } else {
                const int y_v = comp_buf[0][(y * st.comps[0].v_samp) / st.max_v][(x * st.comps[0].h_samp) / st.max_h];
                const int cb = comp_buf[1][(y * st.comps[1].v_samp) / st.max_v][(x * st.comps[1].h_samp) / st.max_h] - 128;
                const int cr = comp_buf[2][(y * st.comps[2].v_samp) / st.max_v][(x * st.comps[2].h_samp) / st.max_h] - 128;
                dst[px * 3 + 0] = clamp_u8(y_v + static_cast<int>(1.402f * cr));
                dst[px * 3 + 1] = clamp_u8(y_v - static_cast<int>(0.344136f * cb + 0.714136f * cr));
                dst[px * 3 + 2] = clamp_u8(y_v + static_cast<int>(1.772f * cb));
            }
        }
    }
}

bool decode_jpeg(const uint8_t* data, size_t len, RgbImage& out, std::string* err) {
    if (len < 4 || data[0] != 0xFF || data[1] != 0xD8) return false;
    JpegStreamState st;
    if (!parse_jpeg_markers(data, len, st, err)) return false;

    JpegBitReader br{data, len, st.sos_data_pos};
    const int mcu_w = st.max_h * 8;
    const int mcu_h = st.max_v * 8;
    const int n_mcu_x = (st.w + mcu_w - 1) / mcu_w;
    const int n_mcu_y = (st.h + mcu_h - 1) / mcu_h;

    out.width = st.w;
    out.height = st.h;
    out.rgb.assign(static_cast<size_t>(st.w) * static_cast<size_t>(st.h) * 3, 0);

    int mcu_count = 0;
    uint8_t comp_buf[3][16][16] = {};
    for (int my = 0; my < n_mcu_y; ++my) {
        for (int mx = 0; mx < n_mcu_x; ++mx) {
            if (st.restart_interval > 0 && mcu_count > 0 && (mcu_count % st.restart_interval) == 0) {
                br.bitcnt = 0;
                for (int c = 0; c < st.ncomp; ++c) st.comps[c].dc_pred = 0;
                if (br.bpos + 1 < len && data[br.bpos] == 0xFF &&
                    data[br.bpos + 1] >= 0xD0 && data[br.bpos + 1] <= 0xD7) {
                    br.bpos += 2;
                }
            }
            for (int c = 0; c < st.ncomp; ++c) {
                const auto& dc_t = st.dc_huff[st.comps[c].dc_tbl];
                const auto& ac_t = st.ac_huff[st.comps[c].ac_tbl];
                const int* qt = st.qtable[st.comps[c].q_idx];
                for (int bv = 0; bv < st.comps[c].v_samp; ++bv) {
                    for (int bh = 0; bh < st.comps[c].h_samp; ++bh) {
                        uint8_t blk[64];
                        if (!decode_jpeg_block(br, st.comps[c], dc_t, ac_t, qt, blk, err)) return false;
                        for (int y = 0; y < 8; ++y) {
                            for (int x = 0; x < 8; ++x) comp_buf[c][bv * 8 + y][bh * 8 + x] = blk[y * 8 + x];
                        }
                    }
                }
            }
            write_jpeg_mcu_rgb(st, comp_buf, mx, my, out);
            ++mcu_count;
        }
    }
    return true;
}

}  // namespace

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
    if (data[0] == 0xFF && data[1] == 0xD8) return decode_jpeg(data, len, out, err);
    if (data[0] == 'B' && data[1] == 'M') return decode_bmp(data, len, out, err);
    if (data[0] == 'P' && (data[1] == '6' || data[1] == '3')) return decode_ppm(data, len, out, err);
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
        const size_t comma = url.find(',');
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

}  // namespace spark
