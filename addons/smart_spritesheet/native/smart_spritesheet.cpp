// MIT License — chaiNNer-C-Addons Smart Spritesheet (pure C++20, zero external deps)
#define SS_BUILD_DLL
#include "smart_spritesheet.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <new>
#include <thread>
#include <vector>

namespace {

constexpr double kPi = 3.14159265358979323846;

inline int32_t clamp_i32(int32_t v, int32_t lo, int32_t hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

inline int32_t round_up_multiple(int32_t v, int32_t m) {
    return ((v + m - 1) / m) * m;
}

inline int32_t round_down_multiple(int32_t v, int32_t m) {
    int32_t d = (v / m) * m;
    return d < m ? m : d;
}

template <typename Fn>
void parallel_rows(int32_t height, Fn&& fn) {
    if (height <= 0) return;
    const unsigned hw = std::thread::hardware_concurrency();
    const int32_t max_threads = hw > 0 ? static_cast<int32_t>(hw) : 1;
    const int32_t n_threads = (height >= 128 && max_threads > 1)
        ? std::min(max_threads, std::max<int32_t>(1, height / 64))
        : 1;
    if (n_threads <= 1) {
        fn(0, height);
        return;
    }
    std::vector<std::thread> pool;
    pool.reserve(static_cast<size_t>(n_threads - 1));
    const int32_t chunk = (height + n_threads - 1) / n_threads;
    for (int32_t t = 0; t < n_threads - 1; ++t) {
        const int32_t y0 = t * chunk;
        const int32_t y1 = std::min(height, y0 + chunk);
        if (y0 >= y1) break;
        pool.emplace_back([&, y0, y1]() { fn(y0, y1); });
    }
    const int32_t last_y0 = (n_threads - 1) * chunk;
    if (last_y0 < height) {
        fn(last_y0, height);
    }
    for (auto& th : pool) th.join();
}

void resize_bilinear_f32(
    const float* src, int32_t sw, int32_t sh,
    float* dst, int32_t dw, int32_t dh,
    int32_t ch
) {
    if (sw == dw && sh == dh) {
        const size_t bytes = static_cast<size_t>(sw) * sh * ch * sizeof(float);
        std::memcpy(dst, src, bytes);
        return;
    }
    const float sx = static_cast<float>(sw) / static_cast<float>(dw);
    const float sy = static_cast<float>(sh) / static_cast<float>(dh);

    std::vector<int32_t> ix0(static_cast<size_t>(dw));
    std::vector<int32_t> ix1(static_cast<size_t>(dw));
    std::vector<float> fx(static_cast<size_t>(dw));
    for (int32_t x = 0; x < dw; ++x) {
        float src_x = (static_cast<float>(x) + 0.5f) * sx - 0.5f;
        src_x = std::clamp(src_x, 0.0f, static_cast<float>(sw - 1));
        int32_t x0 = static_cast<int32_t>(std::floor(src_x));
        int32_t x1 = std::min(sw - 1, x0 + 1);
        ix0[x] = x0;
        ix1[x] = x1;
        fx[x] = src_x - static_cast<float>(x0);
    }

    parallel_rows(dh, [&](int32_t y0_row, int32_t y1_row) {
        for (int32_t y = y0_row; y < y1_row; ++y) {
            float src_y = (static_cast<float>(y) + 0.5f) * sy - 0.5f;
            src_y = std::clamp(src_y, 0.0f, static_cast<float>(sh - 1));
            const int32_t y0 = static_cast<int32_t>(std::floor(src_y));
            const int32_t y1 = std::min(sh - 1, y0 + 1);
            const float wy = src_y - static_cast<float>(y0);
            const float wy0 = 1.0f - wy;

            const float* row0 = src + static_cast<size_t>(y0) * sw * ch;
            const float* row1 = src + static_cast<size_t>(y1) * sw * ch;
            float* out = dst + static_cast<size_t>(y) * dw * ch;

            for (int32_t x = 0; x < dw; ++x) {
                const float wx = fx[x];
                const float wx0 = 1.0f - wx;
                const float w00 = wy0 * wx0;
                const float w01 = wy0 * wx;
                const float w10 = wy * wx0;
                const float w11 = wy * wx;
                const float* p00 = row0 + static_cast<size_t>(ix0[x]) * ch;
                const float* p01 = row0 + static_cast<size_t>(ix1[x]) * ch;
                const float* p10 = row1 + static_cast<size_t>(ix0[x]) * ch;
                const float* p11 = row1 + static_cast<size_t>(ix1[x]) * ch;
                float* o = out + static_cast<size_t>(x) * ch;
                for (int32_t c = 0; c < ch; ++c) {
                    o[c] = w00 * p00[c] + w01 * p01[c] + w10 * p10[c] + w11 * p11[c];
                }
            }
        }
    });
}

inline int32_t resolve_order_rc(int32_t index, int32_t rows, int32_t cols, int32_t order, int32_t& out_r, int32_t& out_c) {
    if (order == SS_ORDER_ROW_MAJOR) {
        out_r = index / cols;
        out_c = index % cols;
        return SS_OK;
    }
    if (order == SS_ORDER_COL_MAJOR) {
        out_c = index / rows;
        out_r = index % rows;
        return SS_OK;
    }
    return SS_ERR_INVALID_ARG;
}

}  // namespace

extern "C" {

SS_API int32_t ss_abi_version(void) {
    return 1;
}

SS_API int32_t ss_compute_plan(
    int32_t orig_w,
    int32_t orig_h,
    int32_t rows,
    int32_t cols,
    int32_t fit_mode,
    int32_t overlap,
    SsPlan* out_plan
) {
    if (!out_plan || orig_w <= 0 || orig_h <= 0 || rows <= 0 || cols <= 0 || overlap < 0) {
        return SS_ERR_INVALID_ARG;
    }
    if (fit_mode < SS_FIT_PAD || fit_mode > SS_FIT_CROP) {
        return SS_ERR_INVALID_ARG;
    }

    int32_t fit_w = orig_w;
    int32_t fit_h = orig_h;
    if (fit_mode == SS_FIT_PAD || fit_mode == SS_FIT_RESIZE_UP) {
        fit_w = round_up_multiple(orig_w, cols);
        fit_h = round_up_multiple(orig_h, rows);
    } else {
        fit_w = round_down_multiple(orig_w, cols);
        fit_h = round_down_multiple(orig_h, rows);
    }

    const int32_t core_w = fit_w / cols;
    const int32_t core_h = fit_h / rows;
    if (core_w <= 0 || core_h <= 0) {
        return SS_ERR_INVALID_ARG;
    }

    out_plan->orig_w = orig_w;
    out_plan->orig_h = orig_h;
    out_plan->fit_w = fit_w;
    out_plan->fit_h = fit_h;
    out_plan->core_w = core_w;
    out_plan->core_h = core_h;
    out_plan->overlap = overlap;
    out_plan->tile_w = core_w + 2 * overlap;
    out_plan->tile_h = core_h + 2 * overlap;
    out_plan->rows = rows;
    out_plan->cols = cols;
    out_plan->tile_count = rows * cols;
    out_plan->fit_mode = fit_mode;
    return SS_OK;
}

SS_API int32_t ss_prepare_canvas_f32(
    const float* src,
    int32_t src_w,
    int32_t src_h,
    int32_t channels,
    const SsPlan* plan,
    float* dst_canvas
) {
    if (!src || !plan || !dst_canvas || src_w <= 0 || src_h <= 0 || channels <= 0) {
        return SS_ERR_INVALID_ARG;
    }
    const int32_t fw = plan->fit_w;
    const int32_t fh = plan->fit_h;

    if (plan->fit_mode == SS_FIT_RESIZE_UP || plan->fit_mode == SS_FIT_RESIZE_DOWN) {
        resize_bilinear_f32(src, src_w, src_h, dst_canvas, fw, fh, channels);
        return SS_OK;
    }

    // SS_FIT_PAD (edge replicate) or SS_FIT_CROP (top-left trim).
    const size_t copy_w = static_cast<size_t>(std::min(src_w, fw));
    const size_t copy_bytes = copy_w * channels * sizeof(float);
    parallel_rows(fh, [&](int32_t y0, int32_t y1) {
        for (int32_t y = y0; y < y1; ++y) {
            const int32_t sy = std::min(y, src_h - 1);
            const float* srow = src + static_cast<size_t>(sy) * src_w * channels;
            float* drow = dst_canvas + static_cast<size_t>(y) * fw * channels;
            std::memcpy(drow, srow, copy_bytes);
            if (fw > src_w) {
                const float* edge = srow + static_cast<size_t>(src_w - 1) * channels;
                for (int32_t x = src_w; x < fw; ++x) {
                    std::memcpy(drow + static_cast<size_t>(x) * channels, edge, static_cast<size_t>(channels) * sizeof(float));
                }
            }
        }
    });
    return SS_OK;
}

SS_API int32_t ss_extract_tile_f32(
    const float* canvas,
    int32_t channels,
    const SsPlan* plan,
    int32_t index,
    int32_t order,
    float* dst_tile
) {
    if (!canvas || !plan || !dst_tile || channels <= 0) {
        return SS_ERR_INVALID_ARG;
    }
    if (index < 0 || index >= plan->tile_count) {
        return SS_ERR_INVALID_ARG;
    }
    int32_t r = 0, c = 0;
    if (resolve_order_rc(index, plan->rows, plan->cols, order, r, c) != SS_OK) {
        return SS_ERR_INVALID_ARG;
    }

    const int32_t fw = plan->fit_w;
    const int32_t fh = plan->fit_h;
    const int32_t tw = plan->tile_w;
    const int32_t th = plan->tile_h;
    const int32_t ov = plan->overlap;
    const int32_t base_x = c * plan->core_w - ov;
    const int32_t base_y = r * plan->core_h - ov;

    const int32_t x_in_start = std::max(0, -base_x);
    const int32_t x_in_end = std::min(tw, fw - base_x);
    const size_t inner_bytes = (x_in_end > x_in_start)
        ? static_cast<size_t>(x_in_end - x_in_start) * channels * sizeof(float)
        : 0;

    parallel_rows(th, [&](int32_t ty0, int32_t ty1) {
        for (int32_t ty = ty0; ty < ty1; ++ty) {
            const int32_t sy = clamp_i32(base_y + ty, 0, fh - 1);
            const float* srow = canvas + static_cast<size_t>(sy) * fw * channels;
            float* drow = dst_tile + static_cast<size_t>(ty) * tw * channels;
            if (inner_bytes > 0) {
                std::memcpy(
                    drow + static_cast<size_t>(x_in_start) * channels,
                    srow + static_cast<size_t>(base_x + x_in_start) * channels,
                    inner_bytes
                );
            }
            // Left replicate border
            const float* left_px = srow;
            for (int32_t tx = 0; tx < x_in_start; ++tx) {
                std::memcpy(drow + static_cast<size_t>(tx) * channels, left_px, static_cast<size_t>(channels) * sizeof(float));
            }
            // Right replicate border
            const float* right_px = srow + static_cast<size_t>(fw - 1) * channels;
            for (int32_t tx = x_in_end; tx < tw; ++tx) {
                std::memcpy(drow + static_cast<size_t>(tx) * channels, right_px, static_cast<size_t>(channels) * sizeof(float));
            }
        }
    });
    return SS_OK;
}

SS_API int32_t ss_compute_merge_size(
    const SsPlan* plan,
    int32_t out_tile_w,
    int32_t out_tile_h,
    int32_t restore_original,
    int32_t* out_w,
    int32_t* out_h,
    int32_t* out_fit_w,
    int32_t* out_fit_h,
    int32_t* out_overlap_x,
    int32_t* out_overlap_y
) {
    if (!plan || out_tile_w <= 0 || out_tile_h <= 0 || !out_w || !out_h) {
        return SS_ERR_INVALID_ARG;
    }
    const double sx = static_cast<double>(out_tile_w) / static_cast<double>(plan->tile_w);
    const double sy = static_cast<double>(out_tile_h) / static_cast<double>(plan->tile_h);
    const int32_t ov_x = static_cast<int32_t>(std::llround(static_cast<double>(plan->overlap) * sx));
    const int32_t ov_y = static_cast<int32_t>(std::llround(static_cast<double>(plan->overlap) * sy));
    const int32_t core_out_w = out_tile_w - 2 * ov_x;
    const int32_t core_out_h = out_tile_h - 2 * ov_y;
    if (core_out_w <= 0 || core_out_h <= 0) {
        return SS_ERR_INVALID_ARG;
    }
    const int32_t merged_w = core_out_w * plan->cols;
    const int32_t merged_h = core_out_h * plan->rows;

    int32_t fin_w = merged_w;
    int32_t fin_h = merged_h;
    if (restore_original && plan->fit_mode != SS_FIT_CROP) {
        const double real_sx = static_cast<double>(merged_w) / static_cast<double>(plan->fit_w);
        const double real_sy = static_cast<double>(merged_h) / static_cast<double>(plan->fit_h);
        fin_w = std::max<int32_t>(1, static_cast<int32_t>(std::llround(static_cast<double>(plan->orig_w) * real_sx)));
        fin_h = std::max<int32_t>(1, static_cast<int32_t>(std::llround(static_cast<double>(plan->orig_h) * real_sy)));
    }

    *out_w = fin_w;
    *out_h = fin_h;
    if (out_fit_w) *out_fit_w = merged_w;
    if (out_fit_h) *out_fit_h = merged_h;
    if (out_overlap_x) *out_overlap_x = ov_x;
    if (out_overlap_y) *out_overlap_y = ov_y;
    return SS_OK;
}

SS_API int32_t ss_accumulate_tile_f32(
    const float* tile,
    int32_t out_tile_w,
    int32_t out_tile_h,
    int32_t channels,
    const SsPlan* plan,
    int32_t index,
    int32_t order,
    int32_t feather_blend,
    float* dst_buf,
    int32_t buf_w,
    int32_t buf_h
) {
    if (!tile || !plan || !dst_buf || channels <= 0 || out_tile_w <= 0 || out_tile_h <= 0 || buf_w <= 0 || buf_h <= 0) {
        return SS_ERR_INVALID_ARG;
    }
    if (index < 0 || index >= plan->tile_count) {
        return SS_ERR_INVALID_ARG;
    }
    int32_t exp_w = 0, exp_h = 0, merged_w = 0, merged_h = 0, ov_x = 0, ov_y = 0;
    if (ss_compute_merge_size(plan, out_tile_w, out_tile_h, 0, &exp_w, &exp_h, &merged_w, &merged_h, &ov_x, &ov_y) != SS_OK) {
        return SS_ERR_INVALID_ARG;
    }
    int32_t r = 0, c = 0;
    if (resolve_order_rc(index, plan->rows, plan->cols, order, r, c) != SS_OK) {
        return SS_ERR_INVALID_ARG;
    }

    const int32_t core_out_w = out_tile_w - 2 * ov_x;
    const int32_t core_out_h = out_tile_h - 2 * ov_y;
    const bool do_blend = (feather_blend != 0) && (ov_x > 0 || ov_y > 0) &&
                          (2 * ov_x <= core_out_w) && (2 * ov_y <= core_out_h);

    if (!do_blend) {
        // Fast non-overlapping core copy, clipped directly to (buf_w, buf_h).
        const int32_t dst_x = c * core_out_w;
        const int32_t dst_y = r * core_out_h;
        if (dst_x >= buf_w || dst_y >= buf_h) return SS_OK;
        const int32_t copy_w = std::min(core_out_w, buf_w - dst_x);
        const int32_t copy_h = std::min(core_out_h, buf_h - dst_y);
        const size_t row_bytes = static_cast<size_t>(copy_w) * channels * sizeof(float);
        parallel_rows(copy_h, [&](int32_t y0, int32_t y1) {
            for (int32_t y = y0; y < y1; ++y) {
                const float* srow = tile + (static_cast<size_t>(ov_y + y) * out_tile_w + ov_x) * channels;
                float* drow = dst_buf + (static_cast<size_t>(dst_y + y) * buf_w + dst_x) * channels;
                std::memcpy(drow, srow, row_bytes);
            }
        });
        return SS_OK;
    }

    // Smooth raised-cosine partition-of-unity blend directly into dst_buf.
    // Because wx_r(c) + wx_l(c+1) == 1 and wy_b(r) + wy_t(r+1) == 1 everywhere
    // (when 2*ov <= core), NO full-frame weight accumulator buffer is needed.
    const int32_t wx_span = 2 * ov_x;
    const int32_t wy_span = 2 * ov_y;
    std::vector<float> wx_l(static_cast<size_t>(out_tile_w), 1.0f);
    std::vector<float> wx_r(static_cast<size_t>(out_tile_w), 1.0f);
    std::vector<float> wy_t(static_cast<size_t>(out_tile_h), 1.0f);
    std::vector<float> wy_b(static_cast<size_t>(out_tile_h), 1.0f);
    for (int32_t x = 0; x < wx_span && x < out_tile_w; ++x) {
        const float t = (static_cast<float>(x) + 0.5f) / static_cast<float>(wx_span);
        wx_l[x] = 0.5f * (1.0f - static_cast<float>(std::cos(kPi * t)));
        wx_r[out_tile_w - 1 - x] = wx_l[x];
    }
    for (int32_t y = 0; y < wy_span && y < out_tile_h; ++y) {
        const float t = (static_cast<float>(y) + 0.5f) / static_cast<float>(wy_span);
        wy_t[y] = 0.5f * (1.0f - static_cast<float>(std::cos(kPi * t)));
        wy_b[out_tile_h - 1 - y] = wy_t[y];
    }

    const int32_t ox0 = c * core_out_w - ov_x;
    const int32_t oy0 = r * core_out_h - ov_y;
    const int32_t ty_start = std::max(0, -oy0);
    const int32_t ty_end = std::min(out_tile_h, buf_h - oy0);
    const int32_t tx_start = std::max(0, -ox0);
    const int32_t tx_end = std::min(out_tile_w, buf_w - ox0);
    if (ty_end <= ty_start || tx_end <= tx_start) return SS_OK;

    const bool left_edge = (c == 0);
    const bool right_edge = (c == plan->cols - 1);
    const bool top_edge = (r == 0);
    const bool bot_edge = (r == plan->rows - 1);

    std::vector<float> wx_row(static_cast<size_t>(tx_end - tx_start), 1.0f);
    for (int32_t tx = tx_start; tx < tx_end; ++tx) {
        float wx = 1.0f;
        if (!left_edge) wx *= wx_l[tx];
        if (!right_edge) wx *= wx_r[tx];
        wx_row[tx - tx_start] = wx;
    }

    const int32_t n_rows = ty_end - ty_start;
    parallel_rows(n_rows, [&](int32_t i0, int32_t i1) {
        for (int32_t i = i0; i < i1; ++i) {
            const int32_t ty = ty_start + i;
            float wy = 1.0f;
            if (!top_edge) wy *= wy_t[ty];
            if (!bot_edge) wy *= wy_b[ty];
            const int32_t dy = oy0 + ty;
            const float* srow = tile + static_cast<size_t>(ty) * out_tile_w * channels;
            float* drow = dst_buf + static_cast<size_t>(dy) * buf_w * channels;
            for (int32_t tx = tx_start; tx < tx_end; ++tx) {
                const float w = wy * wx_row[tx - tx_start];
                const int32_t dx = ox0 + tx;
                const float* sp = srow + static_cast<size_t>(tx) * channels;
                float* dp = drow + static_cast<size_t>(dx) * channels;
                for (int32_t ch = 0; ch < channels; ++ch) {
                    dp[ch] += sp[ch] * w;
                }
            }
        }
    });
    return SS_OK;
}

SS_API int32_t ss_resize_f32(
    const float* src,
    int32_t src_w,
    int32_t src_h,
    int32_t channels,
    float* dst,
    int32_t dst_w,
    int32_t dst_h
) {
    if (!src || !dst || src_w <= 0 || src_h <= 0 || dst_w <= 0 || dst_h <= 0 || channels <= 0) {
        return SS_ERR_INVALID_ARG;
    }
    try {
        resize_bilinear_f32(src, src_w, src_h, dst, dst_w, dst_h, channels);
    } catch (const std::bad_alloc&) {
        return SS_ERR_MEMORY;
    }
    return SS_OK;
}

SS_API int32_t ss_merge_tiles_f32(
    const float* const* tiles,
    int32_t out_tile_w,
    int32_t out_tile_h,
    int32_t channels,
    const SsPlan* plan,
    int32_t order,
    int32_t feather_blend,
    int32_t restore_original,
    float* dst_out,
    int32_t final_w,
    int32_t final_h
) {
    if (!tiles || !plan || !dst_out || channels <= 0 || out_tile_w <= 0 || out_tile_h <= 0) {
        return SS_ERR_INVALID_ARG;
    }

    int32_t exp_w = 0, exp_h = 0, merged_w = 0, merged_h = 0, ov_x = 0, ov_y = 0;
    if (ss_compute_merge_size(plan, out_tile_w, out_tile_h, restore_original, &exp_w, &exp_h, &merged_w, &merged_h, &ov_x, &ov_y) != SS_OK) {
        return SS_ERR_INVALID_ARG;
    }
    if (final_w != exp_w || final_h != exp_h) {
        return SS_ERR_INVALID_ARG;
    }

    const bool need_resize = restore_original &&
        (plan->fit_mode == SS_FIT_RESIZE_UP || plan->fit_mode == SS_FIT_RESIZE_DOWN) &&
        (merged_w != final_w || merged_h != final_h);
    const int32_t core_out_w = out_tile_w - 2 * ov_x;
    const int32_t core_out_h = out_tile_h - 2 * ov_y;
    const bool do_blend = (feather_blend != 0) && (ov_x > 0 || ov_y > 0) &&
                          (2 * ov_x <= core_out_w) && (2 * ov_y <= core_out_h);

    try {
        std::vector<float> stitched;
        float* target = dst_out;
        int32_t buf_w = final_w;
        int32_t buf_h = final_h;

        if (need_resize) {
            stitched.assign(static_cast<size_t>(merged_w) * merged_h * channels, 0.0f);
            target = stitched.data();
            buf_w = merged_w;
            buf_h = merged_h;
        } else if (do_blend) {
            std::memset(target, 0, static_cast<size_t>(buf_w) * buf_h * channels * sizeof(float));
        }

        for (int32_t idx = 0; idx < plan->tile_count; ++idx) {
            const int32_t st = ss_accumulate_tile_f32(
                tiles[idx], out_tile_w, out_tile_h, channels,
                plan, idx, order, feather_blend, target, buf_w, buf_h
            );
            if (st != SS_OK) return st;
        }

        if (need_resize) {
            resize_bilinear_f32(target, merged_w, merged_h, dst_out, final_w, final_h, channels);
        }
    } catch (const std::bad_alloc&) {
        return SS_ERR_MEMORY;
    }
    return SS_OK;
}

}  // extern "C"
