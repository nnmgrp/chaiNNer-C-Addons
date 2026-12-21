// MIT License — chaiNNer-C-Addons Smart Spritesheet (pure C++20, zero external deps)
#pragma once

#include <stdint.h>

#if defined(_WIN32)
#  if defined(SS_BUILD_DLL)
#    define SS_API __declspec(dllexport)
#  else
#    define SS_API __declspec(dllimport)
#  endif
#else
#  define SS_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

// Fit modes for rounding (orig_w, orig_h) to exact multiples of (cols, rows).
enum SsFitMode {
    SS_FIT_PAD = 0,          // Replicate-pad to ceil(dim / n) * n (no distortion)
    SS_FIT_RESIZE_UP = 1,    // Bilinear resize up to ceil(dim / n) * n
    SS_FIT_RESIZE_DOWN = 2,  // Bilinear resize down to max(1, floor(dim / n)) * n
    SS_FIT_CROP = 3,         // Trim remainder pixels to max(1, floor(dim / n)) * n
};

// Tile iteration orders.
enum SsOrder {
    SS_ORDER_ROW_MAJOR = 0,
    SS_ORDER_COL_MAJOR = 1,
};

// Status codes returned by all functions.
enum SsStatus {
    SS_OK = 0,
    SS_ERR_INVALID_ARG = 1,
    SS_ERR_MEMORY = 2,
};

// Computed tile plan for an image of size (orig_w, orig_h).
typedef struct SsPlan {
    int32_t orig_w;
    int32_t orig_h;
    int32_t fit_w;       // Canvas width divisible by cols
    int32_t fit_h;       // Canvas height divisible by rows
    int32_t core_w;      // Non-overlapping tile width (fit_w / cols)
    int32_t core_h;      // Non-overlapping tile height (fit_h / rows)
    int32_t overlap;     // Border overlap added on each side of each core tile
    int32_t tile_w;      // Output tile width (core_w + 2 * overlap)
    int32_t tile_h;      // Output tile height (core_h + 2 * overlap)
    int32_t rows;
    int32_t cols;
    int32_t tile_count;  // rows * cols
    int32_t fit_mode;
} SsPlan;

SS_API int32_t ss_abi_version(void);

SS_API int32_t ss_compute_plan(
    int32_t orig_w,
    int32_t orig_h,
    int32_t rows,
    int32_t cols,
    int32_t fit_mode,
    int32_t overlap,
    SsPlan* out_plan
);

// Build the (fit_h, fit_w, channels) float32 canvas from contiguous HWC src.
SS_API int32_t ss_prepare_canvas_f32(
    const float* src,
    int32_t src_w,
    int32_t src_h,
    int32_t channels,
    const SsPlan* plan,
    float* dst_canvas
);

// Extract tile `index` (0..tile_count-1) with edge-replicate border overlap
// into contiguous (tile_h, tile_w, channels) float32 buffer.
SS_API int32_t ss_extract_tile_f32(
    const float* canvas,
    int32_t channels,
    const SsPlan* plan,
    int32_t index,
    int32_t order,
    float* dst_tile
);

// Compute the exact merged output size (before optional restore to original aspect).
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
);

// Streaming single-tile blend: accumulates tile `index` (0..tile_count-1)
// directly into a zero-initialized (buf_h, buf_w, channels) float32 buffer.
// Uses exact raised-cosine partition-of-unity weights (zero extra weight buffer).
// For SS_FIT_PAD / SS_FIT_CROP, pass (buf_w=final_w, buf_h=final_h) to clip
// directly into the final output buffer with zero intermediate allocation.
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
);

// Resize a contiguous (src_h, src_w, channels) float32 image to (dst_h, dst_w, channels).
SS_API int32_t ss_resize_f32(
    const float* src,
    int32_t src_w,
    int32_t src_h,
    int32_t channels,
    float* dst,
    int32_t dst_w,
    int32_t dst_h
);

// Stitch `tile_count` contiguous (out_tile_h, out_tile_w, channels) float32 tiles
// into contiguous (final_h, final_w, channels) float32 image with optional
// smooth cosine feather blending in overlap regions and optional restore to
// original (orig_w * scale_x, orig_h * scale_y) dimensions.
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
);

#ifdef __cplusplus
}
#endif
