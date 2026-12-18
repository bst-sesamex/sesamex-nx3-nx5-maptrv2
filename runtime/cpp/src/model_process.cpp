/*******************************************************************************
 * Copyright (c) 2026, Black Sesame Technologies Inc.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/
#include "model_process.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

#include <opencv2/imgproc.hpp>

#include "bsnn_model_load.h"

namespace model {

bool preprocess(const cv::Mat& bgr, const bsnn_tensor_attr& attr,
                std::vector<uint8_t>& buf, std::string& error) {
    if (bgr.empty() || bgr.type() != CV_8UC3) {
        error = "expected a non-empty 8-bit 3-channel image";
        return false;
    }
    const bool valid_dt = (attr.dtype == BSNN_TENSOR_UINT8 ||
                           attr.dtype == BSNN_TENSOR_INT8 ||
                           attr.dtype == BSNN_TENSOR_INT16);
    if (!valid_dt || attr.dims_size < 3) {
        error = "preprocess only handles 3-channel UINT8/INT8/INT16 WHD or DWH inputs";
        return false;
    }

    // Detect tensor layout: WHD (dims = [W, H, 3]) vs DWH (dims = [3, W, H], pitches[0] >= 3)
    const bool is_whd = (attr.dims[2] == 3);
    const bool is_dwh = (!is_whd && attr.dims[0] == 3);
    if (!is_whd && !is_dwh) {
        error = "preprocess expects 3-channel WHD (dims[2]==3) or DWH (dims[0]==3) input";
        return false;
    }

    const int w = static_cast<int>(is_whd ? attr.dims[0] : attr.dims[1]);
    const int h = static_cast<int>(is_whd ? attr.dims[1] : attr.dims[2]);
    const size_t pitch0 = std::max<size_t>(attr.pitches[0], is_whd ? static_cast<size_t>(w) : 3);
    const size_t elem_sz = (attr.dtype == BSNN_TENSOR_INT16) ? 2 : 1;
    const size_t req_bytes = is_whd
        ? (3 * static_cast<size_t>(h) * pitch0 * elem_sz)
        : (static_cast<size_t>(h) * static_cast<size_t>(w) * pitch0 * elem_sz);
    buf.assign(std::max<size_t>(attr.size, req_bytes), 0);

    cv::Mat resized;
    cv::resize(bgr, resized, cv::Size(w, h), 0.0, 0.0, cv::INTER_LINEAR);

    if (attr.dtype == BSNN_TENSOR_UINT8) {
        if (is_whd) {
            const size_t plane = static_cast<size_t>(h) * pitch0;
            for (int y = 0; y < h; ++y) {
                const cv::Vec3b* row = resized.ptr<cv::Vec3b>(y);
                for (int x = 0; x < w; ++x) {
                    const size_t off = static_cast<size_t>(y) * pitch0 + x;
                    buf[0 * plane + off] = row[x][2];
                    buf[1 * plane + off] = row[x][1];
                    buf[2 * plane + off] = row[x][0];
                }
            }
        } else {
            for (int y = 0; y < h; ++y) {
                const cv::Vec3b* row = resized.ptr<cv::Vec3b>(y);
                for (int x = 0; x < w; ++x) {
                    const size_t off = (static_cast<size_t>(y) * w + x) * pitch0;
                    buf[off + 0] = row[x][2];
                    buf[off + 1] = row[x][1];
                    buf[off + 2] = row[x][0];
                }
            }
        }
        return true;
    }

    // ImageNet RGB normalization quantized to INT8 / INT16 using model input tensor scale
    const float mean[3] = {123.675f, 116.28f, 103.53f};
    const float stdv[3] = {58.395f, 57.12f, 57.375f};
    const auto scales = BSNN_MODEL::QuantScales(attr);
    const float sc[3] = {
        BSNN_MODEL::ScaleAt(scales, 0),
        BSNN_MODEL::ScaleAt(scales, 1),
        BSNN_MODEL::ScaleAt(scales, 2),
    };
    const bool is16 = (attr.dtype == BSNN_TENSOR_INT16);
    const long lo = is16 ? -32768L : -128L;
    const long hi = is16 ? 32767L : 127L;
    int8_t* dst8 = reinterpret_cast<int8_t*>(buf.data());
    int16_t* dst16 = reinterpret_cast<int16_t*>(buf.data());

    if (is_whd) {
        const size_t plane = static_cast<size_t>(h) * pitch0;
        for (int y = 0; y < h; ++y) {
            const cv::Vec3b* row = resized.ptr<cv::Vec3b>(y);
            for (int x = 0; x < w; ++x) {
                const size_t off = static_cast<size_t>(y) * pitch0 + x;
                const float rgb[3] = {static_cast<float>(row[x][2]),
                                      static_cast<float>(row[x][1]),
                                      static_cast<float>(row[x][0])};
                for (int c = 0; c < 3; ++c) {
                    const float norm = (rgb[c] - mean[c]) / stdv[c];
                    const long q = std::max(lo, std::min(hi, static_cast<long>(std::floor(norm / sc[c] + 0.5f))));
                    if (is16) dst16[c * plane + off] = static_cast<int16_t>(q);
                    else dst8[c * plane + off] = static_cast<int8_t>(q);
                }
            }
        }
    } else {
        for (int y = 0; y < h; ++y) {
            const cv::Vec3b* row = resized.ptr<cv::Vec3b>(y);
            for (int x = 0; x < w; ++x) {
                const size_t off = (static_cast<size_t>(y) * w + x) * pitch0;
                const float rgb[3] = {static_cast<float>(row[x][2]),
                                      static_cast<float>(row[x][1]),
                                      static_cast<float>(row[x][0])};
                for (int c = 0; c < 3; ++c) {
                    const float norm = (rgb[c] - mean[c]) / stdv[c];
                    const long q = std::max(lo, std::min(hi, static_cast<long>(std::floor(norm / sc[c] + 0.5f))));
                    if (is16) dst16[off + c] = static_cast<int16_t>(q);
                    else dst8[off + c] = static_cast<int8_t>(q);
                }
            }
        }
    }
    return true;
}

std::vector<float> dequantize(const BSNN_MODEL& m, size_t index, std::string& error) {
    if (index >= m.GetOutputs().size() || index >= m.GetOutputAttrs().size() ||
        m.GetOutputs()[index] == nullptr || m.GetOutputs()[index]->va == nullptr) {
        error = "no output tensor " + std::to_string(index);
        return {};
    }
    const bsnn_tensor_attr& a = m.GetOutputAttrs()[index];
    const float scale = BSNN_MODEL::QuantScale(a, 0);
    const size_t w = a.dims_size > 0 ? a.dims[0] : 1;
    size_t rows = 1;
    for (int i = 1; i < a.dims_size; ++i) rows *= a.dims[i];
    const size_t pitch = std::max<size_t>(a.pitches[0], w);

    std::vector<float> out(rows * w);
    const void* va = m.GetOutputs()[index]->va;
    for (size_t r = 0; r < rows; ++r) {
        for (size_t x = 0; x < w; ++x) {
            const size_t i = r * pitch + x;
            float v = 0.0f;
            switch (a.dtype) {
                case BSNN_TENSOR_INT8:  v = static_cast<const int8_t*>(va)[i] * scale; break;
                case BSNN_TENSOR_UINT8: v = static_cast<const uint8_t*>(va)[i] * scale; break;
                case BSNN_TENSOR_INT16: v = static_cast<const int16_t*>(va)[i] * scale; break;
                case BSNN_TENSOR_FP32:  v = static_cast<const float*>(va)[i]; break;
                default:
                    error = "unsupported output dtype " + std::to_string(static_cast<int>(a.dtype));
                    return {};
            }
            out[r * w + x] = v;
        }
    }
    return out;
}

void postprocess(const BSNN_MODEL& m) {
    for (size_t k = 0; k < m.GetOutputAttrs().size(); ++k) {
        std::string error;
        const auto v = dequantize(m, k, error);
        if (v.empty()) {
            std::printf("-> output %zu: %s\n", k, error.c_str());
            continue;
        }
        const auto best = std::max_element(v.begin(), v.end());
        std::printf("-> output %zu: %zu values, argmax %ld (%.4f), first:", k, v.size(),
                    static_cast<long>(best - v.begin()), *best);
        for (size_t i = 0; i < std::min<size_t>(v.size(), 8); ++i) std::printf(" %.4f", v[i]);
        std::printf("\n");
    }
}

}  // namespace model
