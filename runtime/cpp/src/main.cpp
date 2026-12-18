/*******************************************************************************
 * Copyright (c) 2026, Black Sesame Technologies Inc.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/
// MapTRv2 demo on BSNN (bsnnrt 0.13.0).
//
// Do not use <filesystem> here: libbsnnrt 0.13.0 exports its own GCC 8
// std::filesystem symbols, which crash binaries built with GCC 11 that use it.
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include <opencv2/imgcodecs.hpp>

#include "benchmark_timing.h"
#include "bsnn_model_load.h"
#include "model_process.h"

namespace {

// Minimal NPY v1 writer (float32, 1-D) for comparing C++ with Python / PC outputs.
bool save_npy(const std::string& path, const std::vector<float>& v) {
    std::string dict = "{'descr': '<f4', 'fortran_order': False, 'shape': (" +
                       std::to_string(v.size()) + ",), }";
    dict += std::string((64 - (10 + dict.size() + 1) % 64) % 64, ' ') + "\n";
    std::ofstream out(path, std::ios::binary);
    const unsigned char magic[] = {0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0};
    const uint16_t len = static_cast<uint16_t>(dict.size());
    out.write(reinterpret_cast<const char*>(magic), sizeof(magic));
    out.write(reinterpret_cast<const char*>(&len), sizeof(len));
    out.write(dict.data(), static_cast<std::streamsize>(dict.size()));
    out.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(float)));
    return static_cast<bool>(out);
}

}  // namespace

int main(int argc, char* argv[]) {
    std::string image_path = "./input.jpg";
    std::string model_dir = "./model";
    std::string dump_path;
    const char* engine_cli = nullptr;
    for (int i = 1; i < argc; ++i) {
        if (bst_bsnn::parse_engine_cli(argc, argv, i, &engine_cli)) continue;
        const bool has_val = i + 1 < argc;
        if (!std::strcmp(argv[i], "-i") && has_val) image_path = argv[++i];
        else if (!std::strcmp(argv[i], "-m") && has_val) model_dir = argv[++i];
        else if (!std::strcmp(argv[i], "-d") && has_val) dump_path = argv[++i];
        else if (!std::strcmp(argv[i], "-h") || !std::strcmp(argv[i], "--help")) {
            std::printf("Usage: %s -i IMAGE -m MODEL_DIR [-d OUT0.npy] [--engine auto|top|lite]\n", argv[0]);
            return 0;
        }
    }
    std::printf("-> Input image: %s\n-> Model dir:   %s\n", image_path.c_str(), model_dir.c_str());

    const cv::Mat img = cv::imread(image_path, cv::IMREAD_COLOR);
    if (img.empty()) {
        std::cerr << "Error: failed to read image: " << image_path << '\n';
        return 1;
    }
    BSNN_MODEL net(model_dir, 1, bst_bsnn::resolve_target_engine(engine_cli));
    if (!net.model_init_succ_ || net.GetInputAttrs().empty()) {
        std::cerr << "Error: model initialization failed\n";
        return 1;
    }
    const bsnn_tensor_attr& in = net.GetInputAttrs()[0];
    std::printf("-> Input tensor: W=%u H=%u D=%u pitch=%u dtype=%d size=%zu\n",
                in.dims[0], in.dims[1], in.dims_size > 2 ? in.dims[2] : 1u,
                in.pitches[0], static_cast<int>(in.dtype), static_cast<size_t>(in.size));

    std::string error;
    std::vector<uint8_t> input;
    const auto t0 = std::chrono::steady_clock::now();
    if (!model::preprocess(img, in, input, error)) {
        std::cerr << "Error: preprocess: " << error << '\n';
        return 1;
    }
    const double pre_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();

    // Run() warms up once, then times one synchronous bsnn_run + bsnn_wait.
    if (!net.Run(input.data(), input.size())) {
        std::cerr << "Error: inference failed\n";
        return 1;
    }
    std::printf("-> Preprocess time: %.3f ms\n", pre_ms);
    bst_benchmark::print_engine_inference_stats(net.engine_label(), net.LastInferUs());

    model::postprocess(net);
    if (!dump_path.empty()) {
        const auto out0 = model::dequantize(net, 0, error);
        if (out0.empty() || !save_npy(dump_path, out0)) {
            std::cerr << "Warning: failed to dump output 0 to " << dump_path << '\n';
        } else {
            std::printf("-> Dumped output 0 (%zu floats): %s\n", out0.size(), dump_path.c_str());
        }
    }
    std::printf("SUCCESS\n");
    return 0;
}
