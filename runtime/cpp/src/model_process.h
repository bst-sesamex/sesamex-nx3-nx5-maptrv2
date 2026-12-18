/*******************************************************************************
 * Copyright (c) 2026, Black Sesame Technologies Inc.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/
#ifndef MODEL_PROCESS_H
#define MODEL_PROCESS_H

#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "bsnn.h"

class BSNN_MODEL;

namespace model {

// OpenCV BGR image -> packed model input (planar, row pitch from the model).
// Produces the same bytes as preprocess() in
// runtime/python/maptrv2_backbone_process.py (verify with compare_outputs.py).
bool preprocess(const cv::Mat& bgr, const bsnn_tensor_attr& attr,
                std::vector<uint8_t>& buf, std::string& error);

// Valid (pitch-free) elements of output `index`, dequantized to float.
std::vector<float> dequantize(const BSNN_MODEL& model, size_t index, std::string& error);

// Prints a summary of the raw output tensors; 3D decoding is not part of this sample.
void postprocess(const BSNN_MODEL& model);

}  // namespace model

#endif
