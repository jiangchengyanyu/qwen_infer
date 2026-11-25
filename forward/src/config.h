//这个主要用于定义对应的常量参数

#pragma once

#include <cstdint>

//千问2固定参数
constexpr int VOCAB_SIZE      = 151936;
constexpr int HIDDEN_SIZE     = 896;
constexpr int NUM_LAYERS      = 24;
constexpr int NUM_HEADS       = 14;
constexpr int NUM_KV_HEADS    = 2;
constexpr int HEAD_DIM        = HIDDEN_SIZE / NUM_HEADS; // 64
constexpr int INTERMEDIATE_SIZE = 4864;

constexpr float ROPE_THETA   = 1000000.0f;
constexpr float RMS_NORM_EPS = 1e-6f;

constexpr int EOS_TOKEN_ID   = 151645;
constexpr int MAX_NEW_TOKENS = 32;
constexpr int MAX_SEQ_LEN    = 512;   // KV cache 最大长度（prompt + 生成）
constexpr int NUM_THREADS    = 16;    // OpenMP 线程数（内存瓶颈负载的甜点，128 核别全开）

constexpr int TENSOR_COUNT = 290;
constexpr size_t EXPECTED_BIN_BYTES = 1976131072ULL;


//进行随机采样
constexpr float TEMPERATURE=0.8f;
constexpr int top_k=50;
constexpr float top_p=0.9f;

//权重路径
constexpr const char* WEIGHT_BIN_PATH="/data/mahao/model-infer/model/qwen2_0.5b_fp32.bin";
