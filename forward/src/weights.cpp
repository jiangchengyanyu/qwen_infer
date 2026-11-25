#include "weights.h"

#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>


//定义从文件里面读取的函数
static bool read_vec(std::ifstream& f,std::vector<float>& vec,size_t n_elem)
{
    vec.resize(n_elem);
    if(!f.read(reinterpret_cast<char*>(vec.data()),n_elem*sizeof(float)))
    {
        return false;
    }
    return true;
}

bool Weights::load(const char* path)
{
    std::ifstream f(path, std::ios::binary);

    if(!f.is_open())
    {
        std::cerr << "cannot open bin: " << path << "\n";
        return false;
    }

    //加载embed的权重
    if(!read_vec(f,embed_tokens_weight,VOCAB_SIZE*HIDDEN_SIZE)) return false;

    //加载24层权重
    for(int i=0;i<NUM_LAYERS;i++)
    {
        auto& lw=layers[i];
        if(!read_vec(f,lw.input_layernorm_weight,HIDDEN_SIZE)) return false;

        if (!read_vec(f, lw.q_proj_weight, HIDDEN_SIZE * HIDDEN_SIZE)) return false;
        if (!read_vec(f, lw.q_proj_bias, HIDDEN_SIZE)) return false;
        if (!read_vec(f, lw.k_proj_weight, (NUM_KV_HEADS * HEAD_DIM) * HIDDEN_SIZE)) return false;
        if (!read_vec(f, lw.k_proj_bias, NUM_KV_HEADS * HEAD_DIM)) return false;
        if (!read_vec(f, lw.v_proj_weight, (NUM_KV_HEADS * HEAD_DIM) * HIDDEN_SIZE)) return false;
        if (!read_vec(f, lw.v_proj_bias, NUM_KV_HEADS * HEAD_DIM)) return false;
        if (!read_vec(f, lw.o_proj_weight, HIDDEN_SIZE * HIDDEN_SIZE)) return false;

        if (!read_vec(f, lw.post_attention_layernorm_weight, HIDDEN_SIZE)) return false;

        if (!read_vec(f, lw.gate_proj_weight, INTERMEDIATE_SIZE * HIDDEN_SIZE)) return false;
        if (!read_vec(f, lw.up_proj_weight, INTERMEDIATE_SIZE * HIDDEN_SIZE)) return false;
        if (!read_vec(f, lw.down_proj_weight, HIDDEN_SIZE * INTERMEDIATE_SIZE)) return false;

    }

    //读最后的final_norm
    if(!read_vec(f,final_norm_weight,HIDDEN_SIZE)) return false;

    f.peek();
    if(!f.eof())
    {
        std::cerr << "[WARNING] bin has extra bytes after reading all tensors\n";
    }

    return true;
}

bool Weights::check() const {
    size_t total_bytes = 0;
    total_bytes += embed_tokens_weight.size() * sizeof(float);
    for (int l = 0; l < NUM_LAYERS; ++l) {
        const auto& lw = layers[l];
        total_bytes += lw.input_layernorm_weight.size() * sizeof(float);
        total_bytes += lw.q_proj_weight.size() * sizeof(float);
        total_bytes += lw.q_proj_bias.size() * sizeof(float);
        total_bytes += lw.k_proj_weight.size() * sizeof(float);
        total_bytes += lw.k_proj_bias.size() * sizeof(float);
        total_bytes += lw.v_proj_weight.size() * sizeof(float);
        total_bytes += lw.v_proj_bias.size() * sizeof(float);
        total_bytes += lw.o_proj_weight.size() * sizeof(float);
        total_bytes += lw.post_attention_layernorm_weight.size() * sizeof(float);
        total_bytes += lw.gate_proj_weight.size() * sizeof(float);
        total_bytes += lw.up_proj_weight.size() * sizeof(float);
        total_bytes += lw.down_proj_weight.size() * sizeof(float);
    }
    total_bytes += final_norm_weight.size() * sizeof(float);

    std::cout << "Calculated total bytes: " << total_bytes << "\n";
    if (total_bytes != EXPECTED_BIN_BYTES) {
        std::cerr << "[FAIL] size mismatch! expected " << EXPECTED_BIN_BYTES << "\n";
        return false;
    }

    // —— 值校验：总字节对，再对几个具体数值，防止同尺寸张量错序 ——
    auto close = [](double a, double b, double tol) { return std::fabs(a - b) <= tol; };

    double embed_sum = 0.0;
    for (float v : embed_tokens_weight) embed_sum += v;
    std::cout << std::setprecision(15) << "embed sum: " << embed_sum << "\n";
    if (!close(embed_sum, 7001.631118574941, 1e-3)) {
        std::cerr << "[FAIL] embed sum mismatch\n";
        return false;
    }

    const double e0 = embed_tokens_weight[0];
    const double e1 = embed_tokens_weight[1];
    const double e2 = embed_tokens_weight[2];
    std::cout << "embed[0:3]: " << e0 << ", " << e1 << ", " << e2 << "\n";
    if (!close(e0, -0.0103759765625, 1e-6) || !close(e1, 0.040771484375, 1e-6) || !close(e2, 0.00970458984375, 1e-6)) {
        std::cerr << "[FAIL] embed[0:3] mismatch\n";
        return false;
    }

    double q0_sum = 0.0;
    for (float v : layers[0].q_proj_weight) q0_sum += v;
    std::cout << "q_proj.L0 sum: " << q0_sum << "\n";
    if (!close(q0_sum, -13.570787255768664, 1e-3)) {
        std::cerr << "[FAIL] q_proj.L0 sum mismatch\n";
        return false;
    }

    if (!close(final_norm_weight[0], 7.59375, 1e-6)) {
        std::cerr << "[FAIL] final_norm[0] mismatch\n";
        return false;
    }

    std::cout << "[OK] all weight checks passed\n";
    return true;
}