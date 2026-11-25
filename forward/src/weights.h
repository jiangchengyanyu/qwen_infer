//定义对应的权重加载方式

#pragma once

#include <vector>
#include <cstdint>
#include <string>

#include "config.h"


//首先针对单层的权重，按照导出顺序定义
/*
    input_layernorm.weight",
    "self_attn.q_proj.weight",
    "self_attn.q_proj.bias",
    "self_attn.k_proj.weight",
    "self_attn.k_proj.bias",
    "self_attn.v_proj.weight",
    "self_attn.v_proj.bias",
    "self_attn.o_proj.weight",
    "post_attention_layernorm.weight",
    "mlp.gate_proj.weight",
    "mlp.up_proj.weight",
    "mlp.down_proj.weight",
*/
struct LayerWeights
{
    std::vector<float> input_layernorm_weight;
    std::vector<float> q_proj_weight;
    std::vector<float> q_proj_bias;
    std::vector<float> k_proj_weight;
    std::vector<float> k_proj_bias;
    std::vector<float> v_proj_weight;
    std::vector<float> v_proj_bias;
    std::vector<float> o_proj_weight;

    std::vector<float> post_attention_layernorm_weight;

    std::vector<float> gate_proj_weight;
    std::vector<float> up_proj_weight;
    std::vector<float> down_proj_weight;
};

//定义整个模型的权重
struct Weights
{
    //最开始的分词权重
    std::vector<float> embed_tokens_weight;

    //24层模型权重
    LayerWeights layers[NUM_LAYERS];

    //最后的norm权重
    std::vector<float> final_norm_weight;


    //定义方法
    bool load(const char* path);

    bool check() const;

};
