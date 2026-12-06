#pragma once

#include <cstdint>

#include "tensor.h"

namespace ops
{

    //实现基本的矩阵乘法

    void matvec(const float*w,const float*x,float *y,int out,int in);

    // 设置 matvec 并行线程数（num_threads 子句，跨线程生效；<=0 忽略）
    void set_threads(int n);

    //RMSNORM

    void rms_norm(const float* x, const float* w, float* y, int n, float eps = 1e-6f);

    // 单行 softmax，长 n：y[i] = exp(x[i]-max) / Σ exp(x[j]-max)
    void softmax(const float* x, float* y, int n);

    // 对单个 head 向量 x（长 head_dim）就地做位置 pos 的 RoPE
    void apply_rotary(float* x, int head_dim, int pos, float rope_theta);

    // 逐元素 SiLU：y[i] = x[i] * sigmoid(x[i]) = x[i] / (1 + exp(-x[i]))
    void silu(const float* x, float* y, int n);

    // 找到数组里最大值下标
    int argmax(const float* x, int n);

    //按照温度进行采样
    int sample(const float* logits,int n,float temperature,int top_k,float top_p,uint64_t& rng_state);

}//namespace ops