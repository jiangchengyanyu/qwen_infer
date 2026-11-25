#pragma once
#include "module.h"
#include "ops.h"

class Linear : public Module
{
private:
    const float* w_ = nullptr;
    const float* b_ = nullptr;   // 偏置，可为空
    int out_ = 0;
    int in_ = 0;

public:
    Linear(const float* w, int out, int in, const float* b = nullptr);
    void forward(const Tensor& x, Tensor& out) const override;
};
