#pragma once
#include "module.h"
#include "ops.h"

class RMSNorm : public Module
{
private:
    const float* w_ = nullptr;
    int size_ = 0;
    float eps_ = 1e-6f;

public:
    RMSNorm(const float* w, int size, float eps = 1e-6f);
    void forward(const Tensor& x, Tensor& out) const override;
};
