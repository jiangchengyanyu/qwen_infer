#pragma once
#include "module.h"
#include "linear.h"
#include "weights.h"

class MLP : public Module
{
private:
    Linear gate_proj_;
    Linear up_proj_;
    Linear down_proj_;

public:
    MLP(const LayerWeights& lw);
    void forward(const Tensor& x, Tensor& out) const override;
};
