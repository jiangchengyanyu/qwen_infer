#pragma once
#include "tensor.h"

class Module 
{
public:
    virtual ~Module() = default;
    virtual void forward(const Tensor& x, Tensor& out) const = 0;
};
