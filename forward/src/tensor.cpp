#include "tensor.h"

Tensor::Tensor(int rows,int cols)
{
    resize(rows,cols);
}

void Tensor::resize(int rows, int cols)
{
    rows_=rows;
    cols_=cols;
    data_.resize(rows*cols,0.0f);//直接清空了对应的张量

}

float* Tensor::data()
{
    return data_.data();
}

const float* Tensor::data()const
{
    return data_.data();
}

int Tensor::rows() const
{
    return rows_;
}
int Tensor::cols() const
{
    return cols_;
}

int Tensor::size() const
{
    return rows_*cols_;
}

float& Tensor::operator()(int r,int c)
{
    #ifndef NDEBUG
        if(r<0||r>=rows_||c<0||c>=cols_)
        {
            throw std::out_of_range("out of range");
        }
    #endif

    return data_[r*cols_+c];

}
float Tensor::operator()(int r, int c) const
{
    #ifndef NDEBUG
        if(r<0||r>=rows_||c<0||c>=cols_)
        {
            throw std::out_of_range("out of range");
        }
    #endif

    return data_[r*cols_+c];
}
