//这个的目的主要是自己手动实现tensor，尽可能减少存储复制

#pragma once
#include<vector>
#include<stdexcept>


class Tensor
{
    //对于一个张量最基本的就是tensor类
    int rows_=0;
    int cols_=0;
    std::vector<float> data_;

public:
    //使用默认的构造函数
    Tensor()=default;
    Tensor(int rows,int cols);

    //防止张量被拷贝，导致OOM
    Tensor(const Tensor&)=delete;//防止tensor b=a;
    Tensor& operator=(const Tensor&)=delete;

    Tensor(Tensor&&)=default;
    Tensor& operator=(Tensor&&)=default;

    //重新分配
    void resize(int rows,int cols);
    float* data();
    const float* data()const;

    int rows() const;
    int cols() const;

    int size() const;


    //这个方便按照对应的位置读取
    float& operator()(int r,int c);//返回的是引用，可以修改
    float operator()(int r, int c) const;//不可以修改
};