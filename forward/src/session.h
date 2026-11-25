#pragma once 

#include <vector>
#include "tensor.h"
#include "config.h"

//存储每一层的KVcache，并且记录已经写入的tokens数

struct LayerKVcache
{
    Tensor k,v;
    int pos=0;//记录token数

    LayerKVcache(): k(MAX_SEQ_LEN, NUM_KV_HEADS * HEAD_DIM),
                    v(MAX_SEQ_LEN, NUM_KV_HEADS * HEAD_DIM) {}
};

//完整的24层
struct Session
{
    std::vector<LayerKVcache> layers;

    Session()
    {
        layers.reserve(NUM_LAYERS);
        for(int i=0;i<NUM_LAYERS;++i)
        {
            layers.emplace_back();
        }
    }

    void reset()
    {
        for(auto& it:layers)
        {
            it.pos=0;//将token数归零
        }
    }
};