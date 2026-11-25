#权重导出

from safetensors import safe_open
import torch

tensor_path='/data/mahao/models/Qwen2.5-0.5B-Instruct/model.safetensors'

out_bin_path = "/data/mahao/model-infer/model/qwen2_0.5b_fp32.bin"

# 层内固定顺序
layer_order = [
    "input_layernorm.weight",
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
]
tensor_list=[]
#定义对应的列表
tensor_list.append("model.embed_tokens.weight")
for i in range(24):
    for subname in layer_order:
        full_name = f"model.layers.{i}.{subname}"
        tensor_list.append(full_name)

tensor_list.append("model.norm.weight")

#进行转换
def main():
    outfile=open(out_bin_path,"wb")
    
    with safe_open(tensor_path, framework='pt') as f:
        totalbytes=0
        for name in tensor_list:
            t_f16=f.get_tensor(name)
            t_f32=t_f16.float().contiguous()

            arr=t_f32.numpy()
            by=arr.tobytes()

            numel=t_f32.numel()#统计张量里面的浮点个数
            bsize=len(by)

            print(f"{name} | numel={numel} | bsize={bsize}")


            outfile.write(by)
            totalbytes+=bsize
    outfile.close()
    print(f"Finished. Total tensors: {len(tensor_list)}, total bytes: {totalbytes}")


if __name__=="__main__":
    main()
