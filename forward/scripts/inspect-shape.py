# pytorch的前向推理

import torch

from transformers import AutoTokenizer,AutoModelForCausalLM

model_path='/data/mahao/models/Qwen2.5-0.5B-Instruct'

# 给分词器复制，并且获得模型
tokenizer=AutoTokenizer.from_pretrained(model_path);
model=AutoModelForCausalLM.from_pretrained(
    model_path,
    torch_dtype=torch.bfloat16,
    low_cpu_mem_usage=False,
)

#接下来进行分词

text = "你好，世界"
inputs = tokenizer(text, return_tensors="pt").to(model.device)
input_ids = inputs["input_ids"]
print(f"input_ids shape: {input_ids.shape}")
print(f"tokens: {tokenizer.convert_ids_to_tokens(input_ids[0])}\n")


'''
#打印模块名
for name,mod in model.named_modules():
    print(name,type(mod).__name__)

'''


#接下来定义一个回调函数，等一个模块跑完后，pytorch会自动调用对应的hook

def make_hook(module_name):#这里就是刚才提到的关于module的东西
    def hook_fn(module,inp,out):
        # 不读 inp（位置参数元组）：像 self_attn 这种用关键字参数调用的模块，
        # 它的 inp 是空元组 ()，读 inp[0] 会 IndexError。我们只需要输出 shape。
        if isinstance(out, tuple):
            out_tensor = out[0]
        else:
            out_tensor = out
        print(f"[{module_name}]  out: {out_tensor.shape}")
    return hook_fn


# 4. 挑选我们关心的模块注册 hook
hook_handles = []

# embedding
m = model.model.embed_tokens
hook_handles.append(m.register_forward_hook(make_hook("embed_tokens")))

# 每一层 Transformer block 内部关键节点
for layer_idx, layer in enumerate(model.model.layers):
    prefix = f"layers.{layer_idx}"
    hook_handles.append(layer.input_layernorm.register_forward_hook(make_hook(f"{prefix}.input_layernorm")))
    hook_handles.append(layer.self_attn.register_forward_hook(make_hook(f"{prefix}.self_attn")))
    hook_handles.append(layer.post_attention_layernorm.register_forward_hook(make_hook(f"{prefix}.post_attention_layernorm")))
    hook_handles.append(layer.mlp.register_forward_hook(make_hook(f"{prefix}.mlp")))

# 最后的 norm 和 lm_head
hook_handles.append(model.model.norm.register_forward_hook(make_hook("model.norm")))
hook_handles.append(model.lm_head.register_forward_hook(make_hook("lm_head")))

#接下来 进行前向传播
for _ in range(10):
    with torch.no_grad():
        res = model(input_ids)

    next_id=res.logits[0,-1].argmax()
    input_ids=torch.cat([input_ids,next_id.reshape(1,1)],dim=1)


print("===== 前向结束 =====")
#print(res)
print(f"最终 logits shape: {res.logits.shape}")

print(tokenizer.decode(input_ids[0])) 
# 清理 hook，避免残留
for h in hook_handles:
    h.remove()