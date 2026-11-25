#!/usr/bin/env python3
# 文本 -> token id 序列（空格分隔打印，供 C++ 读取）
import sys
from transformers import AutoTokenizer

MODEL_PATH = "/data/mahao/models/Qwen2.5-0.5B-Instruct"
tok = AutoTokenizer.from_pretrained(MODEL_PATH)


'''
def main():
    tok = AutoTokenizer.from_pretrained(MODEL_PATH)
    # 有命令行参数就当文本；否则从 stdin 读一行
    if len(sys.argv) > 1:
        text = " ".join(sys.argv[1:])
    else:
        text = sys.stdin.read().strip()

    messages=[
        {"role":"system","content":"你是一个有帮助的助手"},
        {"role":"user","content":text},
    ]
    ids=tok.apply_chat_template(messages,add_generation_prompt=True,tokenizer=True)

    print(" ".join(str(i) for i in ids))


if __name__ == "__main__":
    main()
'''

#使用apply_chat_templat直接返回ids列表

def tokenize(message):
    return tok.apply_chat_template(message,add_generation_prompt=True,tokenize=True)

