#!/usr/bin/env python3
# token id 序列 -> 文本
import sys
from transformers import AutoTokenizer

MODEL_PATH = "/data/mahao/models/Qwen2.5-0.5B-Instruct"
tok = AutoTokenizer.from_pretrained(MODEL_PATH)


'''
def main():
    tok = AutoTokenizer.from_pretrained(MODEL_PATH)
    # 有命令行参数就当成 id 列表；否则从 stdin 读
    if len(sys.argv) > 1:
        ids = [int(x) for x in sys.argv[1:]]
    else:
        ids = [int(x) for x in sys.stdin.read().split()]

    text = tok.decode(ids, skip_special_tokens=True)
    print(text)


if __name__ == "__main__":
    main()
'''

def decode(ids):#传入推理生成的列表
    return tok.decode(ids,skip_special_tokens=True)
