#!/usr/bin/env python3
"""
分词 sidecar：JSON Lines 协议，stdin 收请求、stdout 回响应。

  {"op":"encode","messages":[...],"add_generation_prompt":true}  -> {"ids":[...]}
  {"op":"decode","ids":[...]}                                     -> {"text":"..."}
  {"op":"ping"}                                                   -> {"ok":true}

启动：python3 -u sidecar.py   （-u 关闭缓冲，否则 Go 端会卡在 ReadString）
"""
import json
import sys

from transformers import AutoTokenizer

MODEL_PATH = "/data/mahao/models/Qwen2.5-0.5B-Instruct"


def main():
    tok = AutoTokenizer.from_pretrained(MODEL_PATH)

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            op = req.get("op")

            if op == "encode":
                ids = tok.apply_chat_template(
                    req["messages"],
                    add_generation_prompt=req.get("add_generation_prompt", True),
                    tokenize=True,
                )
                resp = {"ids": ids}
            elif op == "decode":
                resp = {"text": tok.decode(req["ids"], skip_special_tokens=True)}
            elif op == "ping":
                resp = {"ok": True}
            else:
                resp = {"error": f"unknown op: {op}"}
        except Exception as e:
            resp = {"error": f"{type(e).__name__}: {e}"}

        # 必须 flush，否则 Go 端会一直等
        sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
