import subprocess

from tokenizer import tokenize
from detokenize import decode

INFER_BIN = "/data/mahao/model-infer/forward/build/qwen2_infer"


def infer(ids):  # 把 tokenizer 的输出 id 喂给 C++ 推理
    argv = [INFER_BIN] + [str(i) for i in ids]
    res = subprocess.run(argv, capture_output=True, text=True)

    if res.returncode != 0:
        print(f"[C++推理报错] stderr: {res.stderr}")
        return []

    out_ids = []
    for s in res.stdout.strip().split():
        if s:
            out_ids.append(int(s))
    return out_ids


def main():
    message = [{"role": "system", "content": "你是一个有帮助的助手"}]

    while True:
        user_input = input("你: ").strip()
        if user_input.lower() in ("exit", "quit", "q"):
            print("助手: 再见！")
            break
        if not user_input:
            continue

        message.append({"role": "user", "content": user_input})

        ids = tokenize(message)
        gen = infer(ids)
        reply = decode(gen)

        print("助手:", reply)

        message.append({"role": "assistant", "content": reply})


if __name__ == "__main__":
    main()
