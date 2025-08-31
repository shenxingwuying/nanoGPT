# generate_lgz.py
# 适配 nanoGPT (commit 93a43d9a5c22450bbf06e78da2cb6eeef084b717)
# - 自动从 meta.pkl 读取词表大小/映射
# - 自动从 ckpt 读取模型结构参数
# - 自动判断并设置 bias（若权重无 .bias，则强制 bias=False）
# - 支持命令行参数：prompt / max_new_tokens / temperature / top_k

import os
import pickle
import argparse
import torch
from model import GPTConfig, GPT

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", type=str, default="out-romance-char-debug",
                        help="训练输出目录，内含 ckpt.pt / meta.pkl")
    parser.add_argument("--prompt", type=str, default="诸葛亮曰：",
                        help="生成起始提示")
    parser.add_argument("--max_new_tokens", type=int, default=100,
                        help="生成新 token 数")
    parser.add_argument("--temperature", type=float, default=1.0,
                        help="采样温度（>1更随机，<1更保守）")
    parser.add_argument("--top_k", type=int, default=0,
                        help="top-k 采样；0 表示不启用")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu",
                        help="cuda 或 cpu")
    return parser.parse_args()

def main():
    args = parse_args()

    # 路径
    ckpt_path = os.path.join(args.out_dir, "ckpt.pt")
    meta_path = os.path.join(args.out_dir, "meta.pkl")
    assert os.path.exists(ckpt_path), f"ckpt 不存在: {ckpt_path}"
    assert os.path.exists(meta_path), f"meta 不存在: {meta_path}"

    # 载入 meta（词表与映射）
    with open(meta_path, "rb") as f:
        meta = pickle.load(f)
    stoi = meta["stoi"]
    itos = meta["itos"]
    vocab_size_meta = meta["vocab_size"]
    print(f"Meta vocab size: {vocab_size_meta}")

    # 载入 checkpoint
    checkpoint = torch.load(ckpt_path, map_location="cpu")
    state_dict = checkpoint["model"]
    model_args = checkpoint["model_args"]
    config_data = checkpoint.get("config", None)

    # 检测权重中是否包含 bias（你的权重没有 .bias）
    has_bias_in_ckpt = any(k.endswith(".bias") for k in state_dict.keys())
    print(f"Checkpoint has bias tensors: {has_bias_in_ckpt}")

    # 构造 GPTConfig：以 ckpt 的结构为主，但强制使用 meta 的 vocab_size；
    # 同时根据权重是否含 bias，强制设定 bias，确保结构一致。
    def build_config_from(model_args_or_dict):
        # 允许从 dict 或命名字段构建
        # 兼容 keys：vocab_size, block_size, n_layer, n_head, n_embd, dropout, bias
        valid_keys = {"vocab_size", "block_size", "n_layer", "n_head", "n_embd", "dropout", "bias"}
        base = {}
        for k in valid_keys:
            if isinstance(model_args_or_dict, dict) and (k in model_args_or_dict):
                base[k] = model_args_or_dict[k]
        # 强制词表大小与 meta 一致
        base["vocab_size"] = vocab_size_meta
        # 若未提供 dropout，设置为 0.0（训练用的字符级一般为 0）
        base.setdefault("dropout", 0.0)
        # 关键：根据权重自动对齐 bias（你的权重无 bias）
        base["bias"] = has_bias_in_ckpt
        return GPTConfig(**base)

    if config_data is None:
        # 老式保存：只有 model_args
        config = build_config_from(model_args)
    else:
        if isinstance(config_data, dict):
            config = build_config_from(config_data)
        else:
            # 万一保存的是 GPTConfig 对象，也还是要覆盖 vocab_size 与 bias
            cfg_dict = {k: getattr(config_data, k) for k in vars(config_data)}
            config = build_config_from(cfg_dict)

    print(f"Config vocab size: {config.vocab_size}")
    print(f"Config: n_layer={config.n_layer}, n_head={config.n_head}, n_embd={config.n_embd}, block_size={config.block_size}, dropout={config.dropout}, bias={getattr(config,'bias',False)}")

    # 创建模型并加载权重
    model = GPT(config)
    print(f"number of parameters: {sum(p.numel() for p in model.parameters())/1e6:.2f}M")
    model.load_state_dict(state_dict)  # 结构已对齐，应不再报缺少 bias
    model.eval().to(args.device)

    # 编解码函数（字符级）
    def encode(s: str):
        return [stoi[c] for c in s]

    def decode(tokens):
        return "".join([itos[t] for t in tokens])

    # 构造上下文
    context = torch.tensor(encode(args.prompt), dtype=torch.long, device=args.device)[None, :]

    # 生成（使用 nanoGPT 自带的 generate；若支持 temperature/top_k，就传入）
    with torch.no_grad():
        # 某些版本的 GPT.generate 支持 temperature/top_k 参数；若不支持，可注释掉并用默认采样
        try:
            y = model.generate(
                context,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_k=args.top_k if args.top_k > 0 else None
            )
        except TypeError:
            # 回退：旧版本 generate 不带 temperature/top_k
            y = model.generate(context, max_new_tokens=args.max_new_tokens)

    out = decode(y[0].tolist())
    print("\n=== Generation ===")
    print(f"Prompt: {args.prompt}")
    print(out)

if __name__ == "__main__":
    main()
