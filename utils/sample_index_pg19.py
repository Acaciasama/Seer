import argparse
import json
import os
import random
import shutil

import numpy as np
import torch
from utils.datasets import load_text_dataset
from tqdm import tqdm
from transformers import AutoConfig, AutoTokenizer
from utils import fvecio


def parse_args(args=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="llama-3.1-8B-Instruct")
    parser.add_argument("--model_path", type=str, default=None)
    parser.add_argument("--split", type=str, default="train")
    parser.add_argument("--dataset_path", type=str, default=None, help="local JSON/JSONL/text file; otherwise use emozilla/pg19")
    parser.add_argument("--cache_dir", type=str, default=None, help="Hugging Face dataset cache")
    parser.add_argument("--sample_dir", type=str, default="sample", help="root directory for generated fvecs")
    parser.add_argument("--dataset_name", type=str, default="pg19")
    parser.add_argument("--block_size", type=int, default=32768)
    parser.add_argument("--stride", type=int, default=32768)
    parser.add_argument("--max_samples", type=int, default=32)
    parser.add_argument("--max_blocks", type=int, default=None)
    parser.add_argument("--sample_budget", type=int, default=256)
    parser.add_argument("--encode_ratio", type=float, default=0.9)
    parser.add_argument("--sink_size", type=int, default=4)
    parser.add_argument("--append", action="store_true", help="append to existing sample files")
    return parser.parse_args(args)


def seed_everything(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.cuda.manual_seed_all(seed)


def load_model_and_tokenizer(model_path, model_name, device):
    if "Qwen" in model_name:
        from model.modeling_qwen2 import Qwen2ForCausalLM
        from transformers.models.qwen2.configuration_qwen2 import Qwen2Config

        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True, use_fast=False)
        model = Qwen2ForCausalLM.from_pretrained(
            model_path,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
        ).to(device)
        config = Qwen2Config.from_pretrained(model_path)
    else:
        from model.modeling_llama import LlamaForCausalLM

        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        model = LlamaForCausalLM.from_pretrained(
            model_path,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
        ).to(device)
        config = AutoConfig.from_pretrained(model_path)
    return model.eval(), tokenizer, config


def iter_pg19_blocks(dataset, tokenizer, block_size, stride, max_samples, max_blocks):
    emitted = 0
    for sample_idx, item in enumerate(dataset):
        if max_samples is not None and sample_idx >= max_samples:
            break

        text = item.get("text", "")
        if not text:
            continue

        input_ids = tokenizer(text, truncation=False, return_tensors="pt").input_ids[0]
        if input_ids.numel() <= 1:
            continue

        for begin in range(0, input_ids.numel(), stride):
            end = min(begin + block_size, input_ids.numel())
            if end - begin <= 1:
                break

            yield input_ids[begin:end].unsqueeze(0)
            emitted += 1
            if max_blocks is not None and emitted >= max_blocks:
                return
            if end == input_ids.numel():
                break


def sample_kv(model, tokenizer, config, args, device):
    out_dir = os.path.join(args.sample_dir, args.model, args.dataset_name)
    os.makedirs(out_dir, exist_ok=True)
    if not args.append:
        shutil.rmtree(out_dir)
        os.makedirs(out_dir, exist_ok=True)

    dataset = load_text_dataset("emozilla/pg19", split=args.split, data_path=args.dataset_path, cache_dir=args.cache_dir)
    n_layers = config.num_hidden_layers
    n_heads = config.num_key_value_heads

    blocks = iter_pg19_blocks(
        dataset,
        tokenizer,
        args.block_size,
        args.stride,
        args.max_samples,
        args.max_blocks,
    )

    for input_ids in tqdm(blocks, desc="Sampling PG19 KV"):
        input_ids = input_ids.to(device)
        with torch.no_grad():
            outputs = model(input_ids=input_ids, use_cache=True)

        seq_len = outputs.past_key_values[0][0][0, 0].shape[0]
        q_len = int(seq_len * args.encode_ratio) - args.sink_size
        if q_len <= 0:
            del outputs
            continue

        budget = min(args.sample_budget, q_len)
        idx = args.sink_size + np.random.choice(q_len, budget, replace=False)

        for layer in range(n_layers):
            for head in range(n_heads):
                key = outputs.past_key_values[layer][0][0, head][idx].to(torch.float).cpu().numpy()
                fvecio.write_fvecs(f"{out_dir}/key_{layer}_{head}.fvecs", key, "ab")
                del key

                value = outputs.past_key_values[layer][1][0, head][idx].to(torch.float).cpu().numpy()
                fvecio.write_fvecs(f"{out_dir}/value_{layer}_{head}.fvecs", value, "ab")
                del value

        del outputs


if __name__ == "__main__":
    seed_everything(42)
    args = parse_args()
    model_path_map = json.load(open("longbench/config/model2path.json", "r"))
    model_path = args.model_path or model_path_map[args.model]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer, config = load_model_and_tokenizer(model_path, args.model, device)
    sample_kv(model, tokenizer, config, args, device)
