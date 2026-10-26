import argparse
import json
import os
import random
import shutil

import numpy as np
import torch
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoConfig, AutoTokenizer

from utils import fvecio


DEFAULT_DATASETS = [
    "narrativeqa",
    "qasper",
    "multifieldqa_en",
    "hotpotqa",
    "musique",
    "dureader",
    "trec",
    "triviaqa",
    "samsum",
]


def parse_args(args=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="Qwen2.5-7B-Instruct")
    parser.add_argument("--model_path", type=str, default=None)
    parser.add_argument("--dataset_name", type=str, default="longbench_universal")
    parser.add_argument("--datasets", type=str, default=",".join(DEFAULT_DATASETS))
    parser.add_argument("--data_dir", type=str, default=None)
    parser.add_argument("--max_samples_per_dataset", type=int, default=64)
    parser.add_argument("--sample_budget", type=int, default=256)
    parser.add_argument("--encode_ratio", type=float, default=0.9)
    parser.add_argument("--sink_size", type=int, default=4)
    parser.add_argument("--append", action="store_true", help="append to existing sample files")
    parser.add_argument("--use_hf", action="store_true", help="load LongBench from THUDM/LongBench instead of local jsonl")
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


def build_chat(tokenizer, prompt, model_name):
    if "llama-3.1" in model_name:
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": prompt},
        ]
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    if "Qwen" in model_name:
        messages = [
            {"role": "system", "content": "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."},
            {"role": "user", "content": prompt},
        ]
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return prompt


def load_longbench_dataset(dataset, data_dir, use_hf):
    if use_hf:
        return list(load_dataset("THUDM/LongBench", dataset, split="test", trust_remote_code=True))

    path = os.path.join(data_dir, f"{dataset}.jsonl") if data_dir else None
    if path and os.path.exists(path):
        with open(path, "r", encoding="utf-8") as fin:
            return [json.loads(line) for line in fin]

    return list(load_dataset("THUDM/LongBench", dataset, split="test", trust_remote_code=True))


def sample_prompt_kv(model, tokenizer, config, model_name, prompt, out_dir, args, device):
    input_batch = tokenizer(prompt, truncation=False, return_tensors="pt").to(device)
    with torch.no_grad():
        output = model.generate(
            **input_batch,
            max_new_tokens=1,
            num_beams=1,
            do_sample=False,
            temperature=1.0,
            pad_token_id=tokenizer.eos_token_id,
            return_dict_in_generate=True,
            output_scores=True,
        )

    seq_len = output.past_key_values[0][0][0, 0].shape[0]
    q_len = int(seq_len * args.encode_ratio) - args.sink_size
    if q_len <= 0:
        del output
        return

    budget = min(args.sample_budget, q_len)
    idx = args.sink_size + np.random.choice(q_len, budget, replace=False)
    for layer in range(config.num_hidden_layers):
        for head in range(config.num_key_value_heads):
            key = output.past_key_values[layer][0][0, head][idx].to(torch.float).cpu().numpy()
            fvecio.write_fvecs(f"{out_dir}/key_{layer}_{head}.fvecs", key, "ab")
            del key

            value = output.past_key_values[layer][1][0, head][idx].to(torch.float).cpu().numpy()
            fvecio.write_fvecs(f"{out_dir}/value_{layer}_{head}.fvecs", value, "ab")
            del value
    del output


def main():
    seed_everything(42)
    args = parse_args()
    model_path_map = json.load(open("longbench/config/model2path.json", "r"))
    model_maxlen = json.load(open("longbench/config/model2maxlen.json", "r"))
    dataset_prompt = json.load(open("longbench/config/dataset2prompt.json", "r"))
    model_path = args.model_path or model_path_map[args.model]
    max_length = model_maxlen[args.model]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer, config = load_model_and_tokenizer(model_path, args.model, device)

    out_dir = f"sample/{args.model}/{args.dataset_name}"
    os.makedirs(out_dir, exist_ok=True)
    if not args.append:
        shutil.rmtree(out_dir)
        os.makedirs(out_dir, exist_ok=True)

    datasets = [name.strip() for name in args.datasets.split(",") if name.strip()]
    for dataset in datasets:
        data = load_longbench_dataset(dataset, args.data_dir, args.use_hf)
        if args.max_samples_per_dataset is not None:
            data = data[: args.max_samples_per_dataset]
        prompt_format = dataset_prompt[dataset]
        for json_obj in tqdm(data, desc=f"Sampling {dataset}"):
            prompt = prompt_format.format(**json_obj)
            tokenized_prompt = tokenizer(prompt, truncation=False, return_tensors="pt").input_ids[0]
            if len(tokenized_prompt) > max_length:
                half = int(max_length / 2)
                prompt = tokenizer.decode(tokenized_prompt[:half], skip_special_tokens=True) + tokenizer.decode(
                    tokenized_prompt[-half:], skip_special_tokens=True
                )
            if dataset not in ["trec", "triviaqa", "samsum", "lsht", "lcc", "repobench-p"]:
                prompt = build_chat(tokenizer, prompt, args.model)
            sample_prompt_kv(model, tokenizer, config, args.model, prompt, out_dir, args, device)


if __name__ == "__main__":
    main()
