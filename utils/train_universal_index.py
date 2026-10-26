import argparse
import itertools
import json
import os
import random
import shutil

import faiss
import faiss.contrib.torch_utils
import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoConfig

from utils import fvecio


def parse_args(args=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="Qwen2.5-7B-Instruct")
    parser.add_argument("--model_path", type=str, default=None)
    parser.add_argument("--dataset_name", type=str, required=True, help="sample/index dataset name, e.g. pg19 or longbench_universal")
    parser.add_argument("--n_list", type=int, default=512)
    parser.add_argument("--m", type=int, default=64)
    parser.add_argument("--n_bits", type=int, default=8)
    parser.add_argument("--residual", action="store_true", help="use residual IVF-PQ for key indexes")
    parser.add_argument("--max_train_vectors", type=int, default=None)
    parser.add_argument("--sample_dir", type=str, default="sample")
    parser.add_argument("--output_dir", type=str, default="index")
    parser.add_argument("--max_layers", type=int, default=None, help="test only: limit layers")
    parser.add_argument("--max_heads", type=int, default=None, help="test only: limit KV heads")
    return parser.parse_args(args)


def seed_everything(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.cuda.manual_seed_all(seed)


def subsample_vectors(vectors, max_train_vectors):
    if max_train_vectors is None or vectors.shape[0] <= max_train_vectors:
        return vectors
    idx = np.random.choice(vectors.shape[0], max_train_vectors, replace=False)
    return np.ascontiguousarray(vectors[idx])



def validate_vectors(vectors, dimension, n_list, n_bits, path):
    if vectors.ndim != 2 or vectors.shape[1] != dimension:
        raise ValueError(f"Expected (*, {dimension}) vectors in {path}, got {vectors.shape}")
    minimum = max(n_list, 2 ** n_bits)
    if vectors.shape[0] < minimum:
        raise ValueError(f"{path} has {vectors.shape[0]} vectors; at least {minimum} are required")

def train(model_name, args, config):
    n_layers = min(config.num_hidden_layers, args.max_layers or config.num_hidden_layers)
    n_heads = min(config.num_key_value_heads, args.max_heads or config.num_key_value_heads)
    d = config.hidden_size // config.num_attention_heads
    n_list, m, n_bits = args.n_list, args.m, args.n_bits
    if d % m != 0:
        raise ValueError(f"Head dimension {d} must be divisible by PQ subquantizers m={m}")

    index_name = f"IVF{n_list}PQ{m}_{n_bits}"
    if args.residual:
        index_name = f"{index_name}_residual"
    sample_dir = os.path.join(args.sample_dir, model_name, args.dataset_name)
    out_dir = os.path.join(args.output_dir, model_name, args.dataset_name, index_name)

    if os.path.exists(out_dir):
        shutil.rmtree(out_dir)
    os.makedirs(out_dir, exist_ok=True)

    print(f"Training universal index from {sample_dir} -> {out_dir}")
    for layer, head in tqdm(list(itertools.product(range(n_layers), range(n_heads)))):
        key_path = f"{sample_dir}/key_{layer}_{head}.fvecs"
        value_path = f"{sample_dir}/value_{layer}_{head}.fvecs"
        if not os.path.exists(key_path) or not os.path.exists(value_path):
            raise FileNotFoundError(f"Missing sample files for layer={layer}, head={head}: {key_path}, {value_path}")

        key = subsample_vectors(fvecio.read_fvecs(key_path), args.max_train_vectors)
        validate_vectors(key, d, n_list, n_bits, key_path)
        quantizer = faiss.IndexFlatIP(d)
        index = faiss.IndexIVFPQ(quantizer, d, n_list, m, n_bits, faiss.METRIC_INNER_PRODUCT)
        index.verbose = True
        index.pq.verbose = True
        index.use_precomputed_table = True
        index.by_residual = args.residual
        index.train(key)
        faiss.write_index(index, f"{out_dir}/key_{layer}_{head}.index")
        del key, index

        value = subsample_vectors(fvecio.read_fvecs(value_path), args.max_train_vectors)
        validate_vectors(value, d, 1, n_bits, value_path)
        index = faiss.IndexPQ(d, m, n_bits, faiss.METRIC_INNER_PRODUCT)
        index.by_residual = False
        index.verbose = True
        index.pq.verbose = True
        index.use_precomputed_table = True
        index.train(value)
        faiss.write_index(index, f"{out_dir}/value_{layer}_{head}.index")
        del value, index


if __name__ == "__main__":
    seed_everything(42)
    args = parse_args()
    model_path_map = json.load(open("longbench/config/model2path.json", "r"))
    model_path = args.model_path or model_path_map[args.model]
    config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    train(args.model, args, config)
