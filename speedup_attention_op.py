import torch
from model.ivfpq_llama import LlamaForCausalLM
from transformers import LlamaConfig
from utils.ivfpq_cache_utils import DynamicCache
from torch import profiler

import math
import triton
import time
import argparse
# ************************************************* #
# ************************************************* #

def seed_everything(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.cuda.manual_seed_all(seed)
seed_everything(42)

def profiling(
        query_states,
        cache,
        layer
):
    cache.reorder(layer)
    with profiler.profile(
        activities=[
            profiler.ProfilerActivity.CPU,
            profiler.ProfilerActivity.CUDA,  # 如果是 GPU 操作
        ],
        schedule=profiler.schedule(wait=100, warmup=450, active=10),  # 跳过1次，预热1次，记录3次
        on_trace_ready=profiler.tensorboard_trace_handler('./logs'),  # 保存日志
        record_shapes=True,  # 记录输入形状
        with_stack=True,     # 记录调用栈（需 PyTorch 1.8+）
    ) as p:
        for _ in range(600):
            cuda_out = cache.search_attn(layer, query_states)
            p.step()

    # 打印摘要（按 CUDA 或 CPU 时间排序）
    print(p.key_averages().table(
        sort_by="cuda_time_total" if torch.cuda.is_available() else "cpu_time_total",
        row_limit=20  # 仅显示前10个耗时最高的算子
    ))

def compare_cuda_out(
        query_states,
        cache,
        layer,
        nh_q,
        nh_k
):
    # ************************************ #
    # ************************************ #
    # #bench torch search attention

    tmp_d = cache.key_index[0].range_search(query_states, 64)
    attn_weights = tmp_d / math.sqrt(128)
    attn_weights = torch.nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32)
    attn_weights = attn_weights.to(query_states.dtype)
    # reconstruct value
    value = cache.key_index[0].reconstruct()  
    expanded_value = value.repeat_interleave(nh_q//nh_k, dim=1)  # 4 = 32/8

    naive_out = torch.matmul(attn_weights, expanded_value)

    # ************************************ #
    # ************************************ #

    cache.reorder(layer)

    cuda_out = cache.search_attn(layer, query_states)

    # 计算绝对差值
    diff = torch.abs(cuda_out - naive_out)
    # 使用 torch.topk 获取最大的100个差值及对应的索引（降序）
    top_values, top_indices = torch.topk(diff.flatten(), 100)
    print("Top 100 differences:", top_values)
    print("naive_out: ",naive_out)
    print("cuda_out: ",cuda_out)

def speedup(
        query_states,
        key_states,
        value_states,
        cache,
        layer,
        nh_q,
        nh_k,
        nk,
        bsz
):
    
    cache.reorder(layer)
    us_sdpa = []
    us_64_512 = []

    expanded_key = key_states.repeat_interleave(nh_q//nh_k, dim=1)
    expanded_value = value_states.repeat_interleave(nh_q//nh_k, dim=1)
    fn = lambda: torch.nn.functional.scaled_dot_product_attention(query_states, expanded_key, expanded_value)
    q20, median, q80 = triton.testing.do_bench(fn, warmup=100, rep=500, quantiles=[0.2, 0.5, 0.8])
    us_sdpa.append((q20, median, q80))

    fn = lambda: cache.search_attn(layer, query_states)
    q20, median, q80 = triton.testing.do_bench(fn, warmup=100, rep=500, quantiles=[0.2, 0.5, 0.8])
    us_64_512.append((q20, median, q80))

    print("**********************************")
    print(f"bsz={bsz}, seq_len={int(nk/1024)}k:")

    print(f"  - Baseline: {us_sdpa[0][1]:.2f}ms")
    print(f"  - IVFPQ: {us_64_512[0][1]:.2f}ms")
    print(f"  - Speedup ratio: {[tuple(s/i for s, i in zip(sdpa_t, ivf_t)) for sdpa_t, ivf_t in zip(us_sdpa, us_64_512)][0][1]:.2f}x")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Speedup Attention Op")
    parser.add_argument('--model-path', type=str, default='meta-llama/Llama-3.1-8B-Instruct')
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--seq_len', type=int, default=32)
    parser.add_argument('--index-dataset', type=str, default='pg19')
    args = parser.parse_args()

    model_path = args.model_path
    config = LlamaConfig.from_pretrained(model_path)
    config.bsz = args.batch_size
    # set config:
    config.bsz = args.batch_size
    if "longchat" in model_path:
        config.model_name = "longchat-v1.5-7b-32k"
    elif "Llama" in model_path:
        config.model_name = "llama-3.1-8B-Instruct"
    else :
        print("###No trained index of this model!")
    config.index_dataset = args.index_dataset
    config.nlist = 512
    config.nprobe = 64
    config.pq_m = 64
    config.pq_nbits = 8
    config.anns_budget_ratio = 0.1
    config.recent_budget_ratio = 0.1
    layer = 0

    nk = args.seq_len*1024

    # cache init
    cache = DynamicCache(config)
    bsz = cache.bsz
    nh_q = cache.n_heads
    nh_k = cache.n_kv_heads

    key_states = torch.randn((bsz, nh_k, nk, 128), dtype=torch.float16, device="cuda")
    value_states = torch.randn((bsz, nh_k, nk, 128), dtype=torch.float16, device="cuda")
    query_states = torch.randn((bsz, nh_q, 1, 128), dtype=torch.float16, device="cuda")
    recent_budget = int(nk * 0.1)

    # add tokens
    cache.update(key_states, value_states, layer)
    cache.add(key_states, value_states, layer)
    cache.free(layer)

    # execute:
    # compare_cuda_out(query_states, cache, layer, nh_q, nh_k)
    # profiling(query_states, cache, layer)
    speedup(query_states, key_states, value_states, cache, layer, nh_q, nh_k, nk, bsz)
