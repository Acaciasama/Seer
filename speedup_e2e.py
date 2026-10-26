
import torch
import time
from transformers import AutoTokenizer, AutoModelForCausalLM
from model.ivfpq_llama import LlamaForCausalLM
from transformers import AutoConfig
# from model.modeling_llama import LlamaForCausalLM
from torch import profiler
import argparse

def seed_everything(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.cuda.manual_seed_all(seed)
seed_everything(42)

def ivfpq_e2e(
        input_ids,
        attention_mask,
        model,
        bsz,
        input_len,
        num_new_tokens=100
):
    # ========= Prefill 阶段 =========
    with torch.no_grad():
        torch.cuda.synchronize()
        t0 = time.time()

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=True
        )
        past_key_values = outputs.past_key_values

        torch.cuda.synchronize()
        t1 = time.time()
        del outputs


    print(f"Prefill time for bsz {bsz}, {input_len//1024}K tokens: {t1 - t0:.2f} seconds")

    # ========= Decode 阶段 =========
    generated = input_ids[:, -1:]  # 只取最后一个 token 作为解码起点
    all_decoded = []

    latencies = []

    for _ in range(num_new_tokens):
        with torch.no_grad():
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            
            output = model(
                input_ids=generated,
                use_cache=True,
                past_key_values=past_key_values
            )

            end.record()
            torch.cuda.synchronize()
            elapsed_time = start.elapsed_time(end)
            latencies.append(elapsed_time)  # 存储每次的延迟时间

            next_token_logits = output.logits[:, -1, :]
            next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)
            all_decoded.append(next_token)

            # 更新缓存和输入
            past_key_values = output.past_key_values
            generated = next_token

    # 计算并打印平均延迟和中位数延迟
    if latencies:
        # print(sorted(latencies))
        # avg_latency = sum(latencies) / len(latencies)
        median_latency = sorted(latencies)[len(latencies) // 2]
        # print(f"\nAverage decoding latency: {avg_latency:.2f} ms")
        print(f"Median decoding latency: {median_latency:.2f} ms")
        # print(f"Total decoding time: {sum(latencies):.2f} ms for {len(latencies)} tokens")

    # 可选：输出生成文本
    final_output_ids = torch.cat([input_ids, *all_decoded], dim=-1)
    # print(final_output_ids)
    # print(tokenizer.decode(final_output_ids[0][-num_new_tokens:], skip_special_tokens=False))

    return median_latency

def baseline_e2e(
        input_ids,
        attention_mask,
        model_name,
        bsz,
        input_len,
        num_new_tokens=100
):
    # ******************************
    #           baseline
    # ******************************
    from model.modeling_llama import LlamaForCausalLM
    model = LlamaForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        device_map="auto"
    )

    # ========= Prefill 阶段 =========
    with torch.no_grad():
        torch.cuda.synchronize()
        t0 = time.time()

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=True
        )
        past_key_values = outputs.past_key_values

        torch.cuda.synchronize()
        t1 = time.time()
        del outputs

    print(f"Prefill time for bsz {bsz}, {input_len//1024}K tokens: {t1 - t0:.2f} seconds")

    # ========= Decode 阶段 =========
    generated = input_ids[:, -1:]  # 只取最后一个 token 作为解码起点
    all_decoded = []

    # 用于存储每次解码的延迟时间
    latencies = []

    for _ in range(num_new_tokens):
        with torch.no_grad():
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            
            output = model(
                input_ids=generated,
                use_cache=True,
                past_key_values=past_key_values
            )

            end.record()
            torch.cuda.synchronize()
            elapsed_time = start.elapsed_time(end)
            latencies.append(elapsed_time)  # 存储每次的延迟时间

            next_token_logits = output.logits[:, -1, :]
            next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)
            all_decoded.append(next_token)

            # 更新缓存和输入
            past_key_values = output.past_key_values
            generated = next_token

    # 计算并打印平均延迟和中位数延迟
    if latencies:
        # print(sorted(latencies))
        # avg_latency = sum(latencies) / len(latencies)
        median_latency = sorted(latencies)[len(latencies) // 2]
        # print(f"\nSDPA Average decoding latency: {avg_latency:.2f} ms")
        print(f"SDPA Median decoding latency: {median_latency:.2f} ms")
        # print(f"SDPA Total decoding time: {sum(latencies):.2f} ms for {len(latencies)} tokens")

    # 可选：输出生成文本
    final_output_ids = torch.cat([input_ids, *all_decoded], dim=-1)
    # print(final_output_ids)
    # print(tokenizer.decode(final_output_ids[0][-num_new_tokens:], skip_special_tokens=False))

    return median_latency


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Speedup Attention Op")
    parser.add_argument('--model-path', type=str, default='meta-llama/Llama-3.1-8B-Instruct')
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--seq_len', type=int, default=32)
    parser.add_argument('--index-dataset', type=str, default='pg19')
    args = parser.parse_args()

    # 构造input_len 和 batch size的输入:
    input_len = args.seq_len * 1024 
    bsz = args.batch_size
    print("**********************************")
    print(f"bsz={bsz}, seq_len={int(args.seq_len)}k:")
    
    # 模型（建议换成支持长上下文的，如 togethercomputer/llama-2-7b-32k）
    model_name = args.model_path

    # set config:
    config = AutoConfig.from_pretrained(model_name)
    config.bsz = args.batch_size
    if "longchat" in model_name:
        config.model_name = "longchat-v1.5-7b-32k"
    elif "Llama" in model_name:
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
    
    # 加载 tokenizer 和模型
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    model = LlamaForCausalLM.from_pretrained(
        model_name,
        config=config,
        torch_dtype=torch.float16,
        device_map="auto"
    )

    model.eval()

    vocab_size = tokenizer.vocab_size

    # 一般不选前几个特殊 token（0, 1, 2）—— BOS, EOS, UNK
    special_token_ids = set(tokenizer.all_special_ids)
    valid_token_range = list(set(range(vocab_size)) - special_token_ids)

    # 转成 tensor
    valid_token_tensor = torch.tensor(valid_token_range, device=model.device)

    # 随机采样 token id
    rand_idx = torch.randint(0, len(valid_token_range), (bsz, input_len), device=model.device)
    input_ids = valid_token_tensor[rand_idx]

    del valid_token_tensor

    # attention_mask
    attention_mask = torch.ones_like(input_ids)

    # ******************************
    #           ivfpq
    # ******************************
    # ivfpq_latency = 1
    ivfpq_latency = ivfpq_e2e(input_ids, attention_mask, model, bsz, input_len, num_new_tokens=100)

    del model
    torch.cuda.empty_cache()

    # ******************************
    #           baseline
    # ******************************
    baseline_latency = baseline_e2e(input_ids, attention_mask, model_name, bsz, input_len, num_new_tokens=100)

    # 计算加速比
    speedup_ratio = baseline_latency / ivfpq_latency
    print(f"  - Baseline decoding latency: {baseline_latency:.2f} ms")
    print(f"  - IVFPQ decoding latency: {ivfpq_latency:.2f} ms")
    print(f"  - Speedup ratio: {speedup_ratio:.2f}x")


