import os
from datasets import load_dataset
import torch
import json
from transformers import AutoConfig,AutoTokenizer, LlamaTokenizer, AutoModelForCausalLM
from model.quest_attention import enable_quest_attention_eval
from tqdm import tqdm
import numpy as np
import random
import argparse
import torch.distributed as dist
import torch.multiprocessing as mp
from collections import Counter

def parse_args(args=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default=None, choices=["llama2-7b-chat-4k", 
                                                                    "longchat-v1.5-7b-32k", 
                                                                    "xgen-7b-8k", 
                                                                    "internlm-7b-8k", 
                                                                    "chatglm2-6b", 
                                                                    "chatglm2-6b-32k", 
                                                                    "chatglm3-6b-32k", 
                                                                    "vicuna-v1.5-7b-16k",
                                                                    "Qwen2.5-7B-Instruct",
                                                                    "llama-3.1-8B-Instruct"])
    parser.add_argument("--model_path", type=str, default=None, help="local path or Hugging Face model ID")
    parser.add_argument('--e', action='store_true', help="Evaluate on LongBench-E")
    parser.add_argument('--baseline', action='store_true', help="Evaluate on baseline models")
    parser.add_argument('--torch', action='store_true', help="Evaluate on torch_ivfpq models")
    parser.add_argument('--custom', action='store_true', help="Evaluate on ivfpq models")
    parser.add_argument('--quest', action='store_true', help="Evaluation on Quest models")
    parser.add_argument("--token_budget", type=int, default=1024)
    parser.add_argument("--sparse_ratio", type=float, default=0.1)
    parser.add_argument("--chunk_size", type=int, default=16)
    parser.add_argument("--index_dataset", type=str, default=None, help="index dataset name under index/{model}/, e.g. pg19")
    parser.add_argument("--n_list", type=int, default=512)
    parser.add_argument("--nprobe", type=int, default=64)
    parser.add_argument("--pq_m", type=int, default=64)
    parser.add_argument("--pq_nbits", type=int, default=8)
    parser.add_argument("--bsz", type=int, default=1)
    parser.add_argument("--residual_index", action="store_true")
    parser.add_argument("--output_model_name", type=str, default=None, help="prediction directory name under pred/ or pred_e/")
    parser.add_argument("--all", action="store_true", help="run all LongBench datasets")
    parser.add_argument("--datasets", type=str, default=None, help="comma-separated LongBench dataset names")
    parser.add_argument("--max_samples", type=int, default=None, help="limit examples per dataset for smoke tests")
    parser.add_argument("--clear_pred", action="store_true", help="remove old jsonl files in the output directory before predicting")
    parser.add_argument("--data_dir", type=str, default=None, help="optional directory containing LongBench jsonl files")
    return parser.parse_args(args)

# This is the customized building prompt for chat models
def build_chat(tokenizer, prompt, model_name):
    if "chatglm3" in model_name:
        prompt = tokenizer.build_chat_input(prompt)
    elif "chatglm" in model_name:
        prompt = tokenizer.build_prompt(prompt)
    elif "longchat" in model_name or "vicuna" in model_name:
        from fastchat.model import get_conversation_template
        conv = get_conversation_template("vicuna")
        conv.append_message(conv.roles[0], prompt)
        conv.append_message(conv.roles[1], None)
        prompt = conv.get_prompt()
    elif "llama2" in model_name:
        prompt = f"[INST]{prompt}[/INST]"
    elif "llama-3.1" in model_name:
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": prompt},
        ]
        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
    elif "xgen" in model_name:
        header = (
            "A chat between a curious human and an artificial intelligence assistant. "
            "The assistant gives helpful, detailed, and polite answers to the human's questions.\n\n"
        )
        prompt = header + f" ### Human: {prompt}\n###"
    elif "internlm" in model_name:
        prompt = f"<|User|>:{prompt}<eoh>\n<|Bot|>:"
    elif "Qwen" in model_name:
        messages = [
            {"role": "system", "content": "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."},
            {"role": "user", "content": prompt},
        ]
        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
    return prompt

def post_process(response, model_name):
    if "xgen" in model_name:
        response = response.strip().replace("Assistant:", "")
    elif "internlm" in model_name:
        response = response.split("<eoa>")[0]
    return response

def load_longbench_data(dataset, e=False):
    data_name = f"{dataset}_e" if e else dataset
    path = os.path.join(args.data_dir, f"{data_name}.jsonl") if args.data_dir else None
    if path and os.path.exists(path):
        return [json.loads(line) for line in open(path, "r", encoding="utf-8")]
    return list(load_dataset("THUDM/LongBench", data_name, split="test", trust_remote_code=True))

def get_pred(rank, world_size, data, max_length, max_gen, prompt_format, dataset, device, model_name, model2path, out_path):
    device = torch.device(f'cuda:{rank}')
    model_path = args.model_path or model2path[model_name]
    model, tokenizer = load_model_and_tokenizer(model_path, model_name, device, dataset)
    for json_obj in tqdm(data):
        prompt = prompt_format.format(**json_obj)
        # truncate to fit max_length (we suggest truncate in the middle, since the left and right side may contain crucial instructions)
        tokenized_prompt = tokenizer(prompt, truncation=False, return_tensors="pt").input_ids[0]
        if "chatglm3" in model_name:
            tokenized_prompt = tokenizer(prompt, truncation=False, return_tensors="pt", add_special_tokens=False).input_ids[0]
        if len(tokenized_prompt) > max_length:
            half = int(max_length/2)
            prompt = tokenizer.decode(tokenized_prompt[:half], skip_special_tokens=True)+tokenizer.decode(tokenized_prompt[-half:], skip_special_tokens=True)
        if dataset not in ["trec", "triviaqa", "samsum", "lsht", "lcc", "repobench-p"]: # chat models are better off without build prompts on these tasks
            prompt = build_chat(tokenizer, prompt, model_name)
        if "chatglm3" in model_name:
            if dataset in ["trec", "triviaqa", "samsum", "lsht", "lcc", "repobench-p"]:
                input = tokenizer(prompt, truncation=False, return_tensors="pt").to(device)
            else:
                input = prompt.to(device)
        else:
            input = tokenizer(prompt, truncation=False, return_tensors="pt").to(device)
        context_length = input.input_ids.shape[-1]
        #print(f"current context length is {context_length}")
        if dataset == "samsum": # prevent illegal output on samsum (model endlessly repeat "\nDialogue"), might be a prompting issue
            output = model.generate(
                **input,
                max_new_tokens=max_gen,
                num_beams=1,
                do_sample=False,
                temperature=1.0,
                min_length=context_length+1,
                pad_token_id = tokenizer.eos_token_id,
                eos_token_id=[tokenizer.eos_token_id, tokenizer.encode("\n", add_special_tokens=False)[-1]],
                #cache_implementation="offloaded"
            )[0]
        else:
            output = model.generate(
                **input,
                max_new_tokens=max_gen,
                num_beams=1,
                do_sample=False,
                temperature=1.0,
                pad_token_id = tokenizer.eos_token_id,
                #cache_implementation="offloaded"
            )[0]
        pred = tokenizer.decode(output[context_length:], skip_special_tokens=True)
        pred = post_process(pred, model_name)
        with open(out_path, "a", encoding="utf-8") as f:
            json.dump({"pred": pred, "answers": json_obj["answers"], "all_classes": json_obj["all_classes"], "length": json_obj["length"]}, f, ensure_ascii=False)
            f.write('\n')
    #dist.destroy_process_group()

def seed_everything(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.cuda.manual_seed_all(seed)

def load_model_and_tokenizer(path, model_name, device, dataset):
    config = AutoConfig.from_pretrained(path, trust_remote_code=True)
    config.dataset = dataset
    config.index_dataset = args.index_dataset or dataset
    index_name = f"IVF{args.n_list}PQ{args.pq_m}_{args.pq_nbits}"
    if args.residual_index:
        index_name = f"{index_name}_residual"
    config.index_name = index_name
    config.model_name = model_name
    config.nlist = args.n_list
    config.nprobe = args.nprobe
    config.pq_m = args.pq_m
    config.pq_nbits = args.pq_nbits
    config.bsz = args.bsz
    if "chatglm" in model_name or "internlm" in model_name or "xgen" in model_name:
        tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(path, config=config, trust_remote_code=True, torch_dtype=torch.float16).to(device)
    elif "llama" in model_name:
        #replace_llama_attn_with_flash_attn()
        if args.baseline:
            from model.modeling_llama import LlamaForCausalLM
        elif args.torch:
            from model.torch_ivfpq_llama import LlamaForCausalLM
        elif args.custom:
            from model.ivfpq_llama import LlamaForCausalLM
        elif args.quest:
            from model.modeling_llama import LlamaForCausalLM
        model = LlamaForCausalLM.from_pretrained(path, config=config, trust_remote_code=True, torch_dtype=torch.float16, attn_implementation="sdpa").to(device)
        if args.quest:
            enable_quest_attention_eval(model, args)
        tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    elif "longchat" in model_name or "vicuna" in model_name:
        if args.baseline:
            from model.modeling_llama import LlamaForCausalLM
        elif args.torch:
            from model.torch_ivfpq_llama import LlamaForCausalLM
        elif args.custom:
            from model.ivfpq_llama import LlamaForCausalLM
        elif args.quest:
            from model.modeling_llama import LlamaForCausalLM
        model = LlamaForCausalLM.from_pretrained(path, config=config, trust_remote_code=True, torch_dtype=torch.float16, attn_implementation="sdpa").to(device)
        if args.quest:
            enable_quest_attention_eval(model, args)
        tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True, use_fast=False)
    elif "Qwen" in model_name:
        if args.baseline:
            from model.modeling_qwen2 import Qwen2ForCausalLM
        else:
            from model.torch_ivfpq_qwen2 import Qwen2ForCausalLM
        model = Qwen2ForCausalLM.from_pretrained(path, config=config, trust_remote_code=True, torch_dtype=torch.float16, attn_implementation="sdpa").to(device)
        tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True, use_fast=False)
    model = model.eval()
    return model, tokenizer

if __name__ == '__main__':
    seed_everything(42)
    args = parse_args()
    world_size = torch.cuda.device_count()
    mp.set_start_method('spawn', force=True)

    model2path = json.load(open("longbench/config/model2path.json", "r"))
    model2maxlen = json.load(open("longbench/config/model2maxlen.json", "r"))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model_name = args.model
    # define your model
    max_length = model2maxlen[model_name]
    # longbench_datasets = ["narrativeqa", "qasper", "multifieldqa_en", "multifieldqa_zh", "hotpotqa", "2wikimqa", "musique",
    #                       "dureader", "gov_report", "qmsum", "multi_news", "vcsum", "trec", "triviaqa", "samsum", "lsht",
    #                       "passage_count", "passage_retrieval_en", "passage_retrieval_zh", "lcc", "repobench-p"]
    longbench_datasets = ["narrativeqa", "qasper", "multifieldqa_en", "hotpotqa", "musique",
                          "dureader", "gov_report", "qmsum", "multi_news", "vcsum", "trec", "triviaqa", "samsum",
                          "passage_count", "passage_retrieval_en", "lcc", "repobench-p"]
    # longbench_datasets = ["trec", "triviaqa", "samsum",
    #                       "passage_count", "passage_retrieval_en", "lcc", "repobench-p"]
    # longbench_e_datasets = ["qasper", "multifieldqa_en", "hotpotqa", "2wikimqa", "gov_report", "multi_news",
    #                         "trec", "triviaqa", "samsum", "passage_count", "passage_retrieval_en", "lcc", "repobench-p"]
    if args.datasets:
        datasets = [dataset.strip() for dataset in args.datasets.split(",") if dataset.strip()]
    elif args.e:
        datasets = longbench_e_datasets
    elif args.all:
        datasets = longbench_datasets
    else:
        datasets = ["qasper", "hotpotqa"]

    output_model_name = args.output_model_name or model_name
    # we design specific prompt format and max generation length for each task, feel free to modify them to optimize model output
    dataset2prompt = json.load(open("longbench/config/dataset2prompt.json", "r"))
    dataset2maxlen = json.load(open("longbench/config/dataset2maxlen.json", "r"))
    # predict on each dataset
    if not os.path.exists("pred"):
        os.makedirs("pred")
    if not os.path.exists("pred_e"):
        os.makedirs("pred_e")
    for dataset in datasets:
        if args.e:
            #data = load_dataset('THUDM/LongBench', f"{dataset}_e", split='test')
            data = load_longbench_data(dataset, e=True)
            if not os.path.exists(f"pred_e/{output_model_name}"):
                os.makedirs(f"pred_e/{output_model_name}")
            out_path = f"pred_e/{output_model_name}/{dataset}.jsonl"
        else:
            #data = load_dataset('THUDM/LongBench', dataset, split='test')
            data = load_longbench_data(dataset, e=False)
            if not os.path.exists(f"pred/{output_model_name}"):
                os.makedirs(f"pred/{output_model_name}")
            out_path = f"pred/{output_model_name}/{dataset}.jsonl"
        if args.clear_pred and os.path.exists(out_path):
            os.remove(out_path)
        prompt_format = dataset2prompt[dataset]
        max_gen = dataset2maxlen[dataset]
        data_all = [data_sample for data_sample in data]
        if args.max_samples is not None:
            data_all = data_all[: args.max_samples]
        data_subsets = [data_all[i::world_size] for i in range(world_size)]
        #processes = []
        #for rank in range(world_size):
        #    p = mp.Process(target=get_pred, args=(rank, world_size, data_subsets[rank], max_length, \
        #                max_gen, prompt_format, dataset, device, model_name, model2path, out_path))
        #    p.start()
        #    processes.append(p)
        #for p in processes:
        #    p.join()
        
        #use cuda:0
        get_pred(0, world_size, data_subsets[0], max_length, max_gen, prompt_format, dataset, device, model_name, model2path, out_path)
