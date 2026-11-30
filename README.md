# Seer: Efficient KV Cache Management for LLM Acceleration via Mitigating Semantic Search Inefficiency

This repository is the official implementation of  EMNLP 2026 main conference paper, **Seer: Efficient KV Cache Management for LLM Acceleration via Mitigating Semantic Search Inefficiency**.

## Citation

If you find Seer useful in your research, please cite our paper.

```bibtex
@inproceedings{hu-etal-2026-seer,
  title     = {{Seer}: Efficient {KV} Cache Management for {LLM} Acceleration via Mitigating Semantic Search Inefficiency},
  author    = {Hu, Yiwei and Liu, Fangxin and Liang, Yue and Wang, Xuan and
               Li, Cheng and Li, Gezi and Jiang, Li and Guan, Haibing},
  booktitle = {Proceedings of the 2026 Conference on Empirical Methods in Natural Language Processing},
  year      = {2026},
  pages     = {42117--42130},
  publisher = {Association for Computational Linguistics},
  url       = {https://aclanthology.org/2026.emnlp-main.1852/}
}
```

## Installation

The code has been tested on NVIDIA A100 and A40 GPUs.

```bash
conda create -n seer python=3.10 -y
conda activate seer
conda install -c nvidia cuda-toolkit=12.4 -y
conda install -c conda-forge gxx_linux-64=12 -y
pip install -r requirements.txt
```

Build the CUDA operators. Use `8.0` for A100 or `8.6` for A40.

```bash
TORCH_CUDA_ARCH_LIST=8.0 pip install --no-build-isolation ./bindings
```

## LongBench Accuracy

The following commands use `meta-llama/Llama-3.1-8B-Instruct`. The model and LongBench data are downloaded from Hugging Face.

### Universal index

Sample KV vectors from LongBench:

```bash
python -m utils.sample_index_longbench_universal \
  --model llama-3.1-8B-Instruct \
  --dataset_name longbench_universal \
  --use_hf \
  --max_samples_per_dataset 64 \
  --sample_budget 256
```

Train the universal IVF-PQ index:

```bash
python -m utils.train_universal_index \
  --model llama-3.1-8B-Instruct \
  --dataset_name longbench_universal \
  --n_list 512 --m 64 --n_bits 8
```

Run LongBench prediction and evaluation:

```bash
python -m longbench.ivfpq_pred \
  --model llama-3.1-8B-Instruct \
  --torch --index_dataset longbench_universal \
  --n_list 512 --pq_m 64 --pq_nbits 8 --nprobe 64 \
  --bsz 1 --output_model_name llama-3.1-8B-Instruct_universal_index \
  --clear_pred --all

python -m longbench.eval \
  --model llama-3.1-8B-Instruct_universal_index --torch
```

### PG19 index

Sample KV vectors from PG19:

```bash
python -m utils.sample_index_pg19 \
  --model llama-3.1-8B-Instruct \
  --dataset_name pg19 \
  --max_samples 32 --sample_budget 256
```

Train the PG19 IVF-PQ index:

```bash
python -m utils.train_universal_index \
  --model llama-3.1-8B-Instruct \
  --dataset_name pg19 \
  --n_list 512 --m 64 --n_bits 8
```

Run LongBench prediction and evaluation:

```bash
./run_longbench_pg19_index.sh
```

## Performance

Operator-level benchmark:

```bash
python speedup_attention_op.py \
  --model-path meta-llama/Llama-3.1-8B-Instruct \
  --batch-size 4 --seq_len 32 --index-dataset pg19
```

End-to-end benchmark:

```bash
python speedup_e2e.py \
  --model-path meta-llama/Llama-3.1-8B-Instruct \
  --batch-size 1 --seq_len 32 --index-dataset pg19
```
