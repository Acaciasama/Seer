"""Backward-compatible PG19 entry point for the universal index trainer."""
from utils.train_universal_index import parse_args, seed_everything, train
from transformers import AutoConfig
import json

if __name__ == "__main__":
    seed_everything(42)
    args = parse_args()
    paths = json.load(open("longbench/config/model2path.json"))
    path = args.model_path or paths[args.model]
    train(args.model, args, AutoConfig.from_pretrained(path, trust_remote_code=True))
