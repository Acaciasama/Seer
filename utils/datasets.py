"""Dataset loading helpers shared by sampling and evaluation scripts."""
import json
from pathlib import Path
from datasets import Dataset, load_dataset


def load_text_dataset(dataset, config=None, split="test", data_path=None, cache_dir=None, trust_remote_code=False, streaming=False):
    """Load a Hub dataset or local JSON/JSONL/text file with a uniform interface."""
    if data_path is None:
        return load_dataset(dataset, config, split=split, cache_dir=cache_dir, trust_remote_code=trust_remote_code, streaming=streaming)
    path = Path(data_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {path}")
    loader = "text" if path.suffix in {".txt", ".text"} else "json"
    return load_dataset(loader, data_files={split: str(path)}, split=split, cache_dir=cache_dir, streaming=streaming)
