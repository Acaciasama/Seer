import os
import re
from pathlib import Path

import numpy as np

def partition_generator(k, b):
    total_size = 256 * k
    # 计算每份的平均大小
    average_size = total_size // b
    # 计算最后一份的大小
    last_size = total_size - (b - 1) * average_size
    
    # 生成器函数
    for i in range(b):
        if i == b - 1:
            # 如果是最后一份，则大小为 last_size
            yield last_size
        else:
            # 其他份的大小都是 average_size
            yield average_size

def read_fvecs(filename):
    with open(filename, 'rb') as f:
        vecs = []
        while True:
            data = f.read(4)
            if len(data) < 4:
                break
            d = int.from_bytes(data, 'little')
            vec = np.frombuffer(f.read(d * 4), dtype=np.float32)
            vecs.append(vec)
        return np.array(vecs)

def write_fvecs(filename, vecs, mode='ab'):
    # TODO: async write
    with open(filename, mode) as f:
        for vec in vecs:
            d = len(vec)
            f.write(np.int32(d).tobytes())
            f.write(vec.astype(np.float32).tobytes())

# async def write_fvecs_async(filename, vecs, mode='ab'):
#     async with aiofiles.open(filename, mode) as f:
#         for vec in vecs:
#             d = len(vec)
#             bytes_d = np.int32(d).tobytes()
#             bytes_vec = vec.astype(np.float32).tobytes()
#             await f.write(bytes_d)
#             await f.write(bytes_vec)

def natural_sort_key(filename):
    match = re.search(r'_(\d+)_(\d+)\.fvecs$', filename)
    if not match:
        raise ValueError(f'Invalid fvec filename: {filename}')
    layer, head = map(int, match.groups())
    return layer, head

def read_fvecs_batch(root, pattern=r'key\w+\.fvecs', pg=None):
    root = Path(root)
    files = os.listdir(root)
    files = [f for f in files if re.match(pattern, f)]
    files.sort(key=natural_sort_key)

    # print(f"Reading {len(files)} files from {root}...")
    # print(f"Files: {files}")

    vecs = []
    if pg is None:
        pg = [None] * len(files)
    # TODO: parallelize this, extremely slow if pg is not None
    for fileName, sample_size in zip(files, list(pg)):
        with open(root / fileName, 'rb') as f:
            local_vecs = []
            while True:
                data = f.read(4)
                if len(data) < 4:
                    if sample_size is not None:
                        if len(local_vecs) > sample_size:
                            # tprint(f"Downsampled {len(local_vecs)} to {sample_size}")
                            idx = np.random.choice(len(local_vecs), sample_size, replace=False)
                            vecs.extend(np.array(local_vecs)[idx])
                    else:
                        vecs.extend(local_vecs)
                    break
                d = int.from_bytes(data, 'little')
                vec = np.frombuffer(f.read(d * 4), dtype=np.float32)
                local_vecs.append(vec)
    return np.array(vecs)