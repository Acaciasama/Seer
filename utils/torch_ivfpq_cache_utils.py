from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
import faiss
import faiss.contrib.torch_utils
from faiss.contrib.inspect_tools import get_invlist

from transformers.configuration_utils import PretrainedConfig
from transformers.models.llama.configuration_llama import LlamaConfig
from transformers.utils import logging

import numpy as np

try:
    from kernel.functions import compute_k_idx_optimized, dynamic_sparse_attention, causal_attention_kernel
except ModuleNotFoundError:
    compute_k_idx_optimized = None
    dynamic_sparse_attention = None
    causal_attention_kernel = None
import math
import triton

logger = logging.get_logger(__name__)


@dataclass
class Cache:
    """
    Base, abstract class for all caches. The actual data structure is specific to each subclass.
    """

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: Optional[Dict[str, Any]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Updates the cache with the new `key_states` and `value_states` for the layer `layer_idx`.

        Parameters:
            key_states (`torch.Tensor`):
                The new key states to cache.
            value_states (`torch.Tensor`):
                The new value states to cache.
            layer_idx (`int`):
                The index of the layer to cache the states for.
            cache_kwargs (`Dict[str, Any]`, `optional`):
                Additional arguments for the cache subclass. These are specific to each subclass and allow new types of
                cache to be created.

        Return:
            A tuple containing the updated key and value states.
        """
        raise NotImplementedError("Make sure to implement `update` in a subclass.")

    def get_seq_length(self, layer_idx: Optional[int] = 0) -> int:
        """Returns the sequence length of the cached states. A layer index can be optionally passed."""
        # TODO: deprecate this function in favor of `cache_position`
        raise NotImplementedError("Make sure to implement `get_seq_length` in a subclass.")

    def get_max_length(self) -> Optional[int]:
        """Returns the maximum sequence length of the cached states, if there is any."""
        raise NotImplementedError("Make sure to implement `get_max_length` in a subclass.")

    def get_usable_length(self, new_seq_length: int, layer_idx: Optional[int] = 0) -> int:
        """Given the sequence length of the new inputs, returns the usable length of the cache."""
        # Cache without size limit -> all cache is usable
        # Cache with size limit -> if the length cache plus the length of the new inputs is larger the maximum cache
        #   length, we will need to evict part of the cache (and thus not all cache is usable)
        max_length = self.get_max_length()
        previous_seq_length = self.get_seq_length(layer_idx)
        if max_length is not None and previous_seq_length + new_seq_length > max_length:
            return max_length - new_seq_length
        return previous_seq_length

    def reorder_cache(self, beam_idx: torch.LongTensor):
        """Reorders the cache for beam search, given the selected beam indices."""
        for layer_idx in range(len(self.key_cache)):
            device = self.key_cache[layer_idx].device
            self.key_cache[layer_idx] = self.key_cache[layer_idx].index_select(0, beam_idx.to(device))
            device = self.value_cache[layer_idx].device
            self.value_cache[layer_idx] = self.value_cache[layer_idx].index_select(0, beam_idx.to(device))

    @property
    def seen_tokens(self):
        logger.warning_once(
            "The `seen_tokens` attribute is deprecated and will be removed in v4.41. Use the `cache_position` "
            "model input instead."
        )
        if hasattr(self, "_seen_tokens"):
            return self._seen_tokens
        else:
            return None
        
class Index:
    """
    IVF-PQ index for past key values

    It store  IVF-PQ index for each layer
    Index has l1_cent, l2_cent, ids, codes
    """
    def __init__(self, config: LlamaConfig, layer: int) -> None:
        self.l1_cent: torch.Tensor = None
        self.l2_cent: torch.Tensor = None
        self.value_cent: torch.Tensor = None
        self.key_ids: torch.Tensor = None
        self.key_codes: torch.Tensor = None
        self.value_codes: torch.Tensor = None
        self.cent_bin: torch.Tensor = None # count key num in each centroid

        self.key_position_ids: torch.Tensor = None #IVF
        self.ivf_start: torch.Tensor = None
        self.ivf_len: torch.Tensor = None

        self.Csqr: torch.Tensor = None

        self.n_list, self.m, self.n_bits = config.nlist, config.pq_m, config.pq_nbits
        self.dim = config.hidden_size // config.num_attention_heads
        self.n_heads = config.num_attention_heads
        self.n_kv_heads = config.num_key_value_heads
        model_name = config.model_name
        index_dataset = getattr(config, "index_dataset", getattr(config, "dataset", "few-shotLearning"))
        index_name = getattr(config, "index_name", f"IVF{self.n_list}PQ{self.m}_{self.n_bits}")
        device = "cuda:0"

        #init l1 and l2 cent
        for head in range(self.n_kv_heads):
            index_path = f"index/{model_name}/{index_dataset}/{index_name}/key_{layer}_{head}.index"
            value_index_path = f"index/{model_name}/{index_dataset}/{index_name}/value_{layer}_{head}.index"
            faiss_index = faiss.read_index(index_path)
            value_faiss_index = faiss.read_index(value_index_path)

            #l1,, l2 centroid
            l1_cent_h = faiss_index.quantizer.reconstruct_n().unsqueeze(0).to(torch.float16).to(device)
            l2_cent_h = torch.Tensor(faiss.vector_to_array(faiss_index.pq.centroids)).view(self.m, 2**self.n_bits, -1).unsqueeze(0).to(torch.float16).to(device)
            value_cent_h = torch.Tensor(faiss.vector_to_array(value_faiss_index.pq.centroids)).view(self.m, 2**self.n_bits, -1).unsqueeze(0).to(torch.float16).to(device)
            if self.l1_cent is not None:
                self.l1_cent = torch.cat((self.l1_cent, l1_cent_h), dim=0)
                self.l2_cent = torch.cat((self.l2_cent, l2_cent_h), dim=0)
                self.value_cent = torch.cat((self.value_cent, value_cent_h), dim=0)
            else:
                self.l1_cent = l1_cent_h
                self.l2_cent = l2_cent_h
                self.value_cent = value_cent_h
        
        #init csqr
        self.Csqr = torch.sum(self.l2_cent ** 2, axis=-1, keepdim=True).transpose(-1, -2)
        self.value_Csqr = torch.sum(self.value_cent ** 2, axis=-1, keepdim=True).transpose(-1, -2)

    # @torch.compile
    def add(self, key: torch.Tensor, value: torch.Tensor) -> None:
        """
        Add key states to the index

        key states size [bsz, n_kv_heads, seq_length, dim]
        only support batch size == 1
        """

        key = key.squeeze(0).to(self.l1_cent.dtype)
        distances = torch.cdist(key, self.l1_cent)  # (num_heads, nb, nlist)
        nearest_centroids = torch.argmin(distances, dim=2)  # (num_heads, nb)
        if self.key_ids is not None:
            self.key_ids = torch.cat((self.key_ids, nearest_centroids), dim=1)
        else:
            self.key_ids = nearest_centroids
        del distances

        # cent count
        src=torch.ones_like(self.key_ids, dtype=key.dtype)
        self.cent_bin = torch.zeros((self.n_kv_heads, self.n_list), dtype=key.dtype, device=key.device) 
        self.cent_bin.scatter_add_(dim=-1, index=self.key_ids, src=src)
        del src
        
        #residual codes
        # nearest_centroid_vectors = self.l1_cent.gather(
        #     1, nearest_centroids.unsqueeze(-1).expand(-1, -1, self.dim))  # (num_heads, nb, d)
        # residuals = key - nearest_centroid_vectors  # (num_heads, nb, d)
        residuals = key

        #sa_encode
        residuals = residuals.reshape(self.n_kv_heads, -1, self.m, self.dim // self.m).permute(0, 2, 1, 3)  # (num_heads, M, n, subvector_dim)
        # 预转置码本避免重复计算
        l2_cent_t = self.l2_cent.permute(0, 1, 3, 2)  # (num_heads, M, subvector_dim, k)

        # 分块参数配置
        chunk_size = 4 * 1024  # 根据显存容量调整，典型值 128-512
        n_chunks = (residuals.size(2) + chunk_size - 1) // chunk_size  # 总块数

        codes = []
        for i in range(n_chunks):
            # 1. 分块提取数据
            start = i * chunk_size
            end = min((i+1)*chunk_size, residuals.size(2))
            residual_chunk = residuals[:, :, start:end, :]  # (num_heads, M, chunk, d)
            
            # 2. 逐块计算距离
            with torch.no_grad():  # 禁用梯度计算
                XCT_chunk = torch.matmul(residual_chunk, l2_cent_t)  # (num_heads, M, chunk, k)
                D_chunk = self.Csqr - 2 * XCT_chunk  # 等价计算，省去Xsqr
                
                # 3. 立即进行编码并释放中间变量
                codes_chunk = torch.argmin(D_chunk, dim=-1)  # (num_heads, M, chunk)
                codes.append(codes_chunk)
            
            # 4. 及时释放chunk相关中间变量
            del residual_chunk, XCT_chunk, D_chunk, codes_chunk

        # 5. 合并结果并转换类型
        codes = torch.cat(codes, dim=2)  # (num_heads, M, n)

        # Xsqr = torch.sum(residuals ** 2, dim=-1, keepdim=True)  # (num_heads, M, n, 1)
        # XCT = torch.matmul(residuals, self.l2_cent.permute(0, 1, 3, 2))  # (num_heads, M, n, k)
        
        # D = Xsqr + self.Csqr - 2 * XCT  # (num_heads, M, n, k)

        # codes = torch.argmin(D, dim=-1)  # (num_heads, M, n)
        # del Xsqr, XCT, D
        if self.key_codes is not None:
            self.key_codes = torch.cat((self.key_codes, codes), dim=1)
        else:
            self.key_codes = codes.permute(0, 2, 1)
        del codes
        
        #repeat the same operator 
        value = value.squeeze(0).to(self.value_cent.dtype).reshape(self.n_kv_heads, -1, self.m, self.dim // self.m).permute(0, 2, 1, 3) # (num_heads, M, n, subvector_dim)
        # 预转置码本避免重复计算
        value_cent_t = self.value_cent.permute(0, 1, 3, 2)  # (num_heads, M, subvector_dim, k)

        n_chunks = (value.size(2) + chunk_size - 1) // chunk_size  # 总块数

        value_codes = []
        for i in range(n_chunks):
            # 1. 分块提取数据
            start = i * chunk_size
            end = min((i+1)*chunk_size, value.size(2))
            value_chunk = value[:, :, start:end, :]  # (num_heads, M, chunk, d)
            
            # 2. 逐块计算距离
            with torch.no_grad():  # 禁用梯度计算
                XCT_chunk = torch.matmul(value_chunk, value_cent_t)  # (num_heads, M, chunk, k)
                D_chunk = self.value_Csqr - 2 * XCT_chunk  # 等价计算，省去Xsqr
                
                # 3. 立即进行编码并释放中间变量
                codes_chunk = torch.argmin(D_chunk, dim=-1)  # (num_heads, M, chunk)
                value_codes.append(codes_chunk)
            
            # 4. 及时释放chunk相关中间变量
            del value_chunk, XCT_chunk, D_chunk, codes_chunk

        # 5. 合并结果并转换类型
        value_codes = torch.cat(value_codes, dim=2)  # (num_heads, M, n)

        # Xsqr = torch.sum(residuals ** 2, dim=-1, keepdim=True)  # (num_heads, M, n, 1)
        # XCT = torch.matmul(residuals, self.l2_cent.permute(0, 1, 3, 2))  # (num_heads, M, n, k)
        
        # D = Xsqr + self.Csqr - 2 * XCT  # (num_heads, M, n, k)

        # codes = torch.argmin(D, dim=-1)  # (num_heads, M, n)
        # del Xsqr, XCT, D
        if self.value_codes is not None:
            self.value_codes = torch.cat((self.value_codes, value_codes), dim=1)
        else:
            self.value_codes = value_codes.permute(0, 2, 1)
    
    def reconstruct(self) -> torch.Tensor:
        index = self.value_codes.unsqueeze(-1).expand(-1, -1, -1, 2)
        src = self.value_cent.transpose(1, 2)
        q_value = torch.gather(src, 1, index).reshape(index.size(0), index.size(1), -1)

        return q_value.unsqueeze_(0)

    def reorder(self) -> None:
        """
        Reorder ids and codes
        """

        self.key_position_ids = torch.empty_like(self.key_ids)

        # sort key
        self.key_ids, self.key_position_ids = torch.sort(self.key_ids, dim=1)

        # sort key codes
        self.key_codes = torch.gather(self.key_codes, dim=1, 
                                        index=self.key_position_ids.unsqueeze(-1).expand(-1, -1, self.key_codes.shape[-1]))
        self.value_codes = torch.gather(self.value_codes, dim=1, 
                                        index=self.key_position_ids.unsqueeze(-1).expand(-1, -1, self.value_codes.shape[-1]))

        # get ivf_start and ivf_len
        self.ivf_start = torch.ones((self.n_kv_heads, self.n_list), dtype=torch.int64, device=self.key_codes.device)
        self.ivf_len = torch.zeros_like(self.ivf_start)

        for h in range(self.n_kv_heads):
            indices, length = torch.unique_consecutive(self.key_ids[h], return_counts=True)
            self.ivf_len[h].scatter_(dim=0, index=indices, src=length)
            self.ivf_start[h] = torch.cumsum(torch.cat((torch.tensor([0], device=self.ivf_len.device), self.ivf_len[h])), dim=0)[: self.n_list]

    # @torch.compile
    def flat_search(self, query: torch.Tensor, layer_idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        use querys search keys
        query [bsz, n_kv_heads, seq_len, dim]
        return D, I
        """

        #compute ad_lut
        num_group = self.n_heads // self.n_kv_heads
        query_grouped = query.view(query.shape[0], self.n_kv_heads, num_group, query.shape[-1])
        query_divided = query_grouped.view(self.n_kv_heads, num_group, self.m, self.dim // self.m)
        ad_lut = torch.einsum("hqik,hijk->hqji", [query_divided, self.l2_cent])

        #l1 search
        d_l1_cent = torch.einsum("bhqk,hjk->hqj",[query_grouped, self.l1_cent])

        #flat search
        d_l1_index = self.key_ids.unsqueeze(1).expand(-1, query_grouped.shape[-2], -1)
        d_l1 = torch.gather(d_l1_cent, -1, d_l1_index)

        #l2 search
        d_l2_index = self.key_codes.unsqueeze(1).expand(-1, query_grouped.shape[-2], -1, -1)
        d_l2 = torch.gather(ad_lut, -2, d_l2_index)
        d_l2 = torch.sum(d_l2, dim=-1, keepdim=False)

        

        #get MIPS(flat)
        d = d_l1 + d_l2 # (num_heads, seq_len, n_key)

        #viz
        d_cent_viz = d_l1_cent[:, :, :128]
        self.cent_dist_viz(d_cent_viz, layer_idx)

        budget = int(d.size(-2) * 0.1)
        D, I = torch.topk(d, budget, dim=-1, largest=True, sorted=True)

        d_flat = torch.zeros_like(d)
        d_flat.scatter_(-1, I, D)

        # reshape
        d_flat = d_flat.view(query.shape[0], query.shape[1], query.shape[2], -1)

        return d_flat
    
    # @torch.compile
    def range_search(self, query: torch.Tensor, nprobe: int) -> torch.Tensor:
        """
        use querys search keys
        query [bsz, n_kv_heads, seq_len, dim]
        return D, I
        """
        # start_event = torch.cuda.Event(enable_timing=True)
        # end_event = torch.cuda.Event(enable_timing=True)

        # start_event.record()

        #compute ad_lut
        num_group = self.n_heads // self.n_kv_heads
        query_grouped = query.view(query.shape[0], self.n_kv_heads, num_group, query.shape[-1])
        query_divided = query_grouped.view(self.n_kv_heads, num_group, self.m, self.dim // self.m)

        ad_lut = torch.einsum("hqik,hijk->hqji", [query_divided, self.l2_cent])

        # end_event.record()
        # torch.cuda.synchronize()
        #print(f'ad_lut time: {start_event.elapsed_time(end_event)}')

        # start_event.record()

        #l1 search
        d_l1_cent = torch.einsum("bhqk,hjk->hqj",[query_grouped, self.l1_cent])

        #mask empty centroid
        mask_empty = self.cent_bin == 0.0
        mask_empty = mask_empty.unsqueeze(1).expand(-1, d_l1_cent.size(1), -1)
        d_l1_cent = d_l1_cent.masked_fill(mask_empty, torch.finfo(d_l1_cent.dtype).min)

        #search range
        nprobe = nprobe
        _, l1_cent_range = torch.topk(d_l1_cent, nprobe, dim=-1, largest=True, sorted=True)

        #mask not select centroid
        mask_select = torch.zeros_like(d_l1_cent, dtype=torch.bool, device=d_l1_cent.device)
        mask_select.scatter_(dim=-1, index=l1_cent_range, value=True)
        d_l1_cent.masked_fill_(~mask_select, torch.finfo(d_l1_cent.dtype).min)

        #gather and mask d_l1
        d_l1_index = self.key_ids.unsqueeze(1).expand(-1, query_grouped.shape[-2], -1)
        d_l1 = torch.gather(d_l1_cent, -1, d_l1_index)
        mask_range = d_l1 == torch.finfo(d_l1.dtype).min

        # start_event.record()

        #l2 search
        
        #different heads have different budget
        #so cant write as a tensor
        #need to design cuda code
        d_l2 = torch.full_like(d_l1, torch.finfo(d_l1.dtype).min)
        d_l2_index = self.key_codes.unsqueeze(1).expand(-1, query_grouped.shape[-2], -1, -1)
        #debug
        # d_l2_full = torch.gather(ad_lut, -2, d_l2_index)
        # d_l2_full = torch.sum(d_l2_full, dim=-1, keepdim=False)
        
        for h in range(self.n_kv_heads):
            for s in range(query_grouped.shape[-2]):
                select_range_l2 = ~mask_range[h][s]
                s_index = d_l2_index[h][s][select_range_l2, :]

                s_d_l2 = torch.gather(ad_lut[h][s], -2, s_index)
                s_d_l2 = torch.sum(s_d_l2, dim=-1, keepdim=False)

                #print(f"head{h} sparsity ratio: {s_index.shape[0] / d_l2_index.shape[2]}")

                d_l2[h, s, select_range_l2] = s_d_l2

        #get MIPS(flat)
        # d = d_l1 + d_l2 # (num_heads, seq_len, n_key)
        d = d_l2 # by_residual = False

        #viz
        #self.dist_viz(d_l1, d_l2)

        #reshape
        d = d.view(query.shape[0], query.shape[1], query.shape[2], -1)

        return d
    
    # @torch.compile
    def topk_search(self, query: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        use querys search keys
        query [bsz, n_kv_heads, seq_len, dim]
        return D, I
        """

        #compute ad_lut
        query_divided = query.view(self.n_kv_heads, -1, self.m, self.dim // self.m)
        ad_lut = torch.einsum("hqik,hijk->hqji", [query_divided, self.l2_cent])

        #l1 search
        d_l1_cent = torch.einsum("bhqk,hjk->hqj",[query, self.l1_cent])
        d_l1_index = self.key_ids.unsqueeze(1).expand(-1, query.shape[-2], -1)
        d_l1 = torch.gather(d_l1_cent, -1, d_l1_index)

        #l2 search
        d_l2_index = self.key_codes.unsqueeze(1).expand(-1, query.shape[-2], -1, -1)
        d_l2 = torch.gather(ad_lut, -2, d_l2_index)
        d_l2 = torch.sum(d_l2, dim=-1, keepdim=False)

        #get MIPS(topk)
        d = d_l1 + d_l2 # (num_heads, seq_len, n_key)
        budget = int(d.size(-2) * 0.1)
        _, I = torch.topk(d_l1, budget, dim=-1, largest=True, sorted=True)
        D = torch.gather(d, dim=-1, index=I)

        return D, I
    
    def cent_dist_viz(self, d: torch.Tensor, layer_idx: int) -> None:
        import matplotlib.pyplot as plt
        from datetime import datetime
        """
        Visualize l1 centroids with color intensity based on vector counts.
        Add a color bar to show the mapping between color intensity and vector count values.
        """
        
        for h in range(self.n_kv_heads):
            plt.figure(figsize=(12, 6))  # 设置图片宽高比
            # Select part of key
            d_np = d[h][0].to(torch.float).cpu().numpy()
            hh = h # * d.size(1)

            # Generate x-axis positions
            x = np.arange(len(d_np))

            # Normalize vector counts to [0, 1] for color intensity
            vector_counts = self.cent_bin[h].to(torch.float)
            norm = plt.Normalize(vector_counts.min().item(), vector_counts.max().item())
            colors = plt.cm.magma_r(norm(vector_counts.cpu().numpy()))  # You can choose any colormap here

            # Set bar width
            bar_width = 0.3

            # 绘制柱子：零值淡化
            for i in range(len(x)):
                count = vector_counts[i].item()
                if count == 0:
                    # 零值柱子淡化
                    plt.bar(
                        x[i] - bar_width / 2,
                        d_np[i],
                        width=bar_width,
                        color='lightgray',
                        alpha=0.5,
                    )
                else:
                    # 非零值柱子正常展示
                    plt.bar(
                        x[i] - bar_width / 2,
                        d_np[i],
                        width=bar_width,
                        color=colors[i],
                        linewidth=0.1,
                        edgecolor='black'  
                    )

            # Create the bar plot with colors based on vector counts
            bars = plt.bar(x - bar_width / 2, d_np, width=bar_width, label='d', color=colors, alpha=1)

            # Add a colorbar to the plot
            cbar = plt.colorbar(plt.cm.ScalarMappable(norm=norm, cmap='magma_r'), ax=plt.gca())
            cbar.set_label('Vector Count')  # Label for the color bar

            # Add title and labels
            plt.title(f'Comparison of l1 centroid (Layer{layer_idx} Head {hh})')
            plt.xlabel('Index')
            plt.ylabel('Value')
            plt.legend()

            # Adjust layout
            plt.tight_layout()
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

            # Save the plot as a PDF file
            plt.savefig(f"profile/cent_new/l{layer_idx}_h{hh}_centroid_dist_{timestamp}.pdf", format="pdf")
            plt.close()
    
    def dist_viz(self, d1: torch.Tensor, d2: torch.Tensor, layer_idx: int) -> None:
        import matplotlib.pyplot as plt
        from datetime import datetime
        """
        visualize distance between d1 and d2
        """
        # 将 PyTorch 张量转换为 NumPy 数组
        for h in range(self.n_kv_heads):
            #select part of key
            hh = h*d1.size(1)
            d1_np = d1[h][0][:64].to(torch.float).cpu().numpy()
            d2_np = d2[h][0][:64].to(torch.float).cpu().numpy()

            # 生成 x 轴位置
            x = np.arange(len(d1_np))

            # 设置柱状图宽度
            bar_width = 0.3

            # 绘制柱状图
            plt.bar(x - bar_width / 2, d1_np, width=bar_width, label='d1', color='b', alpha=0.9)
            plt.bar(x + bar_width / 2, d2_np, width=bar_width, label='d2', color='orange', alpha=0.9)

            # 添加标题和标签
            plt.title(f'Inner-product of QK in head {hh} layer {layer_idx}')
            plt.xlabel('Token Index')
            plt.ylabel('Inner Product Value')
            # plt.xticks(x)  # 设置 x 轴刻度
            plt.legend()

            # 调整布局
            plt.tight_layout()
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

            # 将图表保存为 PDF 文件
            plt.savefig(f"profile/dist_new/l{layer_idx}_h{hh}_dist_{timestamp}.pdf", format="pdf")
            plt.close()

            

class DynamicCache(Cache):
    """
    A cache that grows dynamically as more tokens are generated. This is the default for generative models.

    It stores the Key and Value states as a list of tensors, one for each layer. The expected shape for each tensor is
    `[batch_size, num_heads, seq_len, head_dim]`.
    """

    def __init__(self, config: LlamaConfig) -> None:
        self.key_cache: List[torch.Tensor] = []
        self.value_cache: List[torch.Tensor] = []
        self._seen_tokens = 0  # Used in `generate` to keep tally of how many tokens the cache has seen

        self._prefill_tokens = 0 # Used in ivfpq cache to identify cache size
        self._encode_tokens = 0 # Used in ivfpq cache to count key index
        self._unfree_tokens = 0 # Used in ivfpq cache to delete key cache
        self.sink_size = 4
        self.sink_key_cache: List[torch.Tensor] = []
        self.sink_value_cache: List[torch.Tensor] = []

        self.encoded_key_cache: List[torch.Tensor] = [] #only used for fa debugging
        self.encoded_value_cache: List[torch.Tensor] = [] 

        self.n_heads, self.n_layers = config.num_attention_heads, config.num_hidden_layers
        self.dim = config.hidden_size // config.num_attention_heads
        self.n_kv_heads = config.num_key_value_heads
        self.model_name = config.model_name 
        self.nprobe = config.nprobe
        self.sm_scale = 1.0 / math.sqrt(config.hidden_size // config.num_attention_heads)

        self.key_index = [ Index(config, layer) for layer in range(self.n_layers) ]  

    def __getitem__(self, layer_idx: int) -> List[Tuple[torch.Tensor]]:
        """
        Support for backwards-compatible `past_key_value` indexing, e.g. `past_key_value[0][0].shape[2]` to get the
        sequence length.
        """
        if layer_idx < len(self):
            return (self.key_cache[layer_idx], self.value_cache[layer_idx])
        else:
            raise KeyError(f"Cache only has {len(self)} layers, attempted to access layer with index {layer_idx}")

    def __iter__(self):
        """
        Support for backwards-compatible `past_key_value` iteration, e.g. `for x in past_key_value:` to iterate over
        keys and values
        """
        for layer_idx in range(len(self)):
            yield (self.key_cache[layer_idx], self.value_cache[layer_idx])

    def __len__(self):
        """
        Support for backwards-compatible `past_key_value` length, e.g. `len(past_key_value)`. This value corresponds
        to the number of layers in the model.
        """
        return len(self.key_cache)

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: Optional[Dict[str, Any]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Updates the cache with the new `key_states` and `value_states` for the layer `layer_idx`.

        Parameters:
            key_states (`torch.Tensor`):
                The new key states to cache.
            value_states (`torch.Tensor`):
                The new value states to cache.
            layer_idx (`int`):
                The index of the layer to cache the states for.
            cache_kwargs (`Dict[str, Any]`, `optional`):
                Additional arguments for the cache subclass. No additional arguments are used in `DynamicCache`.

        Return:
            A tuple containing the updated key and value states.
        """
        # Update the number of seen tokens
        if layer_idx == 0:
            self._seen_tokens += key_states.shape[-2]
            #prefill length
            if self._seen_tokens == key_states.shape[-2]:
                self._prefill_tokens = self._seen_tokens

        # Update the cache
        if len(self.key_cache) <= layer_idx:
            self.key_cache.append(key_states)
            self.value_cache.append(value_states)
        else:
            self.key_cache[layer_idx] = torch.cat([self.key_cache[layer_idx], key_states], dim=-2)
            self.value_cache[layer_idx] = torch.cat([self.value_cache[layer_idx], value_states], dim=-2)
        
        return self.key_cache[layer_idx], self.value_cache[layer_idx]
    
    def add(self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
    ) -> None:
        self.key_index[layer_idx].add(key_states, value_states)
        if layer_idx == 0:
            self._encode_tokens = self._encode_tokens + key_states.size(2)
        self._unfree_tokens = key_states.size(2)
    
    def free(self, layer_idx: int) -> None:
        # save sink tokens
        if len(self.sink_key_cache) <= layer_idx:
            if self.key_cache[layer_idx].size(-2) < self.sink_size:
                self.sink_key_cache.append(self.key_cache[layer_idx])
                self.sink_value_cache.append(self.value_cache[layer_idx])
            else:
                self.sink_key_cache.append(self.key_cache[layer_idx][:, :, :self.sink_size, :])
                self.sink_value_cache.append(self.value_cache[layer_idx][:, :, :self.sink_size, :])
        
        # save encoded tokens
        if len(self.encoded_key_cache) <= layer_idx:
            self.encoded_key_cache.append(self.key_cache[layer_idx][:, :, self.sink_size : self.sink_size+self._unfree_tokens, :]) 
            self.encoded_value_cache.append(self.value_cache[layer_idx][:, :, self.sink_size : self.sink_size+self._unfree_tokens, :]) 

        # Update the cache
        if self._unfree_tokens > 0:
            self.key_cache[layer_idx] = self.key_cache[layer_idx][:, :, self.sink_size+self._unfree_tokens: , :]
            self.value_cache[layer_idx] = self.value_cache[layer_idx][:, :, self.sink_size+self._unfree_tokens: , :]
            self._unfree_tokens = 0
    
    def reorder(self, layer_idx: int) -> None:
        #reorder key codes
        self.key_index[layer_idx].reorder()

        #reorder encoded value cache
        self.encoded_value_cache[layer_idx] = torch.gather( 
            self.encoded_value_cache[layer_idx], 
            dim=-2, 
            index=self.key_index[layer_idx].key_position_ids.unsqueeze(0).unsqueeze(-1).expand(-1, -1, -1, self.dim)
        )
        # only for debug
        self.encoded_key_cache[layer_idx] = torch.gather( 
            self.encoded_key_cache[layer_idx], 
            dim=-2, 
            index=self.key_index[layer_idx].key_position_ids.unsqueeze(0).unsqueeze(-1).expand(-1, -1, -1, self.dim)
        )
    
    def torch_search_attn(
            self,
            layer_idx: int,
            query_states: torch.Tensor,
    ):
        #group query attention
        num_group = self.n_heads // self.n_kv_heads
        key_inp = torch.repeat_interleave(self.key_cache[layer_idx], dim=1, repeats=num_group)
        key_sink = torch.repeat_interleave(self.sink_key_cache[layer_idx], dim=1, repeats=num_group)
        q_value = self.key_index[layer_idx].reconstruct()
        # value = torch.cat([self.sink_value_cache[layer_idx], q_value, self.value_cache[layer_idx]], dim=-2)
        value = torch.cat([self.sink_value_cache[layer_idx], self.encoded_value_cache[layer_idx], self.value_cache[layer_idx]], dim=-2)
        value = torch.repeat_interleave(value, dim=1, repeats=num_group)

        attn_weights = self.key_index[layer_idx].range_search(query_states, nprobe=self.nprobe)
        # attn_weights = self.key_index[layer_idx].flat_search(query_states, layer_idx)
        # key = torch.repeat_interleave(self.encoded_key_cache[layer_idx], dim=1, repeats=num_group)
        # attn_weights_naive = torch.matmul(query_states, key.transpose(-1, -2))
        
        attn_weights_inp = torch.matmul(query_states, key_inp.transpose(-1, -2))
        attn_weights_sink = torch.matmul(query_states, key_sink.transpose(-1, -2))

        attn_weights = torch.cat([attn_weights_sink, attn_weights, attn_weights_inp], dim=-1) / math.sqrt(self.dim)
        # attn_weights_naive = torch.cat([attn_weights_sink, attn_weights_naive, attn_weights_inp], dim=-1) / math.sqrt(self.dim)
        attn_weights = torch.nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
        # attn_weights_naive = torch.nn.functional.softmax(attn_weights_naive, dim=-1, dtype=torch.float32).to(query_states.dtype)

        attn_output_naive = torch.matmul(attn_weights, value)

        return attn_output_naive
    
    def sparse_attn(
            self,
            layer_idx: int,
            query_states: torch.Tensor,
    ):
        if causal_attention_kernel is None or compute_k_idx_optimized is None or dynamic_sparse_attention is None:
            raise RuntimeError(
                "sparse_attn requires the optional kernel.functions package, "
                "but torch IVFPQ inference does not need it."
            )

        #start_event = torch.cuda.Event(enable_timing=True)
        #end_event = torch.cuda.Event(enable_timing=True)
        #start_event.record()

        # causal attention (to dynamic input tokens)
        causal = query_states.shape[2] > 1
        attn_output_inp, max, denom = causal_attention_kernel(
            query_states,
            self.key_cache[layer_idx],
            self.value_cache[layer_idx],
            self.sm_scale,
            causal
        )

        #end_event.record()
        #torch.cuda.synchronize()
        #print(f'causal attn time: {start_event.elapsed_time(end_event)}')
        
        #start_event.record()

        #l1 search
        d_l1_cent = torch.einsum("bhqk,hjk->hqj",[query_states, self.key_index[layer_idx].l1_cent])

        #mask empty centroid
        mask_empty = self.key_index[layer_idx].cent_bin == 0.0
        mask_empty = mask_empty.unsqueeze(1).expand(-1, d_l1_cent.size(1), -1)
        d_l1_cent = d_l1_cent.masked_fill(mask_empty, torch.finfo(d_l1_cent.dtype).min)

        #search range
        nprobe = self.nprobe
        _, l1_cent_range = torch.topk(d_l1_cent, nprobe, dim=-1, largest=True, sorted=True)

        #mask not select centroid
        mask_select = torch.zeros_like(d_l1_cent, dtype=torch.bool, device=d_l1_cent.device)
        mask_select.scatter_(dim=-1, index=l1_cent_range, value=True)
        d_l1_cent.masked_fill_(~mask_select, torch.finfo(d_l1_cent.dtype).min)

        #gather and mask d_l1
        d_l1_index = self.key_index[layer_idx].key_ids.unsqueeze(1).expand(-1, query_states.shape[-2], -1)
        d_l1 = torch.gather(d_l1_cent, -1, d_l1_index)
        mask_range = d_l1 == torch.finfo(d_l1.dtype).min
        mask_range = ~mask_range.unsqueeze_(0).squeeze_(2)

        #end_event.record()
        #torch.cuda.synchronize()
        #print(f'l1 search time: {start_event.elapsed_time(end_event)}')

        #start_event.record()

        #compact indices
        k_idx, head_kv_len, num_kv_blocks, head_start_block = compute_k_idx_optimized(mask_range)

        #print(mask_range.size(2))
        #print(head_kv_len)
        #head_kv_sparse_ratio = head_kv_len / mask_range.size(2)
        #print(head_kv_sparse_ratio)

        #end_event.record()
        #torch.cuda.synchronize()
        #print(f'compact indice time: {start_event.elapsed_time(end_event)}')

        #start_event.record()

        attn_output, _, _ = dynamic_sparse_attention(
            query_states, self.encoded_key_cache[layer_idx], self.encoded_value_cache[layer_idx],
            k_idx, head_kv_len, num_kv_blocks, head_start_block,  
            attn_output_inp, max, denom, sm_scale=self.sm_scale
        )

        #end_event.record()
        #torch.cuda.synchronize()
        #print(f'sparse attn time: {start_event.elapsed_time(end_event)}')
      
        return attn_output

    def get_seq_length(self, layer_idx: Optional[int] = 0) -> int:
        """Returns the sequence length of the cached states. A layer index can be optionally passed."""
        # TODO: deprecate this function in favor of `cache_position`
        if len(self.key_cache) <= layer_idx:
            return 0
        return self.key_cache[layer_idx].shape[-2] + self._encode_tokens

    def get_max_length(self) -> Optional[int]:
        """Returns the maximum sequence length of the cached states. DynamicCache does not have a maximum length."""
        return None

    def to_legacy_cache(self) -> Tuple[Tuple[torch.Tensor], Tuple[torch.Tensor]]:
        """
        Converts the `DynamicCache` instance into the its equivalent in the legacy cache format.
        Dont support convert.
        """
        legacy_cache = ()
        for layer_idx in range(len(self)):
            legacy_cache += ((self.key_cache[layer_idx], self.value_cache[layer_idx]),)
        return legacy_cache

    @classmethod
    def from_legacy_cache(cls, config: LlamaConfig, past_key_values: Optional[Tuple[Tuple[torch.FloatTensor]]] = None) -> "DynamicCache":
        """Converts a cache in the legacy cache format into an equivalent `DynamicCache`."""
        cache = cls(config)
        if past_key_values is not None:
            for layer_idx in range(len(past_key_values)):
                key_states, value_states = past_key_values[layer_idx]
                cache.update(key_states, value_states, layer_idx)
        return cache
    
class OffloadedCache(DynamicCache):
    #offload previous layers to CPU

    def __init__(self, config: LlamaConfig) -> None:
        if not torch.cuda.is_available():
            raise RuntimeError("OffloadedCache can only be used with a GPU")
        super().__init__(config)
        self.original_device = []
        self.prefetch_stream = torch.cuda.Stream()
        self.beam_idx = None  # used to delay beam search operations

    def prefetch_layer(self, layer_idx: int):
        "Starts prefetching the next layer cache"
        if layer_idx < len(self):
            with torch.cuda.stream(self.prefetch_stream):
                # Prefetch next layer tensors to GPU
                device = self.original_device[layer_idx]
                self.key_cache[layer_idx] = self.key_cache[layer_idx].to(device, non_blocking=True)
                self.value_cache[layer_idx] = self.value_cache[layer_idx].to(device, non_blocking=True)
                

    def evict_previous_layer(self, layer_idx: int):
        "Moves the previous layer cache to the CPU"
        if len(self) > 2:
            # We do it on the default stream so it occurs after all earlier computations on these tensors are done
            prev_layer_idx = (layer_idx - 1) % len(self)
            self.key_cache[prev_layer_idx] = self.key_cache[prev_layer_idx].to("cpu", non_blocking=True)
            self.value_cache[prev_layer_idx] = self.value_cache[prev_layer_idx].to("cpu", non_blocking=True)

    def __getitem__(self, layer_idx: int) -> List[Tuple[torch.Tensor]]:
        "Gets the cache for this layer to the device. Prefetches the next and evicts the previous layer."
        if layer_idx < len(self):
            # Evict the previous layer if necessary
            torch.cuda.current_stream().synchronize()
            self.evict_previous_layer(layer_idx)
            # Load current layer cache to its original device if not already there
            original_device = self.original_device[layer_idx]
            self.prefetch_stream.synchronize()
            key_tensor = self.key_cache[layer_idx]
            value_tensor = self.value_cache[layer_idx]
            # Now deal with beam search ops which were delayed
            if self.beam_idx is not None:
                self.beam_idx = self.beam_idx.to(original_device)
                key_tensor = key_tensor.index_select(0, self.beam_idx)
                value_tensor = value_tensor.index_select(0, self.beam_idx)
            # Prefetch the next layer
            self.prefetch_layer((layer_idx + 1) % len(self))
            return (key_tensor, value_tensor)
        else:
            raise KeyError(f"Cache only has {len(self)} layers, attempted to access layer with index {layer_idx}")

    def reorder_cache(self, beam_idx: torch.LongTensor):
        """Saves the beam indices and reorders the cache when the tensor is back to its device."""
        # We delay this operation until the tensors are back to their original
        # device because performing torch.index_select on the CPU is very slow
        del self.beam_idx
        self.beam_idx = beam_idx.clone()

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: Optional[Dict[str, Any]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Updates the cache with the new `key_states` and `value_states` for the layer `layer_idx`.
        Parameters:
            key_states (`torch.Tensor`):
                The new key states to cache.
            value_states (`torch.Tensor`):
                The new value states to cache.
            layer_idx (`int`):
                The index of the layer to cache the states for.
            cache_kwargs (`Dict[str, Any]`, `optional`):
                Additional arguments for the cache subclass. No additional arguments are used in `OffloadedCache`.
        Return:
            A tuple containing the updated key and value states.
        """
        # Update the number of seen tokens
        if layer_idx == 0:
            self._seen_tokens += key_states.shape[-2]
            #prefill length
            if self._seen_tokens == key_states.shape[-2]:
                self._prefill_tokens = self._seen_tokens

        # Update the cache
        if len(self.key_cache) < layer_idx:
            raise ValueError("OffloadedCache does not support model usage where layers are skipped. Use DynamicCache.")
        elif len(self.key_cache) == layer_idx:
            self.key_cache.append(key_states)
            self.value_cache.append(value_states)
            self.original_device.append(key_states.device)
            self.evict_previous_layer(layer_idx)
        else:
            key_tensor, value_tensor = self[layer_idx]
            self.key_cache[layer_idx] = torch.cat([key_tensor, key_states], dim=-2)
            self.value_cache[layer_idx] = torch.cat([value_tensor, value_states], dim=-2)

        #if prefill
        if self._seen_tokens == key_states.shape[-2]:
            #update ivfpq index
            for b in range(key_states.shape[0]):
                for h in range(self.n_heads):
                    key = key_states[b, h].contiguous().to(torch.float32)
                    #value = value_states[b, h].contiguous().to(torch.float32)
                    self.key_index[layer_idx][h].add(key)
                    #self.value_index[layer_idx][h].add(value)
                    del key #, value


        return self.key_cache[layer_idx], self.value_cache[layer_idx]

    # According to https://docs.python.org/3/library/exceptions.html#NotImplementedError
    # if a method is not supposed to be supported in a subclass we should set it to None
    @classmethod
    def from_legacy_cache(cls, config: LlamaConfig, past_key_values: Optional[Tuple[Tuple[torch.FloatTensor]]] = None) -> "DynamicCache":
        """Converts a cache in the legacy cache format into an equivalent `DynamicCache`."""
        cache = cls(config)
        if past_key_values is not None:
            for layer_idx in range(len(past_key_values)):
                key_states, value_states = past_key_values[layer_idx]
                cache.update(key_states, value_states, layer_idx)
        return cache

    to_legacy_cache = None



class SinkCache(Cache):
    """
    A cache that as described in the [Attention Sinks paper](https://arxiv.org/abs/2309.17453). It allows the model to
    generate beyond the length of its context window, without losing fluency in the conversation. As it discards past
    tokens, the model will lose the ability to generate tokens that depend on the context that was discarded.

    It stores the Key and Value states as a list of tensors, one for each layer. The expected shape for each tensor is
    `[batch_size, num_heads, seq_len, head_dim]`.

    Parameters:
        window_length (`int`):
            The length of the context window.
        num_sink_tokens (`int`):
            The number of sink tokens. See the original paper for more information.
    """

    def __init__(self, window_length: int, num_sink_tokens: int) -> None:
        self.key_cache: List[torch.Tensor] = []
        self.value_cache: List[torch.Tensor] = []
        self.window_length = window_length
        self.num_sink_tokens = num_sink_tokens
        self.cos_sin_rerotation_cache = {}
        self._cos_cache = None
        self._sin_cache = None
        self._seen_tokens = 0  # Used in `generate` to keep tally of how many tokens the cache has seen

    @staticmethod
    def _rotate_half(x):
        x1 = x[..., : x.shape[-1] // 2]
        x2 = x[..., x.shape[-1] // 2 :]
        return torch.cat((-x2, x1), dim=-1)

    def _apply_key_rotary_pos_emb(
        self, key_states: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        rotated_key_states = (key_states * cos) + (self._rotate_half(key_states) * sin)
        return rotated_key_states

    def _get_rerotation_cos_sin(
        self, key_states: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if key_states.shape[-2] not in self.cos_sin_rerotation_cache:
            # Upcast to float32 temporarily for better accuracy
            cos = cos.to(torch.float32)
            sin = sin.to(torch.float32)

            # Compute the cos and sin required for back- and forward-rotating to one position earlier in the sequence
            original_cos = cos[self.num_sink_tokens + key_states.shape[-2] :]
            shifted_cos = cos[self.num_sink_tokens : -key_states.shape[-2]]
            original_sin = sin[self.num_sink_tokens + key_states.shape[-2] :]
            shifted_sin = sin[self.num_sink_tokens : -key_states.shape[-2]]
            rerotation_cos = original_cos * shifted_cos + original_sin * shifted_sin
            rerotation_sin = -original_sin * shifted_cos + original_cos * shifted_sin

            self.cos_sin_rerotation_cache[key_states.shape[-2]] = (
                rerotation_cos.to(key_states.dtype).unsqueeze(0),
                rerotation_sin.to(key_states.dtype).unsqueeze(0),
            )
        return self.cos_sin_rerotation_cache[key_states.shape[-2]]

    def get_seq_length(self, layer_idx: Optional[int] = 0) -> int:
        """Returns the sequence length of the cached states. A layer index can be optionally passed."""
        # TODO: deprecate this function in favor of `cache_position`
        # Workaround to make 'key_states.shape[-2] + past_key_value.get_seq_length(self.layer_idx)' <= window_length
        if len(self.key_cache) <= layer_idx:
            return 0
        return self.key_cache[layer_idx].shape[-2]

    def get_max_length(self) -> Optional[int]:
        """Returns the maximum sequence length of the cached states."""
        return self.window_length

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: Optional[Dict[str, Any]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Updates the cache with the new `key_states` and `value_states` for the layer `layer_idx`.

        Parameters:
            key_states (`torch.Tensor`):
                The new key states to cache.
            value_states (`torch.Tensor`):
                The new value states to cache.
            layer_idx (`int`):
                The index of the layer to cache the states for.
            cache_kwargs (`Dict[str, Any]`, `optional`):
                Additional arguments for the cache subclass. The following arguments can be used in `SinkCache`: `sin`,
                `cos` and `partial_rotation_size`. These arguments are used with models using RoPE, to recompute the
                rotation as the tokens are shifted.

        Return:
            A tuple containing the updated key and value states.
        """
        # Optional kwargs for `SinkCache` -- needed on models using RoPE. `partial_rotation_size` is used on models
        # with partially rotated position embeddings, like Phi or Persimmon.
        sin = cache_kwargs.get("sin")
        cos = cache_kwargs.get("cos")
        partial_rotation_size = cache_kwargs.get("partial_rotation_size")
        using_rope = cos is not None and sin is not None

        # Update the number of seen tokens
        if layer_idx == 0:
            self._seen_tokens += key_states.shape[-2]

        # Update the sin/cos cache, which holds sin/cos values for all possible positions
        if using_rope and layer_idx == 0:
            # BC: some models still pass `sin`/`cos` with 2 dims. In those models, they are the full sin/cos. Remove
            # after all RoPE models have a llama-like cache utilization.
            if cos.dim() == 2:
                self._cos_cache = cos
                self._sin_cache = sin
            else:
                if self._cos_cache is None:
                    self._cos_cache = cos[0, ...]
                    self._sin_cache = sin[0, ...]
                elif self._cos_cache.shape[0] < self.window_length:
                    self._cos_cache = torch.cat([self._cos_cache, cos[0, ...]], dim=0)
                    self._sin_cache = torch.cat([self._sin_cache, sin[0, ...]], dim=0)

        # [bsz, num_heads, seq_len, head_dim]
        if len(self.key_cache) <= layer_idx:
            # Empty cache
            self.key_cache.append(key_states)
            self.value_cache.append(value_states)

        elif key_states.shape[-2] + self.get_seq_length(layer_idx) < self.window_length:
            # Growing cache
            self.key_cache[layer_idx] = torch.cat([self.key_cache[layer_idx], key_states], dim=-2)
            self.value_cache[layer_idx] = torch.cat([self.value_cache[layer_idx], value_states], dim=-2)

        else:
            # Shifting cache
            keys_to_keep = self.key_cache[layer_idx][
                :, :, -self.window_length + self.num_sink_tokens + key_states.shape[-2] :
            ]

            # On RoPE models, we need to recompute the Key rotation as the tokens are shifted
            if using_rope:
                rerotation_cos, rerotation_sin = self._get_rerotation_cos_sin(
                    key_states, self._cos_cache[: self.window_length], self._sin_cache[: self.window_length]
                )
                if partial_rotation_size is not None:
                    keys_to_keep, keys_pass = (
                        keys_to_keep[..., :partial_rotation_size],
                        keys_to_keep[..., partial_rotation_size:],
                    )
                keys_to_keep = self._apply_key_rotary_pos_emb(keys_to_keep, rerotation_cos, rerotation_sin)
                if partial_rotation_size is not None:
                    keys_to_keep = torch.cat((keys_to_keep, keys_pass), dim=-1)

            # Concatenate sink tokens, shifted & rotated tokens (if needed), and new tokens
            sink_keys = self.key_cache[layer_idx][:, :, : self.num_sink_tokens]
            self.key_cache[layer_idx] = torch.cat([sink_keys, keys_to_keep, key_states], dim=-2)

            sink_values = self.value_cache[layer_idx][:, :, : self.num_sink_tokens]
            values_to_keep = self.value_cache[layer_idx][
                :, :, -self.window_length + self.num_sink_tokens + value_states.shape[-2] :
            ]
            self.value_cache[layer_idx] = torch.cat([sink_values, values_to_keep, value_states], dim=-2)

        return self.key_cache[layer_idx], self.value_cache[layer_idx]


class StaticCache(Cache):
    """
    Static Cache class to be used with `torch.compile(model)`.

    Parameters:
        config (`PretrainedConfig):
            The configuration file defining the shape-related attributes required to initialize the static cache.
        max_batch_size (`int`):
            The maximum batch size with which the model will be used.
        max_cache_len (`int`):
            The maximum sequence length with which the model will be used.
        device (`torch.device`):
            The device on which the cache should be initialized. Should be the same as the layer.
        dtype (*optional*, defaults to `torch.float32`):
            The default `dtype` to use when initializing the layer.
    """

    def __init__(self, config: PretrainedConfig, max_batch_size: int, max_cache_len: int, device, dtype=None) -> None:
        super().__init__()
        self.max_batch_size = max_batch_size
        self.max_cache_len = config.max_position_embeddings if max_cache_len is None else max_cache_len
        # Some model define a custom `head_dim` != config.hidden_size // config.num_attention_heads
        self.head_dim = (
            config.head_dim if hasattr(config, "head_dim") else config.hidden_size // config.num_attention_heads
        )

        self.dtype = dtype if dtype is not None else torch.float32
        self.num_key_value_heads = (
            config.num_attention_heads if config.num_key_value_heads is None else config.num_key_value_heads
        )

        self.key_cache: List[torch.Tensor] = []
        self.value_cache: List[torch.Tensor] = []
        cache_shape = (max_batch_size, self.num_key_value_heads, self.max_cache_len, self.head_dim)
        for _ in range(config.num_hidden_layers):
            # Note: `mark_static_address` is used to tag the cache as an fixed data pointer, preventing cuda graph
            # breaks when updating the cache.
            new_layer_key_cache = torch.zeros(cache_shape, dtype=self.dtype, device=device)
            new_layer_value_cache = torch.zeros(cache_shape, dtype=self.dtype, device=device)
            torch._dynamo.mark_static_address(new_layer_key_cache)
            torch._dynamo.mark_static_address(new_layer_value_cache)
            self.key_cache.append(new_layer_key_cache)
            self.value_cache.append(new_layer_value_cache)

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: Optional[Dict[str, Any]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Updates the cache with the new `key_states` and `value_states` for the layer `layer_idx`.
        It is VERY important to index using a tensor, otherwise you introduce a copy to the device.

        Parameters:
            key_states (`torch.Tensor`):
                The new key states to cache.
            value_states (`torch.Tensor`):
                The new value states to cache.
            layer_idx (`int`):
                The index of the layer to cache the states for.
            cache_kwargs (`Dict[str, Any]`, `optional`):
                Additional arguments for the cache subclass. The `StaticCache` needs the `cache_position` input
                to know how where to write in the cache.

        Return:
            A tuple containing the updated key and value states.
        """
        cache_position = cache_kwargs.get("cache_position")
        k_out = self.key_cache[layer_idx]
        v_out = self.value_cache[layer_idx]

        k_out[:, :, cache_position] = key_states
        v_out[:, :, cache_position] = value_states

        return k_out, v_out

    def get_seq_length(self, layer_idx: Optional[int] = 0) -> int:
        """Returns the sequence length of the cached states that were seen by the model."""
        # Occupied cache == any slot in the 3rd dim (sequence length) holds a non-zero value. To save on compute, let's
        # limit the check to the first batch member and head dimension.
        # TODO: deprecate this function in favor of `cache_position`
        return (self.key_cache[layer_idx][0, 0].any(dim=-1)).sum()

    def get_max_length(self) -> Optional[int]:
        """Returns the maximum sequence length of the cached states."""
        return self.max_cache_len

    def reset(self):
        """Resets the cache values while preserving the objects"""
        for layer_idx in range(len(self.key_cache)):
            # In-place ops prevent breaking the static address
            self.key_cache[layer_idx].zero_()
            self.value_cache[layer_idx].zero_()
