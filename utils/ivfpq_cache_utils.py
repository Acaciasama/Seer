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

import math
import triton
from bindings import flash_decoding_allocated_buffer_f16u8u16_Ns64Nls512Lt128d128M64C256
import ivf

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
        self.mask_empty: torch.Tensor = None # identify empty centroid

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

        #reshape l1_cent for calculate
        # self.l1_cent = self.l1_cent.transpose(-1, -2).contiguous() # [n_heads, dim, nlist]
        self.l2_cent = self.l2_cent.transpose(-2, -3).contiguous() # [h_heads, 2**nbits, M, dim//M]

    # @torch.compile
    def add(self, key: torch.Tensor, value: torch.Tensor) -> None:
        """
        Add key states to the index

        key states size [bsz, n_kv_heads, seq_length, dim]
        only support batch size == 1
        """

        distances = torch.cdist(key, self.l1_cent)  # (bsz, num_heads, nb, nlist)
        nearest_centroids = torch.argmin(distances, dim=-1)  # (num_heads, nb)
        if self.key_ids is not None:
            self.key_ids = torch.cat((self.key_ids, nearest_centroids), dim=1)
        else:
            self.key_ids = nearest_centroids
        del distances

        # cent count
        src=torch.ones_like(self.key_ids, dtype=key.dtype)
        cent_bin = torch.zeros((key.size(0), self.n_kv_heads, self.n_list), dtype=key.dtype, device=key.device) 
        cent_bin.scatter_add_(dim=-1, index=self.key_ids, src=src)
        self.mask_empty = cent_bin == 0.0
        del src
        
        #residual codes
        # nearest_centroid_vectors = self.l1_cent.gather(
        #     1, nearest_centroids.unsqueeze(-1).expand(-1, -1, self.dim))  # (num_heads, nb, d)
        # residuals = key - nearest_centroid_vectors  # (num_heads, nb, d)
        residuals = key

        #sa_encode
        residuals = residuals.reshape(key.size(0), self.n_kv_heads, -1, self.m, self.dim // self.m).permute(0, 1, 3, 2, 4)  # (num_heads, M, n, subvector_dim)
        # 预转置码本避免重复计算
        l2_cent_t = self.l2_cent.permute(0, 2, 3, 1)  # (num_heads, M, subvector_dim, k)

        # 分块参数配置
        chunk_size = 2*1024  # 根据显存容量调整，典型值 128-512
        n_chunks = (residuals.size(-2) + chunk_size - 1) // chunk_size  # 总块数

        codes = []
        for i in range(n_chunks):
            # 1. 分块提取数据
            start = i * chunk_size
            end = min((i+1)*chunk_size, residuals.size(-2))
            residual_chunk = residuals[:, :, :, start:end, :]  # (bsz, num_heads, M, chunk, d)
            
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
        codes = torch.cat(codes, dim=-1)  # (num_heads, M, n)

        # Xsqr = torch.sum(residuals ** 2, dim=-1, keepdim=True)  # (num_heads, M, n, 1)
        # XCT = torch.matmul(residuals, self.l2_cent.permute(0, 1, 3, 2))  # (num_heads, M, n, k)
        
        # D = Xsqr + self.Csqr - 2 * XCT  # (num_heads, M, n, k)

        # codes = torch.argmin(D, dim=-1)  # (num_heads, M, n)
        # del Xsqr, XCT, D
        if self.key_codes is not None:
            codes = codes.permute(0, 1, 3, 2)
            self.key_codes = torch.cat((self.key_codes, codes), dim=-2)
        else:
            self.key_codes = codes.permute(0, 1, 3, 2)
        del codes
        
        #repeat the same operator 
        value = value.reshape(value.size(0), self.n_kv_heads, -1, self.m, self.dim // self.m).permute(0, 1, 3, 2, 4)
        # 预转置码本避免重复计算
        value_cent_t = self.value_cent.permute(0, 1, 3, 2)  # (num_heads, M, subvector_dim, k)

        # 分块参数配置
        n_chunks = (value.size(-2) + chunk_size - 1) // chunk_size  # 总块数

        value_codes = []
        for i in range(n_chunks):
            # 1. 分块提取数据
            start = i * chunk_size
            end = min((i+1)*chunk_size, value.size(-2))
            value_chunk = value[:, :, :, start:end, :]  # (num_heads, M, chunk, d)
            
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
        value_codes = torch.cat(value_codes, dim=-1)  # (num_heads, M, n)

        # Xsqr = torch.sum(residuals ** 2, dim=-1, keepdim=True)  # (num_heads, M, n, 1)
        # XCT = torch.matmul(residuals, self.l2_cent.permute(0, 1, 3, 2))  # (num_heads, M, n, k)
        
        # D = Xsqr + self.Csqr - 2 * XCT  # (num_heads, M, n, k)

        # codes = torch.argmin(D, dim=-1)  # (num_heads, M, n)
        # del Xsqr, XCT, D
        if self.value_codes is not None:
            value_codes = value_codes.permute(0, 1, 3, 2)
            self.value_codes = torch.cat((self.value_codes, value_codes), dim=-2)
        else:
            self.value_codes = value_codes.permute(0, 1, 3, 2)
    
    def reconstruct(self) -> torch.Tensor:
        index = self.value_codes.unsqueeze(-1).expand(-1, -1, -1, -1, 2)
        src = self.value_cent.transpose(1, 2).unsqueeze(0).expand(self.value_codes.size(0), -1, -1, -1, -1)
        q_value = torch.gather(src, 2, index).reshape(index.size(0), index.size(1), index.size(2), -1)

        return q_value

    def reorder(self) -> None:
        """
        Reorder ids and codes
        """

        self.key_position_ids = torch.empty_like(self.key_ids)

        # sort key
        self.key_ids, self.key_position_ids = torch.sort(self.key_ids.to(torch.int64), dim=-1)

        # sort key codes
        self.key_codes = torch.gather(self.key_codes, dim=-2, 
                                        index=self.key_position_ids.unsqueeze(-1).expand(-1, -1, -1, self.key_codes.shape[-1]))
        self.value_codes = torch.gather(self.value_codes, dim=-2, 
                                        index=self.key_position_ids.unsqueeze(-1).expand(-1, -1, -1, self.value_codes.shape[-1]))

        # get ivf_start and ivf_len
        self.ivf_start = torch.ones((self.key_ids.size(0), self.n_kv_heads, self.n_list), dtype=torch.int64, device=self.key_codes.device)
        self.ivf_len = torch.zeros_like(self.ivf_start)

        for b in range(self.key_ids.size(0)):
            for h in range(self.n_kv_heads):
                indices, length = torch.unique_consecutive(self.key_ids[b][h], return_counts=True)
                self.ivf_len[b][h].scatter_(dim=0, index=indices, src=length)
                self.ivf_start[b][h][: self.n_list] = torch.cumsum(
                    torch.cat((torch.tensor([0], 
                    device=self.ivf_len.device), 
                    self.ivf_len[b][h][: self.n_list])), 
                    dim=0
                )[: self.n_list]
        
        # change data dtype
        self.key_ids = self.key_ids.to(torch.uint16).contiguous()
        self.ivf_start = self.ivf_start.to(torch.uint16).contiguous()
        self.ivf_len = self.ivf_len.to(torch.uint16).contiguous()
        self.key_codes = self.key_codes.to(torch.uint8).contiguous()
        self.value_codes = self.value_codes.to(torch.uint8).contiguous()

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
        query_divided = query_grouped.view(query.shape[0], self.n_kv_heads, num_group, self.m, self.dim // self.m)

        ad_lut = torch.einsum("bhqik,hjik->bhqji", [query_divided, self.l2_cent])

        # end_event.record()
        # torch.cuda.synchronize()
        #print(f'ad_lut time: {start_event.elapsed_time(end_event)}')

        # start_event.record()

        #l1 search
        d_l1_cent = torch.einsum("bhqk,hjk->bhqj",[query_grouped, self.l1_cent])

        #mask empty centroid
        d_l1_cent = d_l1_cent.masked_fill(self.mask_empty.unsqueeze(-2).expand(-1, -1, d_l1_cent.size(-2), -1), torch.finfo(d_l1_cent.dtype).min)

        #search range
        nprobe = nprobe
        _, l1_cent_range = torch.topk(d_l1_cent, nprobe, dim=-1, largest=True, sorted=False)

        #mask not select centroid
        mask_select = torch.zeros_like(d_l1_cent, dtype=torch.bool, device=d_l1_cent.device)
        mask_select.scatter_(dim=-1, index=l1_cent_range, value=True)
        d_l1_cent.masked_fill_(~mask_select, torch.finfo(d_l1_cent.dtype).min)

        #gather and mask d_l1
        d_l1_index = self.key_ids.unsqueeze(-2).expand(-1, -1, query_grouped.shape[-2], -1).to(torch.int64)
        d_l1 = torch.gather(d_l1_cent, -1, d_l1_index)
        mask_range = d_l1 == torch.finfo(d_l1.dtype).min

        # end_event.record()
        # torch.cuda.synchronize()
        #print(f'l1 search time: {start_event.elapsed_time(end_event)}')

        # start_event.record()

        #l2 search
        
        #different heads have different budget
        #so cant write as a tensor
        #need to design cuda code
        d_l2 = torch.full_like(d_l1, torch.finfo(d_l1.dtype).min)
        d_l2_index = self.key_codes.to(torch.int64).unsqueeze(2).expand(-1, -1, query_grouped.shape[-2], -1, -1)
        #debug
        # d_l2_full = torch.gather(ad_lut, -2, d_l2_index)
        # d_l2_full = torch.sum(d_l2_full, dim=-1, keepdim=False)
        
        for b in range(self.key_codes.size(0)):
            for h in range(self.n_kv_heads):
                for s in range(query_grouped.shape[-2]):
                    select_range_l2 = ~mask_range[b][h][s]
                    s_index = d_l2_index[b][h][s][select_range_l2, :]

                    s_d_l2 = torch.gather(ad_lut[b][h][s], -2, s_index)
                    s_d_l2 = torch.sum(s_d_l2, dim=-1, keepdim=False)

                    #print(f"head{h} sparsity ratio: {s_index.shape[0] / d_l2_index.shape[2]}")

                    d_l2[b, h, s, select_range_l2] = s_d_l2

        #get MIPS(flat)
        # d = d_l1 + d_l2 # (num_heads, seq_len, n_key)
        d = d_l2 # by_residual = False

        # end_event.record()
        # torch.cuda.synchronize()
        #print(f'l2 search time: {start_event.elapsed_time(end_event)}')

        #reshape
        d = d.view(query.shape[0], query.shape[1], query.shape[2], -1)

        return d
            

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
        self.sink_size = 16
        self.sink_key_cache: List[torch.Tensor] = []
        self.sink_value_cache: List[torch.Tensor] = []

        self.encoded_key_cache: List[torch.Tensor] = [] #only used for fa debugging
        self.encoded_value_cache: List[torch.Tensor] = [] #only used for fa debugging

        self.n_heads, self.n_layers = config.num_attention_heads, config.num_hidden_layers
        self.dim = config.hidden_size // config.num_attention_heads
        self.n_kv_heads = config.num_key_value_heads
        self.model_name = config.model_name 
        self.nprobe = config.nprobe
        self.Ns = 64 # todo: add into config
        self.num_group = self.n_heads // self.n_kv_heads
        self.sm_scale = 1.0 / math.sqrt(config.hidden_size // config.num_attention_heads)

        # init compute buffer
        self.bsz = config.bsz
        bsz = self.bsz
        device = "cuda"
        self.d_l1_cent_buffer = torch.zeros(bsz, self.n_heads, 1, config.nlist, dtype=torch.float16, device=device)
        self.l1_cent_range_buffer = torch.zeros(bsz, self.n_heads, config.nprobe, dtype=torch.uint16, device=device)
        self.ad_lut_buffer = torch.zeros(bsz, self.n_heads, config.pq_m, 2**config.pq_nbits, dtype=torch.float16, device=device)
        self.partial_out_buffer = torch.zeros(bsz, self.n_heads, self.Ns+1, self.dim, dtype=torch.float16, device=device)
        self.partial_lse_buffer = torch.zeros(bsz, self.n_heads, self.Ns+1, dtype=torch.float16, device=device)

        self.block_start = torch.zeros(bsz, self.n_heads, self.Ns, dtype=torch.uint16, device=device)
        self.block_len = torch.zeros(bsz, self.n_heads, self.Ns, dtype=torch.uint16, device=device)
        self.block_d_l1_cent_buffer = torch.zeros(bsz, self.n_heads, self.Ns, dtype=torch.float16, device=device)

        max_nk = 32 * 1024 # we assume that 32k is enough

        self.ivf_len_cumsum_out = torch.zeros(bsz, self.n_heads, self.nprobe, dtype=torch.int32, device=device)
        self.ivf_total_len_out = torch.zeros(bsz, self.n_heads, dtype=torch.int32, device=device)
        self.position_out = torch.zeros(bsz, self.n_heads, max_nk, dtype=torch.uint16, device=device)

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
        # if len(self.encoded_key_cache) <= layer_idx:
        #     self.encoded_key_cache.append(self.key_cache[layer_idx][:, :, self.sink_size : self.sink_size+self._unfree_tokens, :]) 
        #     self.encoded_value_cache.append(self.value_cache[layer_idx][:, :, self.sink_size : self.sink_size+self._unfree_tokens, :]) 

        # Update the cache
        if self._unfree_tokens > 0:
            self.key_cache[layer_idx] = self.key_cache[layer_idx][:, :, self.sink_size+self._unfree_tokens: , :]
            self.value_cache[layer_idx] = self.value_cache[layer_idx][:, :, self.sink_size+self._unfree_tokens: , :]
            self._unfree_tokens = 0
    
    def reorder(self, layer_idx: int) -> None:
        #reorder key codes
        self.key_index[layer_idx].reorder()

        # #reorder encoded value cache
        # self.encoded_value_cache[layer_idx] = torch.gather( 
        #     self.encoded_value_cache[layer_idx], 
        #     dim=-2, 
        #     index=self.key_index[layer_idx].key_position_ids.unsqueeze(0).unsqueeze(-1).expand(-1, -1, -1, self.dim)
        # )
        # # only for debug
        # self.encoded_key_cache[layer_idx] = torch.gather( 
        #     self.encoded_key_cache[layer_idx], 
        #     dim=-2, 
        #     index=self.key_index[layer_idx].key_position_ids.unsqueeze(0).unsqueeze(-1).expand(-1, -1, -1, self.dim)
        # )
    
    # @torch.compile
    def ivf_cal(
            self,
            layer_idx: int,
            query_states: torch.Tensor,
    ):
        #select range
        query_grouped = query_states.view(query_states.shape[0], self.n_kv_heads, self.num_group, query_states.shape[-1])
        
        #l1 search
        d_l1_cent = torch.einsum("bhqk,hjk->bhqj",[query_grouped, self.key_index[layer_idx].l1_cent])

        #mask empty centroid
        d_l1_cent = d_l1_cent.masked_fill(self.key_index[layer_idx].mask_empty.unsqueeze(-2).expand(-1, -1, d_l1_cent.size(-2), -1), torch.finfo(d_l1_cent.dtype).min)

        #search range
        nprobe = self.nprobe
        _, l1_cent_range = torch.topk(
            d_l1_cent, # .masked_fill(self.key_index[layer_idx].mask_empty, torch.finfo(d_l1_cent.dtype).min),
            nprobe, 
            dim=-1, 
            largest=True, 
            sorted=False
        )
        bsz = query_states.shape[0]
        nh_q = query_states.shape[1]
        l1_cent_range = l1_cent_range.reshape(bsz, nh_q, nprobe).to(torch.uint16)
        return l1_cent_range

    def ivf_cal_lib(
            self,
            layer_idx: int,
            query_states: torch.Tensor,
    ):
        l1_cent_range = ivf.cal(
            query_states,
            self.key_index[layer_idx].l1_cent,
            self.key_index[layer_idx].mask_empty,
            self.d_l1_cent_buffer,
            self.l1_cent_range_buffer,
            self.n_kv_heads,
            self.num_group,
            self.nprobe
        )

        return l1_cent_range
        
    
    def search_attn(
            self,
            layer_idx: int,
            query_states: torch.Tensor,
    ):  
        # start = torch.cuda.Event(enable_timing=True)
        # end = torch.cuda.Event(enable_timing=True)
        # start.record()
        # end.record()
        # torch.cuda.synchronize()
        # elapsed_time = start.elapsed_time(end)

        # start = torch.cuda.Event(enable_timing=True)
        # end = torch.cuda.Event(enable_timing=True)

        # start.record()

        # l1_cent_range = self.ivf_cal(layer_idx, query_states)
        l1_cent_range = self.ivf_cal_lib(layer_idx, query_states)

        # l1_cent_range.squeeze_(0)

        # l1_cent_range = l1_cent_range.to(torch.uint16) 

        # end.record()
        # torch.cuda.synchronize()
        # elapsed_time = start.elapsed_time(end)
        # print(f"ivfpq_time: {elapsed_time}")

        # start.record()
        attn_output_cuda = flash_decoding_allocated_buffer_f16u8u16_Ns64Nls512Lt128d128M64C256(
            query_states,                   
            self.key_index[layer_idx].key_codes,                # key_codes_o3,
            self.key_index[layer_idx].l2_cent,                  # key_cents,
            self.ad_lut_buffer,                                 # buffer
            l1_cent_range,                                      # select_nprobe,
            self.key_index[layer_idx].ivf_start,                # ivf_start,
            self.key_index[layer_idx].ivf_len,                  # ivf_len,
		    self.ivf_len_cumsum_out,                            # buffer
		    self.ivf_total_len_out, 	                        # buffer
		    self.position_out,	                                # buffer
            self.key_index[layer_idx].value_codes,              # value_code_os,
            self.key_index[layer_idx].value_cent,               # value_cents,
            self.key_cache[layer_idx],
            self.value_cache[layer_idx],
            self.key_cache[layer_idx].size(-2),
            self.partial_out_buffer,                            # buffer
            self.partial_lse_buffer,                            # buffer
        )

        # end.record()
        # torch.cuda.synchronize()
        # elapsed_time = start.elapsed_time(end)
        # print(f"flash_decoding_ivfpq_time: {elapsed_time}")

        # print(f"attn_output_cuda shape: {attn_output_cuda.shape}")
        # attn_output_cuda = torch.zeros(self.bsz, 32, 1, 128).to(query_states.device)
        return attn_output_cuda
    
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
        value = torch.cat([self.sink_value_cache[layer_idx], q_value, self.value_cache[layer_idx]], dim=-2)
        value = torch.repeat_interleave(value, dim=1, repeats=num_group)

        attn_weights = self.key_index[layer_idx].range_search(query_states, nprobe=self.nprobe)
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