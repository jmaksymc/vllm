# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU Qwen4Exp weight-free QSA indexer."""

from __future__ import annotations

import functools
from typing import cast

import torch
from torch import nn
from transformers import Qwen4ExpTextConfig

from vllm.config import VllmConfig
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.layernorm import GemmaRMSNorm
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.model_executor.layers.quantization import QuantizationConfig

from ..common.qsa_indexer import (
    QSACompressedKeyCache,
    QSAIndexerMetadata,
    QSARawKeyCache,
    canonical_qsa_rope_positions,
)
from .ops.qsa import (
    qsa_compress_groups_with_ratio,
    qsa_select_paged_blocks,
    qsa_store_cache_rows,
)


@functools.cache
def _mrope_axes(
    width: int, mrope_section: tuple[int, ...], interleaved: bool
) -> torch.Tensor:
    """The M-RoPE position axis of every column of a cos/sin cache row."""
    half = width // 2
    if interleaved:
        channels = torch.arange(half)
        axes = torch.zeros(half, dtype=torch.int64)
        axes[(channels % 3 == 1) & (channels < mrope_section[1] * 3)] = 1
        axes[(channels % 3 == 2) & (channels < mrope_section[2] * 3)] = 2
    else:
        axes = torch.arange(len(mrope_section)).repeat_interleave(
            torch.tensor(mrope_section)
        )
    return axes.repeat(2)


def apply_qsa_rope(
    rotary_emb: nn.Module,
    positions: torch.Tensor,
    tensor: torch.Tensor,
) -> torch.Tensor:
    """Apply 1D or M-RoPE rotary embeddings to QSA heads."""
    if positions.ndim not in (1, 2):
        raise ValueError(f"Expected 1D or 2D positions, got {positions.ndim}D")
    rotary_dim = rotary_emb.rotary_dim
    mrope_section = getattr(rotary_emb, "mrope_section", None)
    if positions.ndim == 2:
        if not mrope_section:
            positions = positions[0]
        elif positions.shape[0] == 1:
            positions = positions.expand(3, -1)
        elif positions.shape[0] != 3:
            raise ValueError(
                f"Expected 2D positions with 1 or 3 axes, got {positions.shape[0]}"
            )
    cos_sin = rotary_emb._match_cos_sin_cache_dtype(tensor)[positions]  # noqa: SLF001
    if positions.ndim == 2:
        assert mrope_section
        axes = _mrope_axes(
            cos_sin.shape[-1], tuple(mrope_section), rotary_emb.mrope_interleaved
        )
        cos_sin = cos_sin.gather(0, axes.expand(1, *cos_sin.shape[1:])).squeeze(0)
    cos, sin = cos_sin.chunk(2, dim=-1)
    rotated = rotary_emb.apply_rotary_emb(
        tensor[..., :rotary_dim],
        cos,
        sin,
    )
    return torch.cat((rotated, tensor[..., rotary_dim:]), dim=-1)


class QSAIndexer(nn.Module):
    """Replicated Q/K projection plus paged, weight-free QSA selection.

    `prefix` must be the checkpoint's indexer prefix, normally
    `model.layers.N.self_attn.indexer`.
    """

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        config: Qwen4ExpTextConfig,
        layer_id: int,
        rotary_emb: nn.Module,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.layer_id = int(layer_id)
        self.index_n_heads = int(config.indexer_n_heads)
        self.index_kv_heads = int(config.indexer_kv_heads)
        self.index_head_dim = int(config.indexer_head_dim)
        if self.index_head_dim != 128:
            raise NotImplementedError(
                f"CPU QSA indexer requires indexer_head_dim=128, "
                f"got {self.index_head_dim}"
            )
        self.token_topk = int(config.indexer_budget)
        self.compress_ratio = int(config.indexer_compress_ratio)
        if (
            self.compress_ratio <= 0
            or self.token_topk <= 0
            or self.token_topk % self.compress_ratio
        ):
            raise ValueError("QSA token top-k must be positive and divisible by ratio")
        self.block_topk = self.token_topk // self.compress_ratio
        self.rotary_emb = rotary_emb
        self.prefix = prefix

        self.index_qk_proj = ReplicatedLinear(
            int(config.hidden_size),
            (self.index_n_heads + self.index_kv_heads) * self.index_head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.index_qk_proj" if prefix else "index_qk_proj",
        )
        self.q_layernorm = GemmaRMSNorm(
            self.index_head_dim,
            eps=float(getattr(config, "rms_norm_eps", 1e-6)),
        )
        self.k_layernorm = GemmaRMSNorm(
            self.index_head_dim,
            eps=float(getattr(config, "rms_norm_eps", 1e-6)),
        )

        cache_config = vllm_config.cache_config
        cache_prefix = f"{prefix}." if prefix else ""
        # Plain e4m3 without scales: Q and compressed K are RMSNormed before
        # quantization, matching the GPU QSA indexer contract.
        self.indexer_kv_dtype = vllm_config.attention_config.resolve_indexer_kv_dtype(
            default="bf16"
        )
        if self.indexer_kv_dtype == "fp8":
            indexer_dtype = torch.float8_e4m3fn
        elif self.indexer_kv_dtype == "bf16":
            indexer_dtype = torch.bfloat16
        else:
            raise NotImplementedError(
                f"indexer_kv_dtype={self.indexer_kv_dtype!r} is not supported "
                "by the CPU Qwen4Exp QSA indexer (only 'bf16' or 'fp8')."
            )
        self.indexer_dtype = indexer_dtype
        self.raw_key_cache = QSARawKeyCache(
            head_size=self.index_head_dim,
            dtype=torch.bfloat16,
            cache_rope_positions=vllm_config.model_config.uses_mrope,
            prefix=f"{cache_prefix}raw_key_cache",
            cache_config=cache_config,
            compress_ratio=self.compress_ratio,
            vllm_config=vllm_config,
        )
        self.compressed_key_cache = QSACompressedKeyCache(
            head_size=self.index_head_dim,
            dtype=indexer_dtype,
            compress_ratio=self.compress_ratio,
            prefix=f"{cache_prefix}compressed_key_cache",
            cache_config=cache_config,
            vllm_config=vllm_config,
        )

    def _norm_rope(
        self, x: torch.Tensor, norm: GemmaRMSNorm, positions: torch.Tensor
    ) -> torch.Tensor | None:
        """Gemma RMSNorm + (M-)RoPE of `x [T, H, D]` as one op, or None if the
        build or the rotary layout does not support it."""
        rope = self.rotary_emb
        if positions.ndim == 2 and positions.shape[0] == 1:
            positions = positions[0]
        if (
            not hasattr(torch.ops._C, "qsa_indexer_norm_rope_cpu")
            or not getattr(rope, "is_neox_style", True)
            or x.dtype != torch.bfloat16
            or norm.weight.dtype != torch.bfloat16
            or (positions.ndim == 2 and not getattr(rope, "mrope_interleaved", False))
        ):
            return None
        section = list(getattr(rope, "mrope_section", None) or [])
        out = torch.empty_like(x)
        torch.ops._C.qsa_indexer_norm_rope_cpu(
            x,
            norm.weight,
            norm.variance_epsilon,
            positions.to(torch.int64),
            rope._match_cos_sin_cache_dtype(x),  # noqa: SLF001
            section if positions.ndim == 2 else [],
            rope.rotary_dim,
            out,
        )
        return out

    def _prepare_q(self, q_raw: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        q = q_raw.reshape(-1, self.index_n_heads, self.index_head_dim)
        fused = self._norm_rope(q, self.q_layernorm, positions)
        if fused is not None:
            return fused.to(self.indexer_dtype)
        q = self.q_layernorm(q.reshape(-1, self.index_head_dim)).reshape_as(q)
        return apply_qsa_rope(self.rotary_emb, positions, q).to(self.indexer_dtype)

    def normalize_compressed_keys(
        self,
        compressed_keys: torch.Tensor,
        first_rope_positions: torch.Tensor,
    ) -> torch.Tensor:
        """Normalize pooled K and apply the first token's group position."""
        if getattr(self.rotary_emb, "mrope_section", None):
            positions = first_rope_positions.transpose(0, 1)
        else:
            positions = first_rope_positions[:, 0]
        fused = self._norm_rope(
            compressed_keys.reshape(-1, 1, self.index_head_dim),
            self.k_layernorm,
            positions,
        )
        if fused is not None:
            return fused
        keys = compressed_keys.reshape(-1, self.index_head_dim)
        keys = self.k_layernorm(keys).reshape(-1, 1, self.index_head_dim)
        return apply_qsa_rope(self.rotary_emb, positions, keys)

    def _metadata(
        self,
    ) -> tuple[QSAIndexerMetadata, QSAIndexerMetadata] | None:
        metadata = get_forward_context().attn_metadata
        if isinstance(metadata, list):
            metadata = metadata[0]
        if not isinstance(metadata, dict):
            return None
        raw = cast(QSAIndexerMetadata, metadata[self.raw_key_cache.prefix])
        compressed = cast(
            QSAIndexerMetadata, metadata[self.compressed_key_cache.prefix]
        )
        if raw.num_actual_tokens != compressed.num_actual_tokens:
            raise RuntimeError("QSA side-cache metadata token counts disagree")
        return raw, compressed

    def project(
        self, hidden_states: torch.Tensor, positions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Q/K projection and the RoPE position rows the raw key cache stores,
        computed in the compiled graph ahead of `update_caches`."""
        qk, _ = self.index_qk_proj(hidden_states)
        if not self.raw_key_cache.cache_rope_positions:
            return qk, None
        return qk, canonical_qsa_rope_positions(positions).contiguous()

    def _update_and_compress(
        self,
        token_k: torch.Tensor,
        position_rows: torch.Tensor | None,
        raw_metadata: QSAIndexerMetadata,
        compressed_metadata: QSAIndexerMetadata,
    ) -> None:
        raw_key_cache = self.raw_key_cache.key_cache
        rope_position_cache = self.raw_key_cache.rope_position_cache
        pooled, first_positions, compressed_slots = qsa_compress_groups_with_ratio(
            token_k,
            position_rows,
            raw_key_cache,
            raw_metadata.block_table,
            raw_metadata.token_to_req,
            raw_metadata.query_start_loc,
            raw_metadata.logical_positions,
            compressed_metadata.slot_mapping,
            self.compress_ratio,
            rope_position_cache,
        )
        if compressed_slots.numel() > 0:
            normalized = self.normalize_compressed_keys(pooled, first_positions).to(
                self.indexer_dtype
            )
            qsa_store_cache_rows(
                self.compressed_key_cache.kv_cache,
                compressed_slots,
                normalized,
            )
        qsa_store_cache_rows(
            raw_key_cache,
            raw_metadata.slot_mapping,
            token_k,
        )
        if rope_position_cache is not None:
            assert position_rows is not None
            qsa_store_cache_rows(
                rope_position_cache,
                raw_metadata.slot_mapping,
                position_rows,
            )

    def update_caches(
        self,
        index_qk: torch.Tensor,
        position_rows: torch.Tensor | None,
    ) -> tuple[torch.Tensor, QSAIndexerMetadata] | None:
        """Update the raw + compressed key caches from `project`'s outputs.

        Defers Q RMSNorm + RoPE so callers on the dense fast path
        (`max_seq_len <= token_topk`) skip them completely.
        """
        metadata = self._metadata()
        if metadata is None:
            return None
        raw_metadata, compressed_metadata = metadata
        num_tokens = raw_metadata.num_actual_tokens
        q_raw, token_k = index_qk[:num_tokens].split(
            (
                self.index_n_heads * self.index_head_dim,
                self.index_kv_heads * self.index_head_dim,
            ),
            dim=-1,
        )
        self._update_and_compress(
            token_k.reshape(-1, 1, self.index_head_dim),
            None if position_rows is None else position_rows[:num_tokens],
            raw_metadata,
            compressed_metadata,
        )
        return q_raw, compressed_metadata

    def select_blocks(
        self,
        q_raw: torch.Tensor,
        positions: torch.Tensor,
        compressed_metadata: QSAIndexerMetadata,
        out_blocks: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Norm/rotate Q and select top-k compressed block indices.

        Single-row decodes and long prefill batches use the streaming top-k
        kernel; short multi-row groups (speculative decoding) are faster with
        the batched logits + top-k path.
        """
        md = compressed_metadata
        num_tokens = md.num_actual_tokens
        q = self._prepare_q(q_raw, positions[..., :num_tokens])
        k_cache = self.compressed_key_cache.kv_cache
        if out_blocks is None:
            out_blocks = torch.empty(
                (num_tokens, self.token_topk // self.compress_ratio),
                dtype=torch.int32,
            )
        num_decode = md.num_decode_tokens
        has_kernel = (
            hasattr(torch.ops._C, "qsa_indexer_select_cpu")
            and torch.cpu._is_amx_tile_supported()
            and k_cache.dtype == torch.bfloat16
            and self.index_head_dim % 32 == 0
        )
        for rows, streaming in (
            (slice(0, num_decode), md.decode_query_len == 1),
            (slice(num_decode, num_tokens), num_tokens - num_decode >= 512),
        ):
            if rows.start == rows.stop:
                continue
            if streaming and has_kernel:
                torch.ops._C.qsa_indexer_select_cpu(
                    q[rows],
                    k_cache,
                    md.block_table,
                    md.token_to_req[rows],
                    md.visible_blocks[rows],
                    out_blocks.shape[1],
                    out_blocks[rows],
                )
            else:
                qsa_select_paged_blocks(
                    q[rows],
                    k_cache,
                    md.block_table,
                    md.token_to_req[rows],
                    md.logical_positions[rows],
                    md.seq_lens,
                    self.token_topk,
                    self.compress_ratio,
                    out_blocks[rows],
                    visible_blocks=md.visible_blocks[rows],
                )
        return out_blocks


__all__ = ["QSAIndexer", "apply_qsa_rope"]
