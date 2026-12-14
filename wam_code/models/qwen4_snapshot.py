"""Module 2: Qwen4-35B-A3B BF16 Slow Path + Exact Prefix Boundary Snapshot Engine."""
from __future__ import annotations

import copy
from dataclasses import dataclass
import torch
import torch.nn.functional as F
from transformers import AutoModelForImageTextToText, DynamicCache
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    create_compression_mask,
    create_recurrent_attention_mask,
)


@dataclass
class PlanSnapshot:
    version: int
    start_layer: int
    past_seen_tokens: int
    cache_subset: DynamicCache
    plan_embed: torch.Tensor  # (B, K_q, 2048)


class Qwen4SnapshotEngine:
    def __init__(
        self,
        model_dir: str = "/lfs2/users/hzpi/models/Qwen4-35B-A3B",
        start_layer: int = 32,
        device_map: str = "auto",
    ) -> None:
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_dir,
            dtype=torch.bfloat16,
            device_map=device_map,
            use_kernels=False,
            trust_remote_code=True,
        )
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad = False
        self.tm = self.model.model.language_model
        self.start_layer = start_layer
        self.first_qsa_layer = next(
            i for i in range(start_layer, len(self.tm.layers))
            if self.tm.config.layer_types[i] != "linear_attention"
        )
        self.entry_device = next(self.tm.layers[start_layer].parameters()).device
        self.exit_device = next(self.tm.hyper_connection_mixer.parameters()).device

    def _clone_subset(self, cache: DynamicCache, start_layer: int, repeat_bsz: int = 1) -> DynamicCache:
        new_cache = DynamicCache(config=self.tm.config)
        for i in range(start_layer, len(cache.layers)):
            src = cache.layers[i]
            dst = new_cache.layers[i]
            # Make temporary work_cache recurrent updates out-of-place so autograd backward works cleanly
            if hasattr(dst, "recurrent_states"):
                def _oop_update_rec(state, state_idx=0, *args, _dst=dst, **kwargs):
                    _dst.recurrent_states[state_idx] = state
                    _dst.is_recurrent_states_initialized[state_idx] = True
                    return state
                dst.update_recurrent_state = _oop_update_rec
            def _clone_obj(obj):
                if torch.is_tensor(obj):
                    t = obj.detach()
                    if repeat_bsz > 1 and t.ndim >= 2 and t.shape[0] == 1:
                        return t.expand(repeat_bsz, *t.shape[1:]).clone()
                    return t.clone()
                if isinstance(obj, dict):
                    res = type(obj)(obj.default_factory) if hasattr(obj, "default_factory") and obj.default_factory is not None else {}
                    for kk, vv in obj.items():
                        res[kk] = _clone_obj(vv)
                    return res
                if isinstance(obj, list):
                    return [_clone_obj(x) for x in obj]
                if isinstance(obj, tuple):
                    return tuple(_clone_obj(x) for x in obj)
                return copy.deepcopy(obj)
            for k, v in src.__dict__.items():
                if callable(v):
                    continue
                setattr(dst, k, _clone_obj(v))
        return new_cache

    @torch.no_grad()
    def build_prefix_snapshot(self, prefix_ids: torch.Tensor, version: int = 0, k_plan: int = 16) -> PlanSnapshot:
        dev0 = next(self.tm.embed_tokens.parameters()).device
        out = self.tm(input_ids=prefix_ids.to(dev0), use_cache=True)
        h_last = out.last_hidden_state  # (B, L, 2048)
        # Pool last k_plan tokens as compact plan summary z_p
        if h_last.shape[1] >= k_plan:
            z_p = h_last[:, -k_plan:, :].detach().clone()
        else:
            z_p = h_last[:, -1:, :].expand(-1, k_plan, -1).detach().clone()
        snap_cache = self._clone_subset(out.cache, self.start_layer)
        return PlanSnapshot(
            version=version,
            start_layer=self.start_layer,
            past_seen_tokens=int(prefix_ids.shape[1]),
            cache_subset=snap_cache,
            plan_embed=F.layer_norm(z_p.float(), (z_p.shape[-1],)).to(self.entry_device, dtype=z_p.dtype),
        )

    def replay_top_layers(self, h_entry: torch.Tensor, snapshot: PlanSnapshot) -> torch.Tensor:
        """Differentiable top-N replay from frozen prefix snapshot C_p (temporary cache discarded)."""
        bsz, qlen, _ = h_entry.shape
        work_cache = self._clone_subset(snapshot.cache_subset, snapshot.start_layer, repeat_bsz=bsz)
        pos_1d = torch.arange(qlen, device=self.entry_device) + snapshot.past_seen_tokens
        pos_3d = pos_1d.view(1, 1, -1).expand(3, bsz, -1)

        dummy_emb = torch.empty(
            (bsz, qlen, self.tm.config.hidden_size), device=self.entry_device, dtype=h_entry.dtype
        )
        mask_kwargs = {
            "config": self.tm.config,
            "inputs_embeds": dummy_emb,
            "attention_mask": None,
            "cache": work_cache,
        }
        attn_mask = create_compression_mask(**mask_kwargs, layer_idx=self.first_qsa_layer)
        conv_mask = create_recurrent_attention_mask(**mask_kwargs)
        pos_emb = self.tm.rotary_emb(dummy_emb, pos_3d)

        h = h_entry.to(self.entry_device)
        for layer_idx in range(snapshot.start_layer, len(self.tm.layers)):
            layer = self.tm.layers[layer_idx]
            ldev = next(layer.parameters()).device
            if h.device != ldev:
                h = h.to(ldev)
                pos_emb = (pos_emb[0].to(ldev), pos_emb[1].to(ldev))
                if attn_mask is not None:
                    attn_mask = attn_mask.to(ldev)
                if conv_mask is not None:
                    conv_mask = conv_mask.to(ldev)
            h = layer(
                h,
                position_embeddings=pos_emb,
                attention_mask=attn_mask,
                conv_mask=conv_mask,
                cache=work_cache,
                ple_input_ids=None,
            )
        out = self.tm.hyper_connection_mixer(h.to(self.exit_device))
        return F.layer_norm(out.float(), (out.shape[-1],)).to(out.dtype)
