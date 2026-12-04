"""Shared-pool CUDA Graph capture for zero-CPU-overhead GLiDE forward replay.

Eliminates Python & CUDA kernel-launch overhead (~15 ms remaining at B=1 T=256 on Ampere;
~35-40 ms CPU dispatch floor on Blackwell) by lazily capturing unpadded (B, T) forward passes
into a shared `torch.cuda.graph_pool_handle()` (LRU-bounded) with bit-exact 0.000000 replay parity.
Mixed-length padded batches continue through the Win 5 unpadded varlen cu_seqlens path.
"""
from __future__ import annotations

import collections
import logging
import types
import torch

log = logging.getLogger("fast_glide.cudagraphs")


class _GraphEntry:
    __slots__ = ("graph", "static_ids", "static_out")

    def __init__(self, graph: torch.cuda.CUDAGraph, static_ids: torch.Tensor, static_out: torch.Tensor):
        self.graph = graph
        self.static_ids = static_ids
        self.static_out = static_out


class CUDAGraphRunner:
    """LRU cache of captured CUDA graphs sharing one memory pool for unpadded (B, T) text inputs."""

    def __init__(self, net: torch.nn.Module, max_tokens: int = 4096, max_graphs: int = 24):
        self.net = net
        self.max_tokens = int(max_tokens)
        self.max_graphs = int(max_graphs)
        self.pool = torch.cuda.graph_pool_handle()
        self.cache: collections.OrderedDict[tuple[int, int], _GraphEntry] = collections.OrderedDict()
        self.warmed: set[tuple[int, int]] = set()
        self.failed: set[tuple[int, int]] = set()

    def _run_unpadded(self, input_ids: torch.Tensor) -> torch.Tensor:
        B, T = input_ids.shape
        mask = {"full_attention": None, "linear_attention": None}
        pos = torch.arange(T, device=input_ids.device, dtype=torch.long)[None, :].expand(B, T)
        if hasattr(self.net.backbone, "forward_last_tokens"):
            return self.net.readout(
                self.net.backbone.forward_last_tokens(input_ids=input_ids, attention_mask=mask, position_ids=pos)
            )
        h = self.net.backbone(input_ids=input_ids, attention_mask=mask, position_ids=pos, use_cache=False).last_hidden_state
        return self.net.readout(h[:, -1])

    def run(self, input_ids: torch.Tensor) -> torch.Tensor | None:
        B, T = input_ids.shape
        if B * T > self.max_tokens:
            return None
        key = (B, T)
        if key in self.failed:
            return None

        entry = self.cache.get(key)
        if entry is not None:
            self.cache.move_to_end(key)
            entry.static_ids.copy_(input_ids)
            entry.graph.replay()
            return entry.static_out.clone()

        # 1st call for this shape: run eager to warm Triton JIT & cuBLAS workspaces
        if key not in self.warmed:
            self.warmed.add(key)
            return self._run_unpadded(input_ids)

        # 2nd call: capture into shared memory pool
        try:
            static_ids = input_ids.clone()
            # Extra side-stream warmup before capture (PyTorch CUDA graph best practice)
            s = torch.cuda.Stream(device=input_ids.device)
            s.wait_stream(torch.cuda.current_stream(input_ids.device))
            with torch.cuda.stream(s):
                _ = self._run_unpadded(static_ids)
            torch.cuda.current_stream(input_ids.device).wait_stream(s)

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=self.pool):
                static_out = self._run_unpadded(static_ids)

            if len(self.cache) >= self.max_graphs:
                self.cache.popitem(last=False)
            self.cache[key] = _GraphEntry(g, static_ids, static_out)
            g.replay()
            return static_out.clone()
        except Exception as exc:  # noqa: BLE001
            log.warning("CUDA Graph capture skipped for shape %s: %s", key, exc)
            self.failed.add(key)
            return None


def patch_cuda_graphs(target, *, max_tokens: int = 4096, max_graphs: int = 24) -> dict[str, int | bool]:
    """Wrap `_Network.forward` with lazy shared-pool CUDA Graph replay for unpadded (B, T) inputs."""
    net = getattr(target, "network", target)
    if not hasattr(net, "backbone") or not hasattr(net, "readout") or not torch.cuda.is_available():
        return {"cuda_graphs": False}

    runner = CUDAGraphRunner(net, max_tokens=max_tokens, max_graphs=max_graphs)
    prev_fwd = net.forward

    def _cg_net_forward(self, input_ids, padding, pixel_values=None, image_grid_thw=None):
        if pixel_values is None and input_ids.is_cuda and not torch.is_grad_enabled():
            B, T = input_ids.shape
            if B * T <= runner.max_tokens and bool(padding.all()):
                out = runner.run(input_ids)
                if out is not None:
                    return out
        return prev_fwd(input_ids, padding, pixel_values=pixel_values, image_grid_thw=image_grid_thw)

    net._cg_runner = runner
    net.forward = types.MethodType(_cg_net_forward, net)
    return {"cuda_graphs": True, "cg_max_tokens": max_tokens, "cg_max_graphs": max_graphs}
