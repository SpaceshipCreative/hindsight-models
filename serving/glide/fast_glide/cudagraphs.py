"""Shared-pool CUDA Graph capture for both unpadded (B, T) and bucketed varlen cu_seqlens replay.

Eliminates Python & CUDA kernel-launch overhead across both equal-length and mixed-length batches:
  1. `CUDAGraphRunner`: lazy shared-pool LRU capture for unpadded (B, T) inputs (100% bit-exact).
  2. `VarlenCUDAGraphRunner`: lazy shared-pool LRU capture for mixed-length packed varlen batches
     using fine-grained token/chunk buckets + static GPU `cu_seqlens`, `chunk_indices`, and
     `chunk_offsets` (zero `@tensor_cache` stale-pointer hazards, 100% dynamic sequence-length replay).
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


class _VarlenGraphEntry:
    __slots__ = ("graph", "static_ids", "static_pos", "static_cu", "static_ci", "static_co", "static_last", "static_out")

    def __init__(self, graph, static_ids, static_pos, static_cu, static_ci, static_co, static_last, static_out):
        self.graph = graph
        self.static_ids = static_ids
        self.static_pos = static_pos
        self.static_cu = static_cu
        self.static_ci = static_ci
        self.static_co = static_co
        self.static_last = static_last
        self.static_out = static_out


class CUDAGraphRunner:
    """LRU cache of captured CUDA graphs sharing one memory pool for unpadded (B, T) text inputs."""

    def __init__(self, net: torch.nn.Module, max_tokens: int = 4096, max_graphs: int = 24, pool=None):
        self.net = net
        self.max_tokens = int(max_tokens)
        self.max_graphs = int(max_graphs)
        self.pool = pool if pool is not None else torch.cuda.graph_pool_handle()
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

        # Never evict from a live shared graph_pool_handle (eviction can invalidate shared pool blocks);
        # once max_graphs hot shapes are pinned, fall through to eager for rare tail shapes.
        if len(self.cache) >= self.max_graphs:
            return None

        # 2nd call: capture into shared memory pool
        try:
            static_ids = input_ids.clone()
            s = torch.cuda.Stream(device=input_ids.device)
            s.wait_stream(torch.cuda.current_stream(input_ids.device))
            with torch.cuda.stream(s):
                _ = self._run_unpadded(static_ids)
            torch.cuda.current_stream(input_ids.device).wait_stream(s)

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=self.pool):
                static_out = self._run_unpadded(static_ids)

            self.cache[key] = _GraphEntry(g, static_ids, static_out)
            g.replay()
            return static_out.clone()
        except Exception as exc:  # noqa: BLE001
            log.warning("CUDA Graph capture skipped for shape %s: %s", key, exc)
            self.failed.add(key)
            return None


def _ceil_step(val: int, step: int) -> int:
    return ((val + step - 1) // step) * step


class VarlenCUDAGraphRunner:
    """Shared-pool bucketed CUDA Graph runner for mixed-length packed varlen batches.
    Supports dynamic sequence lengths across replays via GPU-copied static cu_seqlens/chunk_indices/chunk_offsets."""

    def __init__(self, net: torch.nn.Module, max_tokens: int = 4096, max_graphs: int = 16, pool=None):
        self.net = net
        self.max_tokens = int(max_tokens)
        self.max_graphs = int(max_graphs)
        self.pool = pool if pool is not None else torch.cuda.graph_pool_handle()
        self.cache: collections.OrderedDict[tuple[int, int, int, int], _VarlenGraphEntry] = collections.OrderedDict()
        self.warmed: set[tuple[int, int, int, int]] = set()
        self.failed: set[tuple[int, int, int, int]] = set()

    def _prepare_bucket(
        self,
        cu_cpu: torch.Tensor,
        total_real: int,
        max_seqlen: int,
    ):
        from fla.ops.utils.index import prepare_chunk_indices, prepare_chunk_offsets

        lens_real = (cu_cpu[1:] - cu_cpu[:-1]).tolist()
        B_real = len(lens_real)

        # Fine token bucket: 128-tok steps up to 2048, 256-tok steps above -> low pad overhead!
        t_step = 128 if total_real <= 2048 else 256
        T_bucket = _ceil_step(total_real, t_step)
        pad_tok = T_bucket - total_real

        # Avoid excessive dummy-token padding relative to real tokens
        if pad_tok > max(128, int(0.08 * total_real)):
            return None

        need_dummy = 1 if pad_tok > 0 else 0
        N_min = B_real + need_dummy
        N_bucket = _ceil_step(N_min, 4) if N_min <= 16 else _ceil_step(N_min, 8)
        max_seq_bucket = _ceil_step(max(max_seqlen, pad_tok), 256)

        lens_b = list(lens_real)
        if pad_tok > 0:
            lens_b.append(pad_tok)
        dummy_seq_idx = B_real if pad_tok > 0 else -1
        while len(lens_b) < N_bucket:
            lens_b.append(0)

        cu_b_list = [0]
        for L in lens_b:
            cu_b_list.append(cu_b_list[-1] + L)
        cu_b_cpu = torch.tensor(cu_b_list, dtype=torch.int32)
        ci_real = prepare_chunk_indices(cu_b_cpu, 64)
        co_real = prepare_chunk_offsets(cu_b_cpu, 64)
        nt_real = int(ci_real.shape[0])

        # Only pad NT_bucket when a dummy sequence exists to absorb extra chunk indices safely
        if dummy_seq_idx >= 0:
            NT_bucket = _ceil_step(nt_real, 16)
            ci_b = torch.empty((NT_bucket, 2), dtype=ci_real.dtype)
            ci_b[:nt_real] = ci_real
            if NT_bucket > nt_real:
                ci_b[nt_real:, 0] = dummy_seq_idx
                ci_b[nt_real:, 1] = 0
        else:
            NT_bucket = nt_real
            ci_b = ci_real

        last_b = (cu_b_cpu[1:].to(torch.long) - 1).clamp_(min=0)
        key = (N_bucket, T_bucket, NT_bucket, max_seq_bucket)
        return key, B_real, T_bucket, cu_b_cpu, ci_b, co_real, last_b

    def _exec_static(self, s_ids, s_pos, s_cu, s_ci, s_co, s_last, max_seq_bucket: int) -> torch.Tensor:
        bb = self.net.backbone
        mask = {"full_attention": None, "linear_attention": None}
        bb._varlen_ctx = (s_cu, max_seq_bucket, s_ci, s_co)
        try:
            if hasattr(bb, "forward_last_tokens"):
                h_last = bb.forward_last_tokens(
                    input_ids=s_ids, attention_mask=mask, position_ids=s_pos, last_idx=s_last
                )
                return self.net.readout(h_last)
            h = bb(input_ids=s_ids, attention_mask=mask, position_ids=s_pos, use_cache=False).last_hidden_state
            return self.net.readout(h[0, s_last])
        finally:
            bb._varlen_ctx = None

    def run(
        self,
        packed_ids: torch.Tensor,
        pos_ids: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        cu_seqlens_cpu: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        total_real = int(packed_ids.shape[1])
        if total_real > self.max_tokens or total_real == 0:
            return None
        cu_cpu = cu_seqlens_cpu if cu_seqlens_cpu is not None else cu_seqlens.cpu()
        prep = self._prepare_bucket(cu_cpu, total_real, max_seqlen)
        if prep is None:
            return None
        key, B_real, T_bucket, cu_b_cpu, ci_b, co_b, last_b = prep
        if key in self.failed:
            return None
        _, _, _, max_seq_bucket = key
        dev = packed_ids.device

        entry = self.cache.get(key)
        if entry is not None:
            self.cache.move_to_end(key)
            entry.static_ids[:, :total_real].copy_(packed_ids)
            entry.static_pos[:, :total_real].copy_(pos_ids)
            # Synchronous copy from small unpinned CPU metadata tensors before async graph replay
            entry.static_cu.copy_(cu_b_cpu)
            entry.static_ci.copy_(ci_b)
            entry.static_co.copy_(co_b)
            entry.static_last.copy_(last_b)
            entry.graph.replay()
            return entry.static_out[:B_real].clone()

        if len(self.cache) >= self.max_graphs:
            return None

        s_ids = torch.zeros((1, T_bucket), dtype=packed_ids.dtype, device=dev)
        s_ids[:, :total_real].copy_(packed_ids)
        s_pos = torch.zeros((1, T_bucket), dtype=pos_ids.dtype, device=dev)
        s_pos[:, :total_real].copy_(pos_ids)
        s_cu = cu_b_cpu.to(dev)
        s_ci = ci_b.to(dev)
        s_co = co_b.to(dev)
        s_last = last_b.to(dev)

        # 1st call for this bucket: warm Triton JIT / workspaces eager
        if key not in self.warmed:
            self.warmed.add(key)
            return self._exec_static(s_ids, s_pos, s_cu, s_ci, s_co, s_last, max_seq_bucket)[:B_real].clone()

        # 2nd call: capture into shared memory pool
        try:
            s = torch.cuda.Stream(device=dev)
            s.wait_stream(torch.cuda.current_stream(dev))
            with torch.cuda.stream(s):
                _ = self._exec_static(s_ids, s_pos, s_cu, s_ci, s_co, s_last, max_seq_bucket)
            torch.cuda.current_stream(dev).wait_stream(s)

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=self.pool):
                s_out = self._exec_static(s_ids, s_pos, s_cu, s_ci, s_co, s_last, max_seq_bucket)

            self.cache[key] = _VarlenGraphEntry(g, s_ids, s_pos, s_cu, s_ci, s_co, s_last, s_out)
            g.replay()
            return s_out[:B_real].clone()
        except Exception as exc:  # noqa: BLE001
            log.warning("Varlen CUDA Graph capture skipped for bucket %s: %s", key, exc)
            self.failed.add(key)
            return None


def patch_cuda_graphs(
    target,
    *,
    max_tokens: int = 4096,
    max_graphs: int = 24,
    enable_varlen_graphs: bool = True,
    varlen_max_tokens: int | None = None,
    varlen_max_graphs: int = 16,
) -> dict[str, int | bool]:
    """Wrap `_Network.forward` and `_Network.forward_varlen` with shared-pool CUDA Graph replay."""
    net = getattr(target, "network", target)
    if not hasattr(net, "backbone") or not hasattr(net, "readout") or not torch.cuda.is_available():
        return {"cuda_graphs": False, "varlen_cuda_graphs": False}

    shared_pool = torch.cuda.graph_pool_handle()
    runner = CUDAGraphRunner(net, max_tokens=max_tokens, max_graphs=max_graphs, pool=shared_pool)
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

    v_patched = False
    v_max_tok = max_tokens if varlen_max_tokens is None else int(varlen_max_tokens)
    if enable_varlen_graphs and hasattr(net, "forward_varlen"):
        v_runner = VarlenCUDAGraphRunner(net, max_tokens=v_max_tok, max_graphs=varlen_max_graphs, pool=shared_pool)
        prev_vfwd = net.forward_varlen

        def _cg_forward_varlen(self, packed_ids, pos_ids, cu_seqlens, max_seqlen, cu_seqlens_cpu=None):
            if packed_ids.is_cuda and not torch.is_grad_enabled() and int(packed_ids.shape[1]) <= v_runner.max_tokens:
                out = v_runner.run(packed_ids, pos_ids, cu_seqlens, max_seqlen, cu_seqlens_cpu=cu_seqlens_cpu)
                if out is not None:
                    return out
            return prev_vfwd(packed_ids, pos_ids, cu_seqlens, max_seqlen, cu_seqlens_cpu=cu_seqlens_cpu)

        net._varlen_cg_runner = v_runner
        net.forward_varlen = types.MethodType(_cg_forward_varlen, net)
        v_patched = True

    return {
        "cuda_graphs": True,
        "cg_max_tokens": max_tokens,
        "cg_max_graphs": max_graphs,
        "varlen_cuda_graphs": v_patched,
        "varlen_cg_max_tokens": v_max_tok if v_patched else 0,
    }
