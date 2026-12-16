"""End-to-end verification of zero-code-change CUDA AI ecosystem on B580 (v0.6)."""
from __future__ import annotations

import json
import math
import tempfile
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


def ref_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, causal: bool = False) -> torch.Tensor:
    # q: (B, S_q, H_q, D), k/v: (B, S_k, H_kv, D)
    qt = q.transpose(1, 2).float()
    kt = k.transpose(1, 2).float()
    vt = v.transpose(1, 2).float()
    if qt.shape[1] != kt.shape[1]:
        rep = qt.shape[1] // kt.shape[1]
        kt = kt.repeat_interleave(rep, dim=1)
        vt = vt.repeat_interleave(rep, dim=1)
    scores = torch.matmul(qt, kt.transpose(-2, -1)) / math.sqrt(qt.shape[-1])
    if causal:
        sq, sk = qt.shape[-2], kt.shape[-2]
        mask = torch.triu(torch.ones((sq, sk), device=qt.device, dtype=torch.bool), diagonal=1 + (sk - sq))
        scores = scores.masked_fill(mask, float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    return torch.matmul(probs, vt).transpose(1, 2).to(q.dtype)


def main() -> int:
    assert torch.cuda.is_available(), "torch.cuda.is_available() must be True via compat shim"
    results: dict = {"result": "fail", "device": torch.cuda.get_device_name(0)}

    # 1. torch.cuda deep compat + torch.load + safetensors + CUDAGraph
    cap = torch.cuda.get_device_capability(0)
    props = torch.cuda.get_device_properties(0)
    free_b, total_b = torch.cuda.mem_get_info(0)
    assert cap == (8, 6), f"Expected (8, 6), got {cap}"
    assert props.major == 8 and props.minor == 6 and props.multi_processor_count >= 1
    assert total_b > 10 * (1024**3)
    torch.cuda.ipc_collect()

    with tempfile.TemporaryDirectory() as tmpd:
        pt_path = Path(tmpd) / "ckpt.pt"
        sample = {"w": torch.randn(16, 16)}
        torch.save(sample, pt_path)
        loaded_pt = torch.load(pt_path, map_location="cuda:0", weights_only=True)
        assert loaded_pt["w"].device.type == torch.empty(1, device="cuda").device.type

        import safetensors.torch as st_torch

        st_path = Path(tmpd) / "model.safetensors"
        st_torch.save_file({"w": sample["w"]}, st_path)
        loaded_st = st_torch.load_file(str(st_path), device="cuda:0")
        assert loaded_st["w"].device.type == loaded_pt["w"].device.type

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        tmp_t = torch.ones((4, 4), device="cuda") + 1.0
    g.replay()
    assert float(tmp_t[0, 0].item()) == 2.0

    results["torch_cuda_deep"] = {
        "capability": list(cap),
        "props_major_minor": [props.major, props.minor],
        "vram_total_gb": round(total_b / (1024**3), 2),
        "vram_free_gb": round(free_b / (1024**3), 2),
        "torch_load_cuda_ok": True,
        "safetensors_load_cuda_ok": True,
        "cudagraph_stub_ok": True,
    }

    # 2. flash_attn (GQA causal FP32 + BF16 + varlen)
    from flash_attn import flash_attn_func, flash_attn_varlen_func

    torch.manual_seed(11)
    q = torch.randn((2, 64, 8, 64), device="cuda", dtype=torch.float32)
    k = torch.randn((2, 64, 2, 64), device="cuda", dtype=torch.float32)
    v = torch.randn((2, 64, 2, 64), device="cuda", dtype=torch.float32)
    out_fa = flash_attn_func(q, k, v, causal=True)
    ref_fa = ref_attention(q, k, v, causal=True)
    fa_fp32_err = float((out_fa - ref_fa).abs().max().item())
    assert fa_fp32_err < 1e-4, f"flash_attn fp32 err={fa_fp32_err}"

    out_fa_bf16 = flash_attn_func(q.bfloat16(), k.bfloat16(), v.bfloat16(), causal=True)
    fa_bf16_err = float((out_fa_bf16.float() - ref_fa).abs().max().item())
    assert fa_bf16_err < 2.5e-2, f"flash_attn bf16 err={fa_bf16_err}"

    qv = torch.cat([q[0, :20], q[1, :44]], dim=0)
    kv = torch.cat([k[0, :20], k[1, :44]], dim=0)
    vv = torch.cat([v[0, :20], v[1, :44]], dim=0)
    cu = torch.tensor([0, 20, 64], dtype=torch.int32, device="cuda")
    out_var = flash_attn_varlen_func(qv, kv, vv, cu, cu, 44, 44, causal=True)
    ref_var = torch.cat(
        [
            ref_attention(q[0:1, :20], k[0:1, :20], v[0:1, :20], causal=True).squeeze(0),
            ref_attention(q[1:2, :44], k[1:2, :44], v[1:2, :44], causal=True).squeeze(0),
        ],
        dim=0,
    )
    fa_var_err = float((out_var - ref_var).abs().max().item())
    assert fa_var_err < 1e-4, f"flash_attn varlen err={fa_var_err}"

    results["flash_attn"] = {
        "gqa_causal_fp32_max_err": round(fa_fp32_err, 8),
        "gqa_causal_bf16_max_err": round(fa_bf16_err, 6),
        "varlen_max_err": round(fa_var_err, 8),
    }

    # 3. xformers.ops
    import xformers.ops as xops

    out_xf = xops.memory_efficient_attention(q, k, v, attn_bias=xops.LowerTriangularMask())
    xf_err = float((out_xf - ref_fa).abs().max().item())
    assert xf_err < 1e-4, f"xformers err={xf_err}"
    results["xformers"] = {"memory_efficient_attention_causal_max_err": round(xf_err, 8)}

    # 4. pynvml
    import pynvml

    pynvml.nvmlInit()
    nv_cnt = pynvml.nvmlDeviceGetCount()
    h0 = pynvml.nvmlDeviceGetHandleByIndex(0)
    nv_name = pynvml.nvmlDeviceGetName(h0)
    nv_mem = pynvml.nvmlDeviceGetMemoryInfo(h0)
    assert nv_cnt >= 1 and "B580" in nv_name and nv_mem.total > 10 * (1024**3)
    results["pynvml"] = {
        "device_count": nv_cnt,
        "name": nv_name,
        "total_gb": round(nv_mem.total / (1024**3), 2),
    }

    # 5. bitsandbytes NF4 QLoRA + Linear8bitLt + PagedAdamW8bit
    import bitsandbytes as bnb

    class QLoRALayer(nn.Module):
        def __init__(self, d: int = 256, r: int = 16):
            super().__init__()
            self.base = bnb.nn.Linear4bit(d, d, bias=False, compute_dtype=torch.bfloat16, quant_type="nf4")
            self.lora_a = nn.Linear(d, r, bias=False)
            self.lora_b = nn.Linear(r, d, bias=False)
            nn.init.zeros_(self.lora_b.weight)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.base(x) + self.lora_b(self.lora_a(x))

    qlora = QLoRALayer(256, 16).to("cuda")
    fp32_bytes = 256 * 256 * 4
    q_bytes = qlora.base.quantized_nbytes()
    comp_ratio = q_bytes / fp32_bytes
    assert comp_ratio < 0.35, f"4-bit compression ratio too high: {comp_ratio}"
    assert qlora.base.weight.dtype == torch.uint8

    qx = torch.randn((32, 256), device="cuda")
    with torch.no_grad():
        true_delta = (qx @ (torch.randn((256, 16), device="cuda") * 0.1)) @ (torch.randn((16, 256), device="cuda") * 0.1)
        qtarget = qlora.base(qx) + true_delta
    qopt = bnb.optim.PagedAdamW8bit(
        [p for p in qlora.parameters() if p.requires_grad], lr=2e-2
    )
    qlosses = []
    for _ in range(40):
        qopt.zero_grad(set_to_none=True)
        out = qlora(qx)
        loss = F.mse_loss(out, qtarget)
        loss.backward()
        qopt.step()
        qlosses.append(float(loss.item()))
    assert qlosses[-1] < qlosses[0] * 0.1, f"QLoRA loss did not converge: {qlosses[0]} -> {qlosses[-1]}"

    # INT8 forward accuracy check
    lin_fp = nn.Linear(128, 128).to("cuda")
    lin_i8 = bnb.nn.Linear8bitLt(128, 128, bias=True, has_fp16_weights=False)
    with torch.no_grad():
        lin_i8.weight.data.copy_(lin_fp.weight.data.cpu())
        lin_i8.bias.data.copy_(lin_fp.bias.data.cpu())
    lin_i8 = lin_i8.to("cuda")
    xi8 = torch.randn((8, 128), device="cuda")
    i8_err = float((lin_i8(xi8) - lin_fp(xi8)).abs().max().item())
    assert i8_err < 0.08, f"INT8 linear max err={i8_err}"

    results["bitsandbytes"] = {
        "nf4_compression_ratio_vs_fp32": round(comp_ratio, 4),
        "qlora_loss_start": round(qlosses[0], 5),
        "qlora_loss_end": round(qlosses[-1], 5),
        "int8_linear_max_abs_err": round(i8_err, 5),
    }

    # 6. onnxruntime provider rewrite check
    from arc_b580_compat.ort_shim import rewrite_providers

    rewritten = rewrite_providers(
        [("CUDAExecutionProvider", {"device_id": 0}), "CPUExecutionProvider"],
        ["DmlExecutionProvider", "CPUExecutionProvider"],
    )
    assert rewritten == ["DmlExecutionProvider", "CPUExecutionProvider"], f"Unexpected ORT rewrite: {rewritten}"
    results["onnxruntime_rewrite"] = {"rewritten_providers": rewritten, "ok": True}

    # 7. Real HuggingFace transformers LlamaForCausalLM BF16 + PagedAdamW8bit training
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(42)
    cfg = LlamaConfig(
        vocab_size=2048,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
        use_cache=False,
    )
    llama = LlamaForCausalLM(cfg).to("cuda")
    opt = bnb.optim.PagedAdamW8bit(llama.parameters(), lr=1e-3, weight_decay=0.01)

    input_ids = torch.randint(0, cfg.vocab_size, (8, 64), device="cuda")
    total_toks_per_step = input_ids.numel()

    torch.cuda.reset_peak_memory_stats()
    llama.train()
    losses = []
    step_ms = []
    for step in range(20):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = llama(input_ids=input_ids, labels=input_ids)
            loss = out.loss
        loss.backward()
        opt.step()
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) * 1000.0
        losses.append(float(loss.item()))
        if step >= 5:
            step_ms.append(dt)

    steady_ms = sum(step_ms) / len(step_ms)
    toks_s = total_toks_per_step / (steady_ms / 1000.0)
    peak_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
    assert losses[-1] < losses[0] * 0.4, f"Llama training did not converge: {losses[0]} -> {losses[-1]}"

    results["transformers_llama_bf16"] = {
        "params": sum(p.numel() for p in llama.parameters()),
        "steps": 20,
        "loss_start": round(losses[0], 4),
        "loss_end": round(losses[-1], 4),
        "steady_step_ms": round(steady_ms, 2),
        "tokens_per_sec": round(toks_s, 1),
        "peak_vram_mb": round(peak_mb, 1),
    }

    results["result"] = "pass"
    out_file = Path(__file__).resolve().parent / "verify-v0.6-compat.json"
    out_file.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(results, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
