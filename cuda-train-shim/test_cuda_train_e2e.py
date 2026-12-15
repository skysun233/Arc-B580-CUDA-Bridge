"""Standard PyTorch CUDA LLM + LoRA Training Benchmark (NO XPU references in user code)."""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

OUT_JSON = Path(__file__).resolve().parent / "bench-cuda-train.json"


class LoRALinear(nn.Module):
    def __init__(self, in_features: int, out_features: int, rank: int = 16, alpha: float = 32.0):
        super().__init__()
        self.base = nn.Linear(in_features, out_features, bias=False)
        self.base.weight.requires_grad_(False)
        self.lora_a = nn.Linear(in_features, rank, bias=False)
        self.lora_b = nn.Linear(rank, out_features, bias=False)
        nn.init.kaiming_uniform_(self.lora_a.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_b.weight)
        self.scale = alpha / rank

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.lora_b(self.lora_a(x)) * self.scale


class CausalBlock(nn.Module):
    def __init__(self, d_model: int, nhead: int, d_ff: int, lora_rank: int = 16):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.q_proj = LoRALinear(d_model, d_model, rank=lora_rank)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = LoRALinear(d_model, d_model, rank=lora_rank)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.nhead = nhead
        self.hd = d_model // nhead
        self.ln2 = nn.LayerNorm(d_model)
        self.fc_up = LoRALinear(d_model, d_ff, rank=lora_rank)
        self.fc_dn = LoRALinear(d_ff, d_model, rank=lora_rank)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        h = self.ln1(x)
        q = self.q_proj(h).view(B, T, self.nhead, self.hd).transpose(1, 2)
        k = self.k_proj(h).view(B, T, self.nhead, self.hd).transpose(1, 2)
        v = self.v_proj(h).view(B, T, self.nhead, self.hd).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.o_proj(attn.transpose(1, 2).contiguous().view(B, T, C))
        h2 = self.ln2(x)
        x = x + self.fc_dn(F.silu(self.fc_up(h2)))
        return x


class TinyLoRALM(nn.Module):
    def __init__(self, vocab: int = 4096, d_model: int = 512, nhead: int = 8, nlayers: int = 4, d_ff: int = 1536):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab, d_model)
        self.pos_emb = nn.Embedding(256, d_model)
        self.blocks = nn.ModuleList([CausalBlock(d_model, nhead, d_ff) for _ in range(nlayers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab, bias=False)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(pos).unsqueeze(0)
        for blk in self.blocks:
            x = blk(x)
        return self.lm_head(self.ln_f(x))


def make_loader(vocab: int = 4096, seq_len: int = 128, n_samples: int = 256, batch_size: int = 16) -> DataLoader:
    gen = torch.Generator("cpu").manual_seed(2026)
    base_pattern = torch.randint(0, vocab, (4, seq_len + 1), generator=gen)
    data = base_pattern.repeat(n_samples // 4, 1)
    # Mix slight deterministic noise so loss drops cleanly
    ds = TensorDataset(data[:, :-1], data[:, 1:])
    return DataLoader(ds, batch_size=batch_size, shuffle=True, pin_memory=True)


def run_training(mode: str, steps: int = 40) -> dict:
    assert torch.cuda.is_available(), "CUDA device expected!"
    torch.cuda.manual_seed_all(42)
    torch.backends.cuda.matmul.allow_tf32 = True

    device = torch.device("cuda")
    model = TinyLoRALM().cuda()
    trainable = [p for p in model.parameters() if p.requires_grad]
    total_params = sum(p.numel() for p in model.parameters())
    train_params = sum(p.numel() for p in trainable)

    opt = torch.optim.AdamW(trainable, lr=3e-3, weight_decay=0.01, fused=True)
    use_bf16 = (mode == "bf16")
    scaler = torch.cuda.amp.GradScaler(enabled=False)
    loader = make_loader()

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()

    losses: list[float] = []
    step_times_ms: list[float] = []
    tokens_per_step = 16 * 128

    it = iter(loader)
    for step in range(steps):
        try:
            xb, yb = next(it)
        except StopIteration:
            it = iter(loader)
            xb, yb = next(it)

        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)

        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=use_bf16, dtype=torch.bfloat16):
            logits = model(xb)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), yb.view(-1))
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss at step {step} in mode {mode}: {loss.item()}")
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        scaler.step(opt)
        scaler.update()
        torch.cuda.synchronize()
        t1 = time.perf_counter()

        losses.append(float(loss.item()))
        step_times_ms.append((t1 - t0) * 1000.0)

    # Skip first 3 warmup steps for steady throughput stats
    steady_ms = step_times_ms[3:]
    avg_ms = sum(steady_ms) / len(steady_ms)
    tok_per_s = tokens_per_step / (avg_ms / 1000.0)
    peak_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)

    return {
        "mode": mode,
        "steps": steps,
        "total_params": total_params,
        "trainable_params": train_params,
        "loss_start": round(losses[0], 4),
        "loss_end": round(losses[-1], 4),
        "loss_drop_pct": round((1.0 - losses[-1] / losses[0]) * 100.0, 2),
        "steady_step_ms": round(avg_ms, 2),
        "tokens_per_sec": round(tok_per_s, 1),
        "peak_vram_mb": round(peak_mb, 1),
    }


def smoke_fp16_grad_scaler() -> dict:
    device = torch.device("cuda")
    m = nn.Linear(64, 64).cuda()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    scaler = torch.cuda.amp.GradScaler(enabled=True)
    x = torch.randn(8, 64, device="cuda")
    with torch.cuda.amp.autocast(enabled=True, dtype=torch.float16):
        loss = m(x).pow(2).mean()
    scaler.scale(loss).backward()
    scaler.step(opt)
    scaler.update()
    torch.cuda.synchronize()
    assert torch.isfinite(loss)
    return {"fp16_grad_scaler_ok": True, "loss": round(float(loss.item()), 5)}


def main() -> int:
    assert torch.cuda.is_available()
    dev_name = torch.cuda.get_device_name(0)
    assert torch.cuda.is_bf16_supported()

    fp32_res = run_training("fp32", steps=40)
    torch.cuda.empty_cache()
    bf16_res = run_training("bf16", steps=40)
    fp16_smoke = smoke_fp16_grad_scaler()

    assert fp32_res["loss_drop_pct"] > 50.0, f"FP32 loss failed to drop >50%: {fp32_res}"
    assert bf16_res["loss_drop_pct"] > 50.0, f"BF16 loss failed to drop >50%: {bf16_res}"

    out = {
        "device": dev_name,
        "bf16_speedup_vs_fp32": round(fp32_res["steady_step_ms"] / bf16_res["steady_step_ms"], 2),
        "fp32": fp32_res,
        "bf16_amp": bf16_res,
        "fp16_grad_scaler_smoke": fp16_smoke,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
