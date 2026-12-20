from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from model import G4Config, G4Model


def load_bin(path: str) -> np.memmap:
    return np.memmap(path, dtype=np.uint16, mode="r")


def get_batch(
    data: np.memmap, batch_size: int, seq_len: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    # random contiguous windows
    max_start = len(data) - seq_len - 1
    if max_start <= 0:
        raise ValueError(f"data too small: {len(data)} tokens for seq_len={seq_len}")
    ix = np.random.randint(0, max_start, size=(batch_size,), dtype=np.int64)
    x = np.stack([data[i : i + seq_len].astype(np.int64) for i in ix])
    y = np.stack([data[i + 1 : i + 1 + seq_len].astype(np.int64) for i in ix])
    return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)


@torch.no_grad()
def estimate_loss(
    model: G4Model,
    data: np.memmap,
    batch_size: int,
    seq_len: int,
    device: torch.device,
    eval_iters: int,
) -> float:
    model.eval()
    losses = []
    for _ in range(eval_iters):
        x, y = get_batch(data, batch_size, seq_len, device)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            out = model(x, y)
        losses.append(float(out["loss"].item()))
    model.train()
    return sum(losses) / len(losses)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--train-bin", default=r"D:\AI\Datasets\shamela-pipeline-out\packed\g4_30m_v1_1\train.bin"
    )
    ap.add_argument(
        "--val-bin", default=r"D:\AI\Datasets\shamela-pipeline-out\packed\g4_30m_v1_1\val.bin"
    )
    ap.add_argument("--out-dir", default=r"D:\AI\models\baligh\g4_30m_smoke")
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-steps", type=int, default=200)
    ap.add_argument("--eval-interval", type=int, default=50)
    ap.add_argument("--eval-iters", type=int, default=20)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--warmup-steps", type=int, default=20)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--save-interval", type=int, default=500)
    args = ap.parse_args(argv)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device(
        args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu"
    )
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        try:
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass

    cfg = G4Config(seq_len=args.seq_len)
    model = G4Model(cfg).to(device)
    n_params = model.num_params()

    train_data = load_bin(args.train_bin)
    val_data = load_bin(args.val_bin)

    opt = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.95)
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    def lr_for(step: int) -> float:
        if step < args.warmup_steps:
            return args.lr * (step + 1) / max(1, args.warmup_steps)
        progress = (step - args.warmup_steps) / max(1, args.max_steps - args.warmup_steps)
        return args.lr * 0.5 * (1.0 + math.cos(math.pi * progress))

    log = []
    t0 = time.time()
    tokens_seen = 0
    best_val = float("inf")
    for step in range(1, args.max_steps + 1):
        lr = lr_for(step - 1)
        for pg in opt.param_groups:
            pg["lr"] = lr
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        t_step = time.time()
        for _ in range(args.grad_accum):
            x, y = get_batch(train_data, args.batch_size, args.seq_len, device)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                out = model(x, y)
                loss = out["loss"] / args.grad_accum
            scaler.scale(loss).backward()
            step_loss += float(loss.item())
            tokens_seen += x.numel()
        scaler.unscale_(opt)
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip).item())
        scaler.step(opt)
        scaler.update()
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt = time.time() - t_step
        toks_per_sec = (args.batch_size * args.seq_len * args.grad_accum) / max(dt, 1e-9)
        row = {
            "step": step,
            "train_loss": step_loss,
            "lr": lr,
            "grad_norm": grad_norm,
            "tokens_per_sec": toks_per_sec,
            "tokens_seen": tokens_seen,
            "ms_step": dt * 1000,
        }
        if step % args.eval_interval == 0 or step == 1 or step == args.max_steps:
            val_loss = estimate_loss(
                model, val_data, args.batch_size, args.seq_len, device, args.eval_iters
            )
            row["val_loss"] = val_loss
            if val_loss < best_val:
                best_val = val_loss
                torch.save({"model": model.state_dict(), "config": cfg.__dict__, "step": step, "val_loss": val_loss}, out_dir / "best.pt")
            print(json.dumps(row, ensure_ascii=False), flush=True)
        else:
            print(json.dumps(row, ensure_ascii=False), flush=True)
        if step % args.save_interval == 0 or step == args.max_steps:
            torch.save({"model": model.state_dict(), "config": cfg.__dict__, "step": step, "tokens_seen": tokens_seen}, out_dir / f"step_{step}.pt")
        log.append(row)

    elapsed = time.time() - t0
    summary = {
        "config": cfg.__dict__,
        "n_params": n_params,
        "n_params_m": round(n_params / 1e6, 3),
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "dtype": args.dtype,
        "train_tokens_total": len(train_data),
        "val_tokens_total": len(val_data),
        "tokens_seen": tokens_seen,
        "elapsed_sec": elapsed,
        "avg_tokens_per_sec": tokens_seen / max(elapsed, 1e-9),
        "best_val_loss": best_val,
        "final_train_loss": log[-1]["train_loss"] if log else None,
        "steps": args.max_steps,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "seq_len": args.seq_len,
    }
    (out_dir / "smoke_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "smoke_log.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in log) + "\n", encoding="utf-8"
    )
    torch.save(
        {"model": model.state_dict(), "config": cfg.__dict__, "summary": summary},
        out_dir / "last.pt",
    )
    print(json.dumps({"summary": summary}, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
