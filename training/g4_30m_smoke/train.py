from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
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


def _estimate_ckpt_bytes(obj) -> int:
    if isinstance(obj, torch.Tensor):
        return obj.numel() * obj.element_size()
    if isinstance(obj, np.ndarray):
        return obj.nbytes
    if isinstance(obj, dict):
        return sum(_estimate_ckpt_bytes(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(_estimate_ckpt_bytes(v) for v in obj)
    return 0


def _prune_step_checkpoints(out_dir: Path, keep: int) -> None:
    files: list[tuple[int, Path]] = []
    for p in out_dir.glob("step_*.pt"):
        parts = p.stem.split("_")
        if len(parts) == 2 and parts[1].isdigit():
            files.append((int(parts[1]), p))
    files.sort()
    for _, old in files[:-keep] if keep > 0 else files:
        old.unlink()
        print(json.dumps({"pruned_checkpoint": str(old)}, ensure_ascii=False), flush=True)


def save_ckpt(
    path: Path,
    *,
    model,
    opt,
    scaler,
    cfg,
    step,
    tokens_seen,
    best_val,
    args,
    log_path: Path,
    min_free_bytes: int = 0,
) -> None:
    ckpt = {
        "model": model.state_dict(),
        "optimizer": opt.state_dict(),
        "scaler": scaler.state_dict(),
        "config": cfg.__dict__,
        "step": step,
        "tokens_seen": tokens_seen,
        "best_val": best_val,
        "args": vars(args),
        "rng_python": random.getstate(),
        "rng_numpy": np.random.get_state(),
        "rng_torch": torch.get_rng_state(),
        "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "log_path": str(log_path),
    }
    estimated = _estimate_ckpt_bytes(ckpt)
    if min_free_bytes > 0:
        free = shutil.disk_usage(path.parent).free
        if free < estimated + min_free_bytes:
            raise RuntimeError(
                f"insufficient free space for {path.name}: free={free / 2**30:.2f}GB "
                f"need={(estimated + min_free_bytes) / 2**30:.2f}GB"
            )
    tmp = path.with_name(path.name + ".tmp")
    try:
        with open(tmp, "wb") as f:
            torch.save(ckpt, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def load_ckpt(path: Path, *, model, opt, scaler, device: torch.device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    if "optimizer" in ckpt:
        opt.load_state_dict(ckpt["optimizer"])
    if "scaler" in ckpt and ckpt["scaler"] is not None:
        scaler.load_state_dict(ckpt["scaler"])
    if "rng_python" in ckpt:
        random.setstate(ckpt["rng_python"])
    if "rng_numpy" in ckpt:
        np.random.set_state(ckpt["rng_numpy"])
    if "rng_torch" in ckpt and ckpt["rng_torch"] is not None:
        rt = ckpt["rng_torch"]
        if isinstance(rt, torch.Tensor):
            rt = rt.detach().cpu().to(dtype=torch.uint8)
        torch.set_rng_state(rt)
    if device.type == "cuda" and ckpt.get("rng_cuda"):
        rc = ckpt["rng_cuda"]
        if isinstance(rc, (list, tuple)):
            rc = [t.detach().cpu().to(dtype=torch.uint8) if isinstance(t, torch.Tensor) else t for t in rc]
        torch.cuda.set_rng_state_all(rc)
    return ckpt


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-bin", default=r"D:\AI\Datasets\shamela-pipeline-out\packed\g4_30m_v1_1\train.bin")
    ap.add_argument("--val-bin", default=r"D:\AI\Datasets\shamela-pipeline-out\packed\g4_30m_v1_1\val.bin")
    ap.add_argument("--out-dir", default=r"D:\AI\models\baligh\g4_30m_smoke")
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-steps", type=int, default=200)
    ap.add_argument("--stop-step", type=int, default=0, help="0 = use max-steps")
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
    ap.add_argument("--min-free-gb", type=float, default=1.0, help="Refuse checkpoint saves with less than size + this headroom free")
    ap.add_argument("--max-step-checkpoints", type=int, default=0, help="Keep only N newest step_*.pt files (0 = keep all)")
    ap.add_argument("--resume", default="", help="Path to checkpoint (.pt) to resume from")
    ap.add_argument("--lr-schedule", choices=["cosine", "restart"], default="cosine")
    ap.add_argument("--min-lr", type=float, default=0.0)
    ap.add_argument("--restart-warmup-steps", type=int, default=400)
    ap.add_argument("--restart-peak-lr", type=float, default=1.5e-4)
    ap.add_argument("--restart-from-step", type=int, default=-1, help="-1 = resume start step")
    # model config (defaults = 42M smoke)
    ap.add_argument("--vocab-size", type=int, default=32768)
    ap.add_argument("--d-model", type=int, default=512)
    ap.add_argument("--n-layers", type=int, default=8)
    ap.add_argument("--n-heads", type=int, default=8)
    ap.add_argument("--n-kv-heads", type=int, default=4)
    ap.add_argument("--intermediate-size", type=int, default=1536)
    ap.add_argument("--rope-theta", type=float, default=10000.0)
    ap.add_argument("--rms-norm-eps", type=float, default=1e-5)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--no-tie-embeddings", action="store_true")
    args = ap.parse_args(argv)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        try:
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass

    cfg = G4Config(
        vocab_size=args.vocab_size,
        seq_len=args.seq_len,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        n_kv_heads=args.n_kv_heads,
        intermediate_size=args.intermediate_size,
        rope_theta=args.rope_theta,
        rms_norm_eps=args.rms_norm_eps,
        dropout=args.dropout,
        tie_embeddings=not args.no_tie_embeddings,
    )
    model = G4Model(cfg).to(device)
    n_params = model.num_params()

    train_data = load_bin(args.train_bin)
    val_data = load_bin(args.val_bin)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.95))
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "train_log.jsonl"

    start_step = 1
    tokens_seen = 0
    start_tokens = 0
    best_val = float("inf")
    log: list[dict] = []

    if args.resume:
        ckpt = load_ckpt(Path(args.resume), model=model, opt=opt, scaler=scaler, device=device)
        start_step = int(ckpt.get("step", 0)) + 1
        tokens_seen = int(ckpt.get("tokens_seen", 0))
        start_tokens = tokens_seen
        best_val = float(ckpt.get("best_val", ckpt.get("val_loss", float("inf"))))
        # restore log rows up to the resumed checkpoint and drop rows from any aborted run
        existing = out_dir / "train_log.jsonl"
        if existing.exists():
            kept_lines: list[str] = []
            for line in existing.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except Exception:
                    continue
                if int(row.get("step", 0)) < start_step:
                    kept_lines.append(line)
                    log.append(row)
            existing.write_text("\n".join(kept_lines) + ("\n" if kept_lines else ""), encoding="utf-8")
        print(json.dumps({"resumed_from": args.resume, "start_step": start_step, "tokens_seen": tokens_seen, "best_val": best_val}, ensure_ascii=False), flush=True)

    min_free_bytes = int(args.min_free_gb * 2**30)
    restart_from = (start_step - 1) if args.restart_from_step < 0 else args.restart_from_step

    def lr_for(step: int) -> float:
        if args.lr_schedule == "restart":
            # warm restart: linear warmup then cosine decay to min_lr at max_steps
            if step < restart_from:
                return args.min_lr
            local = step - restart_from
            if local < args.restart_warmup_steps:
                return args.restart_peak_lr * (local + 1) / max(1, args.restart_warmup_steps)
            progress = (local - args.restart_warmup_steps) / max(1, (args.max_steps - restart_from) - args.restart_warmup_steps)
            progress = min(max(progress, 0.0), 1.0)
            return args.min_lr + (args.restart_peak_lr - args.min_lr) * 0.5 * (1.0 + math.cos(math.pi * progress))
        # default cosine
        if step < args.warmup_steps:
            return args.lr * (step + 1) / max(1, args.warmup_steps)
        progress = (step - args.warmup_steps) / max(1, args.max_steps - args.warmup_steps)
        progress = min(max(progress, 0.0), 1.0)
        return args.min_lr + (args.lr - args.min_lr) * 0.5 * (1.0 + math.cos(math.pi * progress))

    t0 = time.time()
    stop_step = args.stop_step if args.stop_step > 0 else args.max_steps
    for step in range(start_step, stop_step + 1):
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
        if step % args.eval_interval == 0 or step == 1 or step == stop_step:
            val_loss = estimate_loss(model, val_data, args.batch_size, args.seq_len, device, args.eval_iters)
            row["val_loss"] = val_loss
            if val_loss < best_val:
                best_val = val_loss
                save_ckpt(out_dir / "best.pt", model=model, opt=opt, scaler=scaler, cfg=cfg, step=step, tokens_seen=tokens_seen, best_val=best_val, args=args, log_path=log_path, min_free_bytes=min_free_bytes)
            print(json.dumps(row, ensure_ascii=False), flush=True)
        else:
            print(json.dumps(row, ensure_ascii=False), flush=True)

        if step % args.save_interval == 0 or step == stop_step:
            save_ckpt(out_dir / f"step_{step}.pt", model=model, opt=opt, scaler=scaler, cfg=cfg, step=step, tokens_seen=tokens_seen, best_val=best_val, args=args, log_path=log_path, min_free_bytes=min_free_bytes)
            save_ckpt(out_dir / "last.pt", model=model, opt=opt, scaler=scaler, cfg=cfg, step=step, tokens_seen=tokens_seen, best_val=best_val, args=args, log_path=log_path, min_free_bytes=min_free_bytes)
            if args.max_step_checkpoints > 0:
                _prune_step_checkpoints(out_dir, args.max_step_checkpoints)
        log.append(row)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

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
        "tokens_this_run": tokens_seen - start_tokens,
        "avg_tokens_per_sec_this_run": (tokens_seen - start_tokens) / max(elapsed, 1e-9),
        "best_val_loss": best_val,
        "final_train_loss": log[-1]["train_loss"] if log else None,
        "steps_completed": stop_step,
        "max_steps_schedule": args.max_steps,
        "lr_schedule": args.lr_schedule,
        "resumed_from": args.resume or None,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "seq_len": args.seq_len,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"summary": summary}, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
