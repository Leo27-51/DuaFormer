"""Train DuaFormer using the selected main-benchmark configurations."""
import argparse
import csv
import functools
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

from model import DuaFormer

SETTINGS = json.loads(Path(__file__).with_name("settings.json").read_text())
HORIZONS = (96, 192, 336, 720)
SEEDS = (2021, 2022, 2023)


def dataset(root, cfg, device, smoke=False):
    if smoke:
        a, b = 1152, 1920
        data = np.random.default_rng(42).normal(size=(2688, cfg.enc_in))
    else:
        path = root / cfg.file
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. See README.md for --data-root.")
        with path.open("rb") as f:
            digest = hashlib.sha256()
            for chunk in iter(lambda: f.read(2**20), b""):
                digest.update(chunk)
        if digest.hexdigest() != cfg.sha256:
            raise ValueError(f"Unexpected dataset hash for {path}. Check the version and line endings.")
        df = pd.read_csv(path, header=None if cfg.dataset == "Solar" else "infer")
        if cfg.dataset != "Solar":
            df.pop("date")
            df = df[[k for k in df if k != "OT"] + ["OT"]]
        data = df.values
        a, b = int(len(data) * .7), len(data) - int(len(data) * .2)
    if data.shape[1] != cfg.enc_in or not np.isfinite(data).all():
        raise ValueError("Unexpected data shape or missing values")
    data = StandardScaler().fit(data[:a]).transform(data)
    return torch.as_tensor(data, dtype=torch.float32, device=device), a, b


def windows(series, cfg):
    x, a, b = series
    h = cfg.pred_len
    indices = torch.arange(len(x), device=x.device)
    train = indices[96:a-h+1]
    valid = indices[a:b-h+1]
    test = indices[b:len(x)-h+1]
    if len(train) < cfg.batch_size or min(len(valid), len(test)) == 0:
        raise ValueError("Insufficient windows")
    history = indices[:96] - 96
    ahead = indices[:h]

    def batches(starts):
        for idx in starts.split(cfg.batch_size):
            yield x[idx[:, None] + history], x[idx[:, None] + ahead]
    return train, valid, test, batches


@torch.no_grad()
def evaluate(net, batches):
    net.eval()
    total = torch.zeros(2, device=next(net.parameters()).device, dtype=torch.float64)
    count = 0
    for x, y in batches:
        delta = net(x, None, None, None) - y
        total[0] += delta.square().sum(dtype=torch.float64)
        total[1] += delta.abs().sum(dtype=torch.float64)
        count += delta.numel()
    return (total / count).tolist()


@torch.no_grad()
def refit(net, batches, penalty):
    """Solve for the change from the validation checkpoint, using training windows only."""
    net.eval()
    layer = net.projector
    old = torch.cat([layer.weight.T, layer.bias[None]], 0).contiguous()
    gram = old.new_zeros((len(old), len(old)), dtype=torch.float64)
    rhs = torch.zeros_like(old, dtype=torch.float64)
    n = 0
    for x, y in batches:
        if net.use_norm:
            mean = x.mean(1, keepdim=True)
            std = ((x - mean).var(1, keepdim=True, unbiased=False) + 1e-5).sqrt()
            x, y = (x - mean) / std, y - mean
        z = net.encoder(net.embedding(x, None), attn_mask=None)[0]
        design = torch.cat([z, torch.ones_like(z[:, :, :1])], 2).flatten(0, 1)
        if net.use_norm:
            design = design * std.transpose(1, 2).flatten(0, 1)
        target = y.transpose(1, 2).flatten(0, 1)
        tf32 = torch.backends.cuda.matmul.allow_tf32
        try:
            torch.backends.cuda.matmul.allow_tf32 = False
            gram += design.T @ design
            rhs += design.T @ (target - design @ old)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = tf32
        n += len(design)
    identity = torch.eye(len(old), device=old.device)
    new = (old + torch.linalg.solve(gram / n + penalty * identity, rhs / n)).float()
    layer.weight.copy_(new[:-1].T)
    layer.bias.copy_(new[-1])


def network(cfg, device):
    net = DuaFormer.Model(cfg).to(device)
    for layer in net.encoder.attn_layers:
        layer.compute_mask = functools.lru_cache(1)(layer.compute_mask)
    return net


def run(cfg, series, output, smoke=False):
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    device = series[0].device
    train, valid, test, batches = windows(series, cfg)
    net = network(cfg, device)
    optimizer = getattr(torch.optim, cfg.optimizer)(
        net.parameters(), lr=cfg.lr, weight_decay=getattr(cfg, "weight_decay", 0.0),
        fused=True if device.type == "cuda" else None)
    best = math.inf
    key = f"DuaFormer_{cfg.dataset}_{cfg.pred_len}_{cfg.seed}"
    output.mkdir(exist_ok=True, parents=True)
    ck = output / (key + ".pt")
    record = output / (key + ".json")
    if ck.exists() or record.exists():
        raise FileExistsError(f"{key} exists. Use a new --output directory.")
    bs = cfg.batch_size
    for epoch in range(1, cfg.epochs + 1):
        net.train()
        for group in optimizer.param_groups:
            group["lr"] = cfg.lr * cfg.lr_factor ** max(0, epoch - 2)
        ids = torch.randperm(len(train), device=device)[:len(train)//bs*bs] + 96
        for x, y in batches(ids):
            optimizer.zero_grad(set_to_none=True)
            err = net(x, None, None, None) - y
            loss = err.square().mean()
            if hasattr(cfg, "mae_weight"):
                loss = loss + cfg.mae_weight * err.abs().mean()
            loss.backward()
            optimizer.step()
            if smoke:
                break
        val, _ = evaluate(net, batches(valid))
        if not math.isfinite(val):
            raise FloatingPointError("Nonfinite validation error")
        print(key, "epoch", epoch, "val", val, flush=True)
        if val < best:
            best, best_epoch = val, epoch
            torch.save(net.state_dict(), ck)
        if epoch - best_epoch >= cfg.patience:
            break
    net.load_state_dict(torch.load(ck, weights_only=True, map_location=device))
    penalty = cfg.penalty[str(cfg.pred_len)]
    if penalty is not None:
        refit(net, batches(train), penalty)
        torch.save(net.state_dict(), ck)
    val, _ = evaluate(net, batches(valid))
    mse, mae = evaluate(net, batches(test))
    result = dict(config=vars(cfg), smoke=smoke, best_epoch=best_epoch,
                  checkpoint_val_mse=best, final_val_mse=val, mse=mse, mae=mae,
                  windows=[len(train), len(valid), len(test)])
    record.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print("SMOKE" if smoke else "TEST", key, mse, mae, flush=True)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", choices=SETTINGS, default="Exchange")
    ap.add_argument("--horizon", type=int, choices=HORIZONS, default=96)
    ap.add_argument("--seed", type=int, default=2021)
    ap.add_argument("--all", action="store_true", help="Run all 60 configurations")
    ap.add_argument("--smoke", action="store_true", help="One CPU update on synthetic input")
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--data-root", type=Path, default=Path("data"))
    ap.add_argument("--output", type=Path, default=Path("outputs"))
    args = ap.parse_args()
    if args.smoke and args.all:
        ap.error("--smoke and --all are mutually exclusive")
    if args.smoke:
        args.device = "cpu"
        args.output = args.output / "smoke"
    if args.device == "cuda" and not torch.cuda.is_available():
        ap.error("CUDA unavailable")
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    results = []
    for name in SETTINGS if args.all else [args.dataset]:
        cfg = SimpleNamespace(dataset=name, **SETTINGS[name])
        if args.smoke:
            cfg.d_model, cfg.d_ff, cfg.batch_size, cfg.epochs = 32, 32, 2, 1
            cfg.enc_in, cfg.pred_len, cfg.seed = 8, 96, args.seed
            cfg.penalty = {"96": 0.01}
        data = dataset(args.data_root, cfg, args.device, args.smoke)
        for h in HORIZONS if args.all else [96 if args.smoke else args.horizon]:
            values = []
            for seed in SEEDS if args.all else [args.seed]:
                cfg.pred_len, cfg.seed = h, seed
                values.append(run(cfg, data, args.output, args.smoke))
            if args.all:
                row = [name, h]
                for metric in ("mse", "mae"):
                    scores = [r[metric] for r in values]
                    row.extend([statistics.mean(scores), statistics.stdev(scores)])
                results.append(row)
    if args.all:
        with (args.output / "summary.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["dataset", "horizon", "mse", "mse_sd", "mae", "mae_sd"])
            writer.writerows(results)


if __name__ == "__main__":
    main()
