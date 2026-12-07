"""Offline reconstruction benchmark on neutral synthetic inspection summaries.

Predict a descriptive workload measurement, not task returns or actions.
Missing measurements stay unknown in the source data; predictions are used
solely to quantify reconstruction error. No runtime model is exported.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from rl_bt.inspection_grouped_dataset import FEATURES, PROFILES, read_splits, sha256


INPUTS = ("initial_energy", "entry_energy", "early_log_lr", "mean_reward", "legal_count")
TARGET = "mean_task_energy"
SEEDS = (15113, 15117, 15119)
EPOCHS = 24
CASES = {"complete": 0., "missing_25": .25, "missing_50": .50, "missing_all": 1.}


def extract(split):
    # No return label (final_points) or policy-derived action score is read.
    x = split.public_features[..., [FEATURES.index(k) for k in INPUTS]]
    y = split.public_features[..., FEATURES.index(TARGET)]
    return x, y


def masked_features(x, known, mean, scale):
    known = np.broadcast_to(known, x.shape)
    standardized = np.where(known, (x-mean)/scale, 0.)
    return np.concatenate((standardized, known), axis=-1).astype(np.float32)


def mask(x, rate, rng):
    # Both rows of a layout share one missingness draw.
    return rng.random((len(x), 1, x.shape[-1])) >= rate


def model():
    return nn.Sequential(nn.Linear(2*len(INPUTS), 48), nn.SiLU(), nn.Linear(48, 32),
                         nn.SiLU(), nn.Linear(32, 1), nn.Flatten(-2))


def fit(x, y, validation, mean, scale, target_mean, target_std, seed, augmented):
    torch.manual_seed(seed)
    net = model()
    opt = torch.optim.AdamW(net.parameters(), lr=.002)
    rng = np.random.default_rng(seed+1000)
    order_rng = np.random.default_rng(seed+2000)
    vx, vy = validation
    best = (float("inf"), None, None)
    updates = 0
    for epoch in range(EPOCHS):
        rates = rng.choice((0., .25, .50), (len(x), 1, 1)) if augmented else 0.
        tx = torch.from_numpy(masked_features(x, mask(x, rates, rng), mean, scale))
        ty = torch.from_numpy(((y-target_mean)/target_std).astype(np.float32))
        net.train()
        order = order_rng.permutation(len(x))
        for start in range(0, len(x), 256):
            ids = order[start:start+256]
            loss = (net(tx[ids])-ty[ids]).square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            updates += 1
        net.eval()
        with torch.inference_mode():
            error = (net(vx)-vy).square().mean().item()
        if error < best[0]:
            best = (error, epoch+1, {k: t.detach().clone() for k, t in net.state_dict().items()})
    net.load_state_dict(best[2])
    return net.eval(), dict(validation_mse=best[0], best_epoch=best[1], optimizer_updates=updates)


def grouped_ci(delta):
    rng = np.random.default_rng(15188)
    draws = np.array([rng.choice(delta, len(delta), replace=True).mean() for _ in range(1500)])
    return np.quantile(draws, (.025, .975)).tolist()


@torch.inference_mode()
def compare(nets, x, y, known, mean, scale, target_mean, target_std):
    tx = torch.from_numpy(masked_features(x, known, mean, scale))
    errors = {}
    for name, models in nets.items():
        estimates = np.stack([m(tx).numpy()*target_std+target_mean for m in models])
        errors[name] = estimates-y
    # Reduce the paired rows and random initializations before resampling layouts.
    absolute = {name: np.abs(err).mean((0, 2)) for name, err in errors.items()}
    delta = absolute["augmented"]-absolute["complete_training"]
    return dict(layouts=len(x), observed_fraction=float(known.mean()),
                train_mean_baseline_mae=float(np.abs(y-target_mean).mean()),
                mae={name: float(err.mean()) for name, err in absolute.items()},
                rmse={name: float(np.sqrt((err**2).mean())) for name, err in errors.items()},
                augmented_minus_complete_mae=float(delta.mean()), paired_layout_ci95=grouped_ci(delta))


def run(folder):
    manifest = folder/"manifest.json"
    digest = sha256(manifest)
    if json.loads(manifest.read_text())["scope"] != "synthetic neutral inspection":
        raise ValueError("This benchmark requires the neutral synthetic dataset")
    source = {p: read_splits(folder, p) for p in PROFILES}
    groups = {}
    for splits in source.values():
        for name, split in splits.items():
            ids = set(split.layout_id.tolist())
            if any(ids & other for key, other in groups.items() if key != name):
                raise ValueError("Overlapping layout folds")
            groups.setdefault(name, set()).update(ids)
    datasets = {p: {k: extract(v) for k, v in splits.items()} for p, splits in source.items()}
    def pool(name):
        return tuple(np.concatenate(v) for v in zip(*(datasets[p][name] for p in PROFILES), strict=True))
    x, y = pool("train")
    vx, vy = pool("dev")
    mean, scale = x.mean((0, 1)), x.std((0, 1)).clip(1e-6)
    target_mean, target_std = float(y.mean()), max(float(y.std()), 1e-6)
    # Same fixed mixed validation inputs for both training arms.
    rng = np.random.default_rng(15171)
    vm = mask(vx, rng.choice((0., .25, .5), (len(vx), 1, 1)), rng)
    validation = (torch.from_numpy(masked_features(vx, vm, mean, scale)),
                  torch.from_numpy(((vy-target_mean)/target_std).astype(np.float32)))
    nets, stats = {}, {}
    for name, augmented in (("complete_training", False), ("augmented", True)):
        nets[name], stats[name] = [], []
        for seed in SEEDS:
            net, meta = fit(x, y, validation, mean, scale, target_mean, target_std, seed, augmented)
            nets[name].append(net)
            stats[name].append(dict(seed=seed, **meta))
            print(name, seed, meta, flush=True)
    reports = {}
    for i, p in enumerate(PROFILES):
        tx, ty = datasets[p]["test"]
        reports[p] = {name: compare(nets, tx, ty, mask(tx, rate, np.random.default_rng(15199+i*100+j)),
                                   mean, scale, target_mean, target_std)
                      for j, (name, rate) in enumerate(CASES.items())}
    if sha256(manifest) != digest:
        raise ValueError("Dataset manifest changed during benchmark")
    return dict(schema="inspection_measurement_robustness_v1",
                scope="offline neutral measurement reconstruction, no decision or control model",
                dataset_manifest_sha256=digest, source_sha256=sha256(Path(__file__)),
                inputs=INPUTS, target=TARGET, seeds=SEEDS, epochs=EPOCHS,
                train_layouts=len(x), validation_layouts=len(vx), training=stats, test=reports)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    result = run(args.dataset)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    main()
