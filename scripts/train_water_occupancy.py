"""Train the small conditional occupancy decoder on synthetic vertical profiles."""

import numpy as np
import torch
from torch import nn
from occnet.bev.occupancy import WEIGHTS, features


def generate(seed, n):
    rng = np.random.default_rng(seed)
    solid = rng.random(n) < 0.45
    surface = rng.uniform(-0.25, 0.65, n)
    top = rng.uniform(0.12, 1.55, n)
    bottom = rng.uniform(0, 0.85, n) * top
    # Visible solid faces may be partially submerged or occluded.
    points = np.where(
        solid[:, None],
        rng.uniform(bottom[:, None], top[:, None], (n, 32)),
        rng.normal(surface[:, None], rng.uniform(0.005, 0.06, (n, 1)), (n, 32)),
    )
    points += rng.normal(0, 0.025, points.shape) + rng.normal(0, 0.025, (n, 1))
    points[:, 0:2] += rng.normal(0, 0.3, (n, 2))
    low, mid, high = np.quantile(points, [0.1, 0.5, 0.9], axis=1)
    water = np.clip(rng.normal(np.where(solid, 0.17, 0.91), 0.20), 0, 1)
    q = np.where(rng.random(n) < 0.5, rng.uniform(-0.3, 1.5, n), rng.normal(mid, 0.11))
    label = np.where(
        solid, 2 * ((q >= 0) & (q <= top)), (abs(q - surface) < 0.075).astype(int)
    )
    return torch.from_numpy(features(low, mid, high, water, q)), torch.from_numpy(label)


def main():
    torch.set_num_threads(2)
    torch.manual_seed(310)
    x, y = generate(11, 90000)
    model = nn.Sequential(
        nn.Linear(7, 24), nn.ReLU(), nn.Linear(24, 16), nn.ReLU(), nn.Linear(16, 3)
    )
    opt = torch.optim.Adam(model.parameters(), lr=0.006)
    for _ in range(1800):
        idx = torch.randint(len(y), (512,))
        loss = nn.functional.cross_entropy(model(x[idx]), y[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
    x, y = generate(22, 10000)
    print(
        "synthetic confusion (rows=true)",
        torch.bincount(3 * y + model(x).argmax(1), minlength=9).reshape(3, 3),
    )
    weights = {}
    for i, layer in enumerate(model[::2]):
        weights[f"w{i}"] = layer.weight.detach().numpy()
        weights[f"b{i}"] = layer.bias.detach().numpy()
    np.savez(WEIGHTS, **weights)


if __name__ == "__main__":
    main()
