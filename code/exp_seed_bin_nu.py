"""Evaluate field and wall-Nu errors for all public seed checkpoints."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
NC = Path.home() / "nc_run"
sys.path.insert(0, str(NC / "p4"))
from common import UNet  # noqa: E402


DTP = 1.2
EPS_BINS = [(0.2, 0.6), (0.6, 1.0), (1.0, 1.3), (1.3, 1.6), (1.6, 1.9)]
SOURCE_STD = np.array(
    [0.052566178143024445, 0.05272868648171425, 0.1583099067211151, 0.020859433338046074],
    dtype=np.float32,
).reshape(1, 4, 1, 1)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_pairs() -> tuple[torch.Tensor, torch.Tensor, np.ndarray]:
    archive = np.load(NC / "p2" / "pairs600_fixedp.npz", allow_pickle=True)
    x = torch.tensor(archive["X"], dtype=torch.float32)
    y = torch.tensor(archive["Y"], dtype=torch.float32)
    eps = np.array([row["eps"] for row in json.loads(str(archive["meta"]))], dtype=np.float32)
    return x, y, eps


def wall_flux(theta: torch.Tensor, points: int = 6) -> tuple[torch.Tensor, torch.Tensor]:
    n = theta.shape[-1]
    xw = np.arange(points) * (1.0 / (n - 1))
    weights = np.linalg.solve(np.vander(xw, points, increasing=True).T, np.eye(points)[1])
    w = torch.tensor(weights, dtype=torch.float32, device=theta.device)
    left = -(theta[:, :, :points] * w).sum(-1)
    right = (theta[:, :, -points:].flip(-1) * w).sum(-1)
    return left, right


def wall_error(pred: torch.Tensor, target: torch.Tensor, points: int) -> torch.Tensor:
    pred_flux = wall_flux(pred, points)
    target_flux = wall_flux(target, points)
    errors = []
    for left, right in zip(pred_flux, target_flux):
        errors.append(
            (left.mean(1) - right.mean(1)).abs().mean()
            / right.mean(1).abs().mean()
        )
    return torch.stack(errors).mean()


def predict(checkpoint_path: Path, x: torch.Tensor, eps: np.ndarray, kind: str) -> torch.Tensor:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    net = UNet(4, 32).to(DEVICE)
    net.load_state_dict(checkpoint["sd"])
    net.eval()
    scale = checkpoint["sD"]
    scale = (
        torch.as_tensor(scale, dtype=torch.float32, device=DEVICE).reshape(1, 4, 1, 1)
        if np.asarray(scale).size == 4
        else float(scale)
    )
    inputs = (x / torch.tensor(SOURCE_STD)).to(DEVICE)
    outputs = []
    with torch.no_grad():
        for start in range(0, len(inputs), 64):
            outputs.append((net(inputs[start : start + 64]) * scale).cpu())
    correction = torch.cat(outputs)
    eps_t = torch.tensor(eps).view(-1, 1, 1, 1)
    if kind == "plain":
        return x + (eps_t / DTP) * correction
    return x + eps_t * correction


def group_metrics(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: np.ndarray,
) -> dict[str, float]:
    pred = prediction[mask].to(DEVICE)
    truth = target[mask].to(DEVICE)
    channel = torch.sqrt(
        ((pred - truth) ** 2).sum(dim=(0, 2, 3))
        / (truth**2).sum(dim=(0, 2, 3))
    )
    metrics = {
        "channel_mean": float(channel.mean().cpu()),
    }
    for points in (4, 6, 8, 10):
        metrics[f"nu_{points}"] = float(wall_error(pred[:, 2], truth[:, 2], points).cpu())
    metrics["nu_both"] = metrics["nu_6"]
    return metrics


def summarize(rows: list[dict[str, float]]) -> dict:
    return {
        key: {
            "mean": float(np.mean([row[key] for row in rows])),
            "min": float(np.min([row[key] for row in rows])),
            "max": float(np.max([row[key] for row in rows])),
            "values": [float(row[key]) for row in rows],
        }
        for key in rows[0]
    }


def main() -> None:
    x, y, eps = load_pairs()
    runs: dict[str, list[dict[str, float]]] = {
        "plain_rescaled": [],
        "prior": [],
        "wall_flux": [],
    }
    for seed in range(3):
        runs["plain_rescaled"].append(
            group_metrics(
                predict(NC / "p7" / "seed_sweep" / f"pub_plain_s{seed}.pt", x, eps, "plain"),
                y,
                np.ones(len(eps), dtype=bool),
            )
        )
        runs["prior"].append(
            group_metrics(
                predict(NC / "p7" / "seed_sweep" / f"pub_prior_s{seed}.pt", x, eps, "prior"),
                y,
                np.ones(len(eps), dtype=bool),
            )
        )
        runs["wall_flux"].append(
            group_metrics(
                predict(NC / "p7" / "seed_sweep" / f"pub_flux_s{seed}.pt", x, eps, "prior"),
                y,
                np.ones(len(eps), dtype=bool),
            )
        )

    result = {"n": int(len(eps)), "bins": {}, "overall": {}}
    floor = group_metrics(x, y, np.ones(len(eps), dtype=bool))
    result["overall"]["return_X"] = floor
    for key, rows in runs.items():
        result["overall"][key] = summarize(rows)

    for lo, hi in EPS_BINS:
        mask = (eps >= lo) & (eps <= hi if hi == EPS_BINS[-1][1] else eps < hi)
        name = f"{lo:.1f}-{hi:.1f}"
        result["bins"][name] = {"n": int(mask.sum())}
        result["bins"][name]["return_X"] = group_metrics(x, y, mask)
        for kind in runs:
            rows = []
            for seed in range(3):
                checkpoint = {
                    "plain_rescaled": f"pub_plain_s{seed}.pt",
                    "prior": f"pub_prior_s{seed}.pt",
                    "wall_flux": f"pub_flux_s{seed}.pt",
                }[kind]
                pred_kind = "plain" if kind == "plain_rescaled" else "prior"
                rows.append(
                    group_metrics(
                        predict(NC / "p7" / "seed_sweep" / checkpoint, x, eps, pred_kind),
                        y,
                        mask,
                    )
                )
            result["bins"][name][kind] = summarize(rows)

    output = ROOT / "论文" / "seed_bin_nu.json"
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
