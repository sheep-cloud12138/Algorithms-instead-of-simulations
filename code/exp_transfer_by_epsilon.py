"""Evaluate contrast-dependent field and wall-Nu errors from stored checkpoints."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_flux_stencil10_np as ev


ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "论文"
PUB = ROOT / "tmp" / "wsl_recovered" / "home" / "wjh" / "nc_run" / "pub"
CKPT = ROOT / "tmp" / "wsl_recovered" / "home" / "wjh" / "nc_run" / "p7"
BINS = [(0.2, 0.6), (0.6, 1.0), (1.0, 1.3), (1.3, 1.6), (1.6, 1.9)]
SCALE = np.array(
    [0.052566174417734146, 0.05272869020700455, 0.15830989181995392, 0.020859437063336372],
    dtype=np.float32,
).reshape(1, 4, 1, 1)


def predict(name: str, x: np.ndarray) -> np.ndarray:
    checkpoint = ev.load_pt(CKPT / "pub_nets.pt")[name]
    target_scale = np.asarray(checkpoint["sD"], dtype=np.float32)
    target_scale = (
        target_scale.reshape(1, 4, 1, 1) if target_scale.size == 4 else float(target_scale)
    )
    correction = np.empty_like(x)
    for start in range(0, len(x), 8):
        correction[start : start + 8] = ev.unet(
            x[start : start + 8] / SCALE, checkpoint["sd"]
        ) * target_scale
    return correction.astype(np.float64)


def group_metrics(
    x: np.ndarray,
    y: np.ndarray,
    eps: np.ndarray,
    predictions: dict[str, np.ndarray],
) -> dict:
    out = {}
    for lo, hi in BINS:
        mask = (eps >= lo) & (eps <= hi if hi == BINS[-1][1] else eps < hi)
        group = {}
        target_flux = ev.wall_flux(y[mask, 2].astype(np.float64), 6)
        for name, prediction in {"return_X": x, **predictions}.items():
            prediction_group = prediction[mask]
            theta_group = prediction_group[:, 2]
            field = np.linalg.norm(
                theta_group - y[mask, 2], axis=(1, 2)
            ) / np.linalg.norm(y[mask, 2], axis=(1, 2))
            channel_error = np.sqrt(
                ((prediction_group - y[mask]) ** 2).sum(axis=(0, 2, 3))
                / (y[mask] ** 2).sum(axis=(0, 2, 3))
            )
            pred_flux = ev.wall_flux(theta_group.astype(np.float64), 6)
            wall_errors = [
                float(
                    np.abs(pred_flux[index].mean(1) - target_flux[index].mean(1)).mean()
                    / np.abs(target_flux[index].mean(1)).mean()
                )
                for index in (0, 1)
            ]
            group[name] = {
                "channel_mean": float(channel_error.mean()),
                "field_mean": float(field.mean()),
                "field_median": float(np.median(field)),
                "nu_both_mean": float(np.mean(wall_errors)),
            }
        out[f"{lo:.1f}-{hi:.1f}"] = {"n": int(mask.sum()), **group}
    return out


def aggregate_metrics(
    x: np.ndarray,
    y: np.ndarray,
    eps: np.ndarray,
    predictions: dict[str, np.ndarray],
) -> dict:
    out = {}
    for label, mask in (
        ("all", np.ones(len(eps), dtype=bool)),
        ("interp", eps <= 1.3),
        ("extrap", eps > 1.3),
    ):
        target_flux = ev.wall_flux(y[mask, 2].astype(np.float64), 6)
        group = {"n": int(mask.sum())}
        for name, prediction in {"return_X": x, **predictions}.items():
            prediction_group = prediction[mask]
            channel_error = np.sqrt(
                ((prediction_group - y[mask]) ** 2).sum(axis=(0, 2, 3))
                / (y[mask] ** 2).sum(axis=(0, 2, 3))
            )
            pred_flux = ev.wall_flux(prediction_group[:, 2].astype(np.float64), 6)
            wall_errors = [
                float(
                    np.abs(pred_flux[index].mean(1) - target_flux[index].mean(1)).mean()
                    / np.abs(target_flux[index].mean(1)).mean()
                )
                for index in (0, 1)
            ]
            group[name] = {
                "channel_mean": float(channel_error.mean()),
                "nu_both_mean": float(np.mean(wall_errors)),
            }
        out[label] = group
    return out


def main() -> None:
    archive = np.load(ROOT / "data_public" / "pairs600_fixedp.npz", allow_pickle=True)
    x = archive["X"].astype(np.float32)
    y = archive["Y"].astype(np.float32)
    eps = np.array([row["eps"] for row in json.loads(str(archive["meta"]))], dtype=np.float64)

    plain_correction = predict("pub_naive", x)
    prior_correction = predict("pub_prior", x)
    predictions = {
        "plain": x.astype(np.float64) + plain_correction,
        "plain_rescaled": x.astype(np.float64)
        + eps[:, None, None, None] / 1.2 * plain_correction,
        "prior": x.astype(np.float64) + eps[:, None, None, None] * prior_correction,
    }
    result = group_metrics(x, y, eps, predictions)
    overall = aggregate_metrics(x, y, eps, predictions)
    output = PAPER / "transfer_by_epsilon.json"
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    overall_output = PAPER / "transfer_by_epsilon_overall.json"
    overall_output.write_text(json.dumps(overall, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(json.dumps(overall, indent=2))


if __name__ == "__main__":
    main()
