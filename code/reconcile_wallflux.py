"""Recompute wall-Nu metrics from the stored 200-sample test set."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_flux_stencil10_np as ev


def metrics(theta_hat: np.ndarray, theta_true: np.ndarray, points: int = 6) -> dict:
    target_flux = ev.wall_flux(theta_true.astype(np.float64), points)
    pred_flux = ev.wall_flux(theta_hat.astype(np.float64), points)
    out = {}
    for wall, index in (("hot", 0), ("cold", 1)):
        err = np.abs(pred_flux[index].mean(1) - target_flux[index].mean(1)) / np.abs(
            target_flux[index].mean(1)
        )
        out[wall] = {
            "mean": float(err.mean()),
            "median": float(np.median(err)),
            "p90": float(np.percentile(err, 90)),
        }
    both_total = (
        np.abs(pred_flux[0].mean(1) - target_flux[0].mean(1))
        + np.abs(pred_flux[1].mean(1) - target_flux[1].mean(1))
    ) / (np.abs(target_flux[0].mean(1)) + np.abs(target_flux[1].mean(1)))
    wall_avg = 0.5 * (
        np.abs(pred_flux[0].mean(1) - target_flux[0].mean(1))
        / np.abs(target_flux[0].mean(1))
        + np.abs(pred_flux[1].mean(1) - target_flux[1].mean(1))
        / np.abs(target_flux[1].mean(1))
    )
    out["both_total"] = {
        "mean": float(both_total.mean()),
        "median": float(np.median(both_total)),
        "p90": float(np.percentile(both_total, 90)),
    }
    out["both_wallavg"] = {
        "mean": float(wall_avg.mean()),
        "median": float(np.median(wall_avg)),
        "p90": float(np.percentile(wall_avg, 90)),
    }
    signed = (pred_flux[0].mean(1) - target_flux[0].mean(1)) / target_flux[
        0
    ].mean(1) - (pred_flux[1].mean(1) - target_flux[1].mean(1)) / target_flux[
        1
    ].mean(1)
    out["signed_difference"] = {
        "mean": float(signed.mean()),
        "median": float(np.median(signed)),
    }
    field = np.linalg.norm(theta_hat - theta_true, axis=(1, 2)) / np.linalg.norm(
        theta_true, axis=(1, 2)
    )
    out["field"] = {
        "mean": float(field.mean()),
        "median": float(np.median(field)),
        "p90": float(np.percentile(field, 90)),
    }
    return out


def main() -> None:
    paper = Path(__file__).resolve().parents[1] / "论文"
    x_train = ev.load_pt(ev.PUB / "train" / "X.pt").astype(np.float32, copy=False)
    x_test = ev.load_pt(ev.PUB / "test_legacy" / "X.pt").astype(np.float32, copy=False)[:200]
    y_test = ev.load_pt(ev.PUB / "test_legacy" / "Y.pt").astype(np.float32, copy=False)[:200]
    for array in (x_train, x_test, y_test):
        array[:, 2] = ev.theta(array[:, 2])
    scale = ev.input_scale(x_train)
    result = {"return_X": metrics(x_test[:, 2], y_test[:, 2])}
    result["return_X_all_stencils"] = {}
    for points in (4, 6, 8, 10):
        target_flux = ev.wall_flux(y_test[:, 2].astype(np.float64), points)
        pred_flux = ev.wall_flux(x_test[:, 2].astype(np.float64), points)
        wall_errors = [
            float(
                np.abs(pred_flux[index].mean(1) - target_flux[index].mean(1)).mean()
                / np.abs(target_flux[index].mean(1)).mean()
            )
            for index in (0, 1)
        ]
        result["return_X_all_stencils"][str(points)] = {
            "hot": wall_errors[0],
            "cold": wall_errors[1],
            "both_wall_mean": float(np.mean(wall_errors)),
        }
    for name in ("pub_flux_lam1.0.pt", "pub_flux_lam1.0_s1.pt"):
        checkpoint = ev.load_pt(ev.CKPT / name)
        target_scale = np.asarray(checkpoint["sD"], dtype=np.float32)
        target_scale = (
            target_scale.reshape(1, 4, 1, 1) if target_scale.size == 4 else float(target_scale)
        )
        prediction = np.empty_like(x_test)
        for start in range(0, len(x_test), 8):
            prediction[start : start + 8] = ev.unet(
                x_test[start : start + 8] / scale, checkpoint["sd"]
            ) * target_scale
        theta_hat = x_test[:, 2].astype(np.float64) + ev.DTP * prediction[:, 2].astype(
            np.float64
        )
        result[name] = {
            "sD_shape": list(np.asarray(checkpoint["sD"]).shape),
            "metrics": metrics(theta_hat, y_test[:, 2]),
        }
    output = paper / "wallflux_metric_reconciliation.json"
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
