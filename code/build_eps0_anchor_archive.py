"""Package the 27 eps -> 0 anchors into the same layout as pairs600_fixedp.npz."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path(
    os.environ.get("NC_EPS0_ROOT", Path.home() / "nc_run" / "eps0" / "dataset")
)
OUT = ROOT / "data_public" / "eps0_anchors.npz"
RAW_OUT = ROOT / "data_public" / "eps0_anchors_raw.npz"
MANIFEST = ROOT / "data_public" / "eps0_anchors_MANIFEST.json"
CHANNELS = ("ux", "uy", "theta", "p")
RAW_FIELDS = (
    "ux_bouss",
    "ux_comp",
    "uy_bouss",
    "uy_comp",
    "T_bouss",
    "T_comp",
    "p_bouss_pert_raw",
    "p_comp_pert_raw",
)
COORD_FIELDS = (
    "coords_ux_bouss",
    "coords_ux_comp",
    "coords_uy_bouss",
    "coords_uy_comp",
    "coords_T_bouss",
    "coords_T_comp",
    "coords_p_bouss",
    "coords_p_comp",
)


def scatter(values: np.ndarray, coordinates: np.ndarray, size: int = 65) -> np.ndarray:
    ux = np.unique(np.round(coordinates[:, 0], 12))
    uy = np.unique(np.round(coordinates[:, 1], 12))
    columns = np.searchsorted(ux, np.round(coordinates[:, 0], 12))
    rows = np.searchsorted(uy, np.round(coordinates[:, 1], 12))
    image = np.full((size, size), np.nan)
    image[rows, columns] = values
    return image


def deramp(field: np.ndarray) -> np.ndarray:
    size = field.shape[0]
    design = np.column_stack(
        [np.ones(size * size), np.repeat(np.linspace(0, 1, size), size)]
    )
    coefficients, *_ = np.linalg.lstsq(design, field.ravel(), rcond=None)
    return (field.ravel() - design @ coefficients).reshape(size, size)


def fixed_pressure(
    boussinesq_values: np.ndarray,
    boussinesq_coordinates: np.ndarray,
    compressible_values: np.ndarray,
    compressible_coordinates: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    boussinesq = scatter(boussinesq_values, boussinesq_coordinates)
    compressible = scatter(compressible_values, compressible_coordinates)
    return -deramp(boussinesq[:64, :64]), deramp(compressible[:64, :64])


def pack_sample(
    sample: Path,
) -> tuple[np.ndarray, np.ndarray, dict, dict[str, np.ndarray], dict[str, np.ndarray], np.ndarray]:
    meta = json.loads((sample / "meta.json").read_text(encoding="utf-8"))
    epsilon = float(meta["dT"])
    raw = {name: np.load(sample / f"{name}.npy") for name in RAW_FIELDS}
    coordinates = {
        name: np.load(sample / f"{name}.npy") for name in COORD_FIELDS
    }

    def velocity(component: str, member: str) -> np.ndarray:
        suffix = "bouss" if member == "bouss" else "comp"
        field = scatter(
            raw[f"{component}_{suffix}"],
            coordinates[f"coords_{component}_{suffix}"],
            129,
        )
        return field[::2, ::2][:64, :64]

    def temperature(member: str) -> np.ndarray:
        suffix = "bouss" if member == "bouss" else "comp"
        return scatter(
            raw[f"T_{suffix}"],
            coordinates[f"coords_T_{suffix}"],
            65,
        )[:64, :64]

    x = [velocity("ux", "bouss"), velocity("uy", "bouss"), temperature("bouss"), None]
    y = [velocity("ux", "comp"), velocity("uy", "comp"), temperature("comp"), None]
    x[3], y[3] = fixed_pressure(
        raw["p_bouss_pert_raw"],
        coordinates["coords_p_bouss"],
        raw["p_comp_pert_raw"],
        coordinates["coords_p_comp"],
    )

    x[2] = (x[2] - (1.0 - epsilon / 2.0)) / epsilon
    y[2] = (y[2] - (1.0 - epsilon / 2.0)) / epsilon

    x_array = np.stack(x).astype(np.float32)
    y_array = np.stack(y).astype(np.float32)
    if x_array.shape != (4, 64, 64) or y_array.shape != (4, 64, 64):
        raise ValueError(f"Unexpected field shape for {sample}: {x_array.shape}")
    if not np.isfinite(x_array).all() or not np.isfinite(y_array).all():
        raise ValueError(f"Non-finite field in {sample}")

    meta["tag"] = sample.name
    meta["eps"] = epsilon

    raw_x = [
        raw["ux_bouss"],
        raw["uy_bouss"],
        (raw["T_bouss"] - (1.0 - epsilon / 2.0)) / epsilon,
        x[3],
    ]
    raw_y = [
        raw["ux_comp"],
        raw["uy_comp"],
        (raw["T_comp"] - (1.0 - epsilon / 2.0)) / epsilon,
        y[3],
    ]
    ratios = np.array(
        [
            np.linalg.norm(left - right) / np.linalg.norm(right)
            for left, right in zip(raw_x, raw_y, strict=True)
        ],
        dtype=np.float64,
    )
    return x_array, y_array, meta, raw, coordinates, ratios


def main() -> None:
    samples = sorted(SOURCE.glob("sample_*"))
    if len(samples) != 27:
        raise ValueError(f"Expected 27 epsilon anchors, found {len(samples)} in {SOURCE}")

    x_fields, y_fields, metadata = [], [], []
    raw_fields: dict[str, list[np.ndarray]] = {name: [] for name in RAW_FIELDS}
    base_coordinates: dict[str, np.ndarray] | None = None
    anchor_ratios = []
    for sample in samples:
        x, y, meta, raw, coordinates, ratios = pack_sample(sample)
        x_fields.append(x)
        y_fields.append(y)
        metadata.append(meta)
        anchor_ratios.append(ratios)
        if base_coordinates is None:
            base_coordinates = coordinates
        else:
            for name, values in coordinates.items():
                if not np.array_equal(base_coordinates[name], values):
                    raise ValueError(f"Coordinate array changed at {sample}: {name}")
        for name in RAW_FIELDS:
            raw_fields[name].append(raw[name])

    x_array = np.stack(x_fields)
    y_array = np.stack(y_fields)
    epsilon = np.array([item["eps"] for item in metadata], dtype=np.float64)
    rayleigh = np.array([item["Ra"] for item in metadata], dtype=np.float64)
    seed = np.array([item["seed"] for item in metadata], dtype=np.int64)
    mach = np.array([item["Ma"] for item in metadata], dtype=np.float64)

    grid = {
        (float(epsilon[index]), float(rayleigh[index]))
        for index in range(len(metadata))
    }
    expected_grid = {
        (value, ra)
        for value in (0.02, 0.05, 0.10)
        for ra in (1e3, 1e4, 1e5)
    }
    if grid != expected_grid:
        raise ValueError(f"Anchor grid mismatch: {grid ^ expected_grid}")
    for epsilon_value, ra_value in expected_grid:
        count = int(
            ((epsilon == epsilon_value) & (rayleigh == ra_value)).sum()
        )
        if count != 3:
            raise ValueError(
                f"Expected 3 seeds for eps={epsilon_value}, Ra={ra_value}; found {count}"
            )

    np.savez_compressed(
        OUT,
        X=x_array,
        Y=y_array,
        meta=np.array(
            json.dumps(metadata, ensure_ascii=False, separators=(",", ":")),
            dtype=np.str_,
        ),
        eps=epsilon,
        Ra=rayleigh,
        seed=seed,
        Ma=mach,
    )
    np.savez_compressed(
        RAW_OUT,
        **{name: np.stack(values) for name, values in raw_fields.items()},
        **base_coordinates,
        meta=np.array(
            json.dumps(metadata, ensure_ascii=False, separators=(",", ":")),
            dtype=np.str_,
        ),
        eps=epsilon,
        Ra=rayleigh,
        seed=seed,
        Ma=mach,
        R=np.stack(anchor_ratios),
    )

    digest = hashlib.sha256(OUT.read_bytes()).hexdigest()
    raw_digest = hashlib.sha256(RAW_OUT.read_bytes()).hexdigest()
    manifest = {
        "file": OUT.name,
        "sha256": digest,
        "bytes": OUT.stat().st_size,
        "shape": {"X": list(x_array.shape), "Y": list(y_array.shape)},
        "dtype": "float32",
        "channels": list(CHANNELS),
        "grid": {
            "epsilon": [0.02, 0.05, 0.10],
            "Ra": [1000, 10000, 100000],
            "seeds_per_cell": 3,
            "sample_count": 27,
        },
        "packaging": {
            "ux_uy": "129x129 P2 lattice, subsampled 2:1, cropped to 64x64",
            "temperature": "65x65 P1 lattice, cropped to 64x64",
            "theta": "(T - (1 - eps/2)) / eps",
            "pressure": "grid scatter, hydrostatic deramp; Boussinesq sign aligned to compressible",
            "array_keys": ["X", "Y", "meta", "eps", "Ra", "seed", "Ma"],
        },
        "raw_file": RAW_OUT.name,
        "raw_sha256": raw_digest,
        "raw_bytes": RAW_OUT.stat().st_size,
        "raw_shape": {
            name: list(np.stack(values).shape)
            for name, values in raw_fields.items()
        },
        "raw_usage": "Reproduces the 627-point central fit exactly: u_x/u_y/theta use raw finite-element norms; pressure uses the fixed 64x64 deramped fields.",
        "source": "/home/wjh/nc_run/eps0/dataset",
        "build_command": "python code/build_eps0_anchor_archive.py",
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(OUT)
    print(RAW_OUT)
    print(MANIFEST)


if __name__ == "__main__":
    main()
