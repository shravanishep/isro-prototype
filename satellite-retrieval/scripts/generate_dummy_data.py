"""Generate synthetic paired optical and SAR GeoTIFF data for demos.

The scenes are intentionally correlated across modalities so the retrieval demo
can surface meaningful nearest neighbors without requiring real satellite data.
"""

import os

import numpy as np
import rasterio
from rasterio.transform import from_origin

from src.config import IMG_SIZE


def _make_blob(center_x: float, center_y: float, sigma: float) -> np.ndarray:
    grid_y, grid_x = np.meshgrid(
        np.linspace(0.0, 1.0, IMG_SIZE, dtype=np.float32),
        np.linspace(0.0, 1.0, IMG_SIZE, dtype=np.float32),
        indexing="ij",
    )
    distance_sq = (grid_x - center_x) ** 2 + (grid_y - center_y) ** 2
    blob = np.exp(-distance_sq / (2.0 * sigma * sigma)).astype(np.float32)
    return blob


def _scene_base(name: str) -> np.ndarray:
    seed = abs(hash(name)) % (2**32)
    rng = np.random.default_rng(seed)
    coarse_noise = rng.random((IMG_SIZE, IMG_SIZE), dtype=np.float32)
    coarse_noise = 0.6 * coarse_noise + 0.4 * np.roll(coarse_noise, shift=3, axis=0)
    coarse_noise = 0.5 * coarse_noise + 0.5 * np.roll(coarse_noise, shift=5, axis=1)
    return coarse_noise.astype(np.float32)


def _shift_with_wrap(array: np.ndarray, shift_x: int, shift_y: int) -> np.ndarray:
    return np.roll(np.roll(array, shift_y, axis=0), shift_x, axis=1)


def _class_water(rng: np.random.Generator) -> np.ndarray:
    grid_y, grid_x = np.meshgrid(
        np.linspace(0.0, 1.0, IMG_SIZE, dtype=np.float32),
        np.linspace(0.0, 1.0, IMG_SIZE, dtype=np.float32),
        indexing="ij",
    )
    gradient = 0.55 * grid_x + 0.45 * grid_y
    blob = _make_blob(0.48 + rng.uniform(-0.05, 0.05), 0.52 + rng.uniform(-0.05, 0.05), 0.22)
    return np.clip(0.18 * gradient + 0.22 * blob, 0.0, 1.0).astype(np.float32)


def _class_forest(rng: np.random.Generator) -> np.ndarray:
    base = _scene_base(f"forest-{rng.integers(0, 1_000_000)}")
    blob = _make_blob(0.50 + rng.uniform(-0.08, 0.08), 0.50 + rng.uniform(-0.08, 0.08), 0.16)
    speckle = rng.random((IMG_SIZE, IMG_SIZE), dtype=np.float32)
    speckle = 0.5 * speckle + 0.5 * np.roll(speckle, 2, axis=0)
    return np.clip(0.45 * base + 0.25 * blob + 0.30 * speckle, 0.0, 1.0).astype(np.float32)


def _class_urban(rng: np.random.Generator) -> np.ndarray:
    grid_y, grid_x = np.meshgrid(
        np.arange(IMG_SIZE, dtype=np.float32),
        np.arange(IMG_SIZE, dtype=np.float32),
        indexing="ij",
    )
    cell = 8 + int(rng.integers(0, 4))
    checker = ((grid_x // cell + grid_y // cell) % 2).astype(np.float32)
    fine_noise = rng.random((IMG_SIZE, IMG_SIZE), dtype=np.float32)
    fine_noise = 0.7 * fine_noise + 0.3 * np.roll(fine_noise, 1, axis=1)
    return np.clip(0.65 * checker + 0.35 * fine_noise, 0.0, 1.0).astype(np.float32)


def _class_agriculture(rng: np.random.Generator) -> np.ndarray:
    grid_y, grid_x = np.meshgrid(
        np.linspace(0.0, 1.0, IMG_SIZE, dtype=np.float32),
        np.linspace(0.0, 1.0, IMG_SIZE, dtype=np.float32),
        indexing="ij",
    )
    phase = rng.uniform(0.0, np.pi)
    frequency = 9.0 + rng.uniform(-1.0, 1.0)
    stripes = 0.5 + 0.5 * np.sin((grid_x * frequency * np.pi) + phase)
    cross_stripes = 0.5 + 0.5 * np.sin((grid_y * (frequency * 0.6) * np.pi) + phase * 0.5)
    blob = _make_blob(0.5 + rng.uniform(-0.07, 0.07), 0.5 + rng.uniform(-0.07, 0.07), 0.18)
    return np.clip(0.40 * stripes + 0.25 * cross_stripes + 0.35 * blob, 0.0, 1.0).astype(np.float32)


def _class_barren(rng: np.random.Generator) -> np.ndarray:
    coarse = rng.random((IMG_SIZE // 6 + 2, IMG_SIZE // 6 + 2), dtype=np.float32)
    coarse = np.kron(coarse, np.ones((6, 6), dtype=np.float32))[:IMG_SIZE, :IMG_SIZE]
    coarse = 0.65 * coarse + 0.35 * np.roll(coarse, 4, axis=0)
    blob = _make_blob(0.50 + rng.uniform(-0.06, 0.06), 0.50 + rng.uniform(-0.06, 0.06), 0.24)
    return np.clip(0.70 * coarse + 0.30 * blob, 0.0, 1.0).astype(np.float32)


def _class_pattern(land_class: str, rng: np.random.Generator) -> np.ndarray:
    class_generators = {
        "water": _class_water,
        "forest": _class_forest,
        "urban": _class_urban,
        "agriculture": _class_agriculture,
        "barren": _class_barren,
    }
    if land_class not in class_generators:
        raise ValueError(f"Unknown land class: {land_class}")
    return class_generators[land_class](rng)


def _render_optical(shared_pattern: np.ndarray, land_class: str, rng: np.random.Generator) -> np.ndarray:
    class_params = {
        "water": ([0.10, 0.12, 0.14, 0.08], [0.90, 0.88, 0.86, 0.82]),
        "forest": ([0.16, 0.22, 0.30, 0.42], [0.92, 0.95, 1.00, 1.10]),
        "urban": ([0.22, 0.22, 0.22, 0.24], [1.15, 1.10, 1.20, 1.25]),
        "agriculture": ([0.18, 0.22, 0.26, 0.34], [0.95, 1.00, 1.05, 1.00]),
        "barren": ([0.20, 0.20, 0.22, 0.24], [0.85, 0.88, 0.90, 0.92]),
    }
    offsets, scales = class_params[land_class]
    optical_noise = rng.normal(0.0, 0.04 if land_class != "urban" else 0.06, size=(4, IMG_SIZE, IMG_SIZE)).astype(np.float32)
    band_pattern = shared_pattern[None, :, :] * np.array(scales, dtype=np.float32).reshape(4, 1, 1)
    band_offsets = np.array(offsets, dtype=np.float32).reshape(4, 1, 1)
    optical_pattern = np.clip(band_pattern + band_offsets + optical_noise, 0.0, 1.0)
    return (optical_pattern * 3000.0).astype(np.float32)


def _render_sar(shared_pattern: np.ndarray, land_class: str, rng: np.random.Generator) -> np.ndarray:
    class_ranges = {
        "water": (-20.0, -15.0),
        "forest": (-12.0, -8.0),
        "urban": (-5.0, 0.0),
        "agriculture": (-15.0, -10.0),
        "barren": (-16.0, -11.0),
    }
    sar_min, sar_max = class_ranges[land_class]
    if land_class == "urban":
        vv_pattern = np.clip(0.35 + 0.60 * shared_pattern + 0.08 * rng.random((IMG_SIZE, IMG_SIZE), dtype=np.float32), 0.0, 1.0)
        vh_pattern = np.clip(0.28 + 0.52 * shared_pattern + 0.10 * rng.random((IMG_SIZE, IMG_SIZE), dtype=np.float32), 0.0, 1.0)
    elif land_class == "water":
        vv_pattern = np.clip(0.10 + 0.22 * shared_pattern + 0.02 * rng.random((IMG_SIZE, IMG_SIZE), dtype=np.float32), 0.0, 1.0)
        vh_pattern = np.clip(0.08 + 0.18 * shared_pattern + 0.02 * rng.random((IMG_SIZE, IMG_SIZE), dtype=np.float32), 0.0, 1.0)
    else:
        vv_pattern = np.clip(0.18 + 0.58 * shared_pattern + 0.04 * rng.random((IMG_SIZE, IMG_SIZE), dtype=np.float32), 0.0, 1.0)
        vh_pattern = np.clip(0.14 + 0.50 * shared_pattern + 0.05 * rng.random((IMG_SIZE, IMG_SIZE), dtype=np.float32), 0.0, 1.0)

    sar_pattern = np.stack([vv_pattern, vh_pattern], axis=0)
    sar_pattern = sar_min + (sar_pattern * (sar_max - sar_min))
    return sar_pattern.astype(np.float32)


def generate_pair(name: str, optical_dir: str, sar_dir: str, land_class: str):
    """Generate a paired optical and SAR scene with correlated structure."""

    seed = abs(hash((name, land_class))) % (2**32)
    rng = np.random.default_rng(seed)

    shared_pattern = _class_pattern(land_class, rng)
    shift_x = int(rng.integers(-4, 5))
    shift_y = int(rng.integers(-4, 5))
    shared_pattern = _shift_with_wrap(shared_pattern, shift_x, shift_y)

    optical_array = _render_optical(shared_pattern, land_class, rng)
    sar_array = _render_sar(shared_pattern, land_class, rng)

    transform = from_origin(0.0, 0.0, 1.0, 1.0)

    optical_path = os.path.join(optical_dir, f"{name}_opt.tif")
    with rasterio.open(
        optical_path,
        "w",
        driver="GTiff",
        height=IMG_SIZE,
        width=IMG_SIZE,
        count=4,
        dtype="float32",
        transform=transform,
    ) as dst:
        dst.write(optical_array)

    sar_path = os.path.join(sar_dir, f"{name}_sar.tif")
    with rasterio.open(
        sar_path,
        "w",
        driver="GTiff",
        height=IMG_SIZE,
        width=IMG_SIZE,
        count=2,
        dtype="float32",
        transform=transform,
    ) as dst:
        dst.write(sar_array)


if __name__ == "__main__":
    from src.config import OPTICAL_DIR, SAR_DIR

    os.makedirs(OPTICAL_DIR, exist_ok=True)
    os.makedirs(SAR_DIR, exist_ok=True)

    land_classes = ["water", "forest", "urban", "agriculture", "barren"]
    total_pairs = 0
    class_counts = {land_class: 0 for land_class in land_classes}

    for land_class in land_classes:
        for index in range(8):
            generate_pair(f"{land_class}_{index:02d}", OPTICAL_DIR, SAR_DIR, land_class)
            class_counts[land_class] += 1
            total_pairs += 1

    print(f"Generated {total_pairs} synthetic optical+SAR pairs in {OPTICAL_DIR} and {SAR_DIR}")
    for land_class in land_classes:
        print(f"{land_class}: {class_counts[land_class]}")
