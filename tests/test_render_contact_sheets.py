"""Tests for scripts/render_contact_sheets.py — the look-by-eye pages of a staged subset.

Spec: data/mining.md §12. Synthetic tiles; no GCS, no torch.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import rasterio
from PIL import Image
from rasterio.transform import from_origin

from scripts import render_contact_sheets as rc


def _tile(root, tile_id, label):
    for sub, arr in (("PLANET-RGB", np.full((3, 64, 64), 120, np.uint8)), ("labels", label[None])):
        (root / sub).mkdir(parents=True, exist_ok=True)
        with rasterio.open(root / sub / f"{tile_id}.tif", "w", driver="GTiff", width=64, height=64,
                           count=arr.shape[0], dtype="uint8", crs="EPSG:3857",
                           transform=from_origin(0, 64, 1, 1)) as dst:
            dst.write(arr)


def _subset(tmp_path):
    label = np.zeros((64, 64), np.uint8)
    label[20:40, 20:40] = 1
    label[:, 50:] = 255
    rows = {"main": [("a_2025", "positive", "R2"), ("b_2025", "positive", "R1"), ("n_2025", "negative", "R1")],
            "holdout": [("c_2025", "positive", "R1")]}
    for root, tiles in rows.items():
        for tid, cls, _ in tiles:
            if cls == "positive":
                _tile(tmp_path / root, tid, label)
        pd.DataFrame({"Tile_ID": [t[0] for t in tiles], "centroid_lat": 0.0, "centroid_lon": 0.0,
                      "TrainClass": [t[1] for t in tiles], "RegionName": [t[2] for t in tiles],
                      "UIDs": "1"}).to_csv(tmp_path / root / "metadata.csv", index=False)
    return tmp_path


def test_a_thumbnail_outlines_ones_and_darkens_ignore():
    label = np.zeros((64, 64), np.uint8)
    label[20:40, 20:40] = 1
    label[:, 50:] = 255
    img = np.asarray(rc.thumbnail(np.full((3, 64, 64), 120, np.uint8), label, 64))
    assert tuple(img[20, 30]) == rc.OUTLINE and tuple(img[30, 30]) == (120, 120, 120)   # edge, interior
    assert tuple(img[5, 5]) == (120, 120, 120)                                         # background
    assert img[5, 60].max() == int(120 * rc.IGNORE_DIM)                                # ignore


def test_every_positive_of_both_roots_is_on_a_page_and_in_the_index(tmp_path):
    index = rc.render(_subset(tmp_path), tmp_path / "out", size=32, cols=2, rows=1)
    assert list(index["Tile_ID"]) == ["b_2025", "c_2025", "a_2025"]        # by region, negatives left out
    assert list(index["n"]) == [1, 2, 3] and list(index["page"]) == [1, 1, 2]
    assert list(index["root"]) == ["main", "holdout", "main"]
    assert pd.read_csv(tmp_path / "out" / "index.csv").shape == (3, 8)
    page = Image.open(tmp_path / "out" / "page_01.png")
    assert page.size == (2 * 36 + 4, 36 + 4) and (tmp_path / "out" / "page_02.png").exists()
