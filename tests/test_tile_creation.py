"""End-to-end tests of the Colab tile scripts: Tile_ID naming and the resume key.

`positive_tile_creation.py` and `negative_tile_creation.py` run on import and need Colab, so each
test executes the whole script against a local folder that stands in for the bucket.
"""

from __future__ import annotations

import concurrent.futures
import runpy
import shutil
import sys
import types
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import box

from data import mining as mn

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
RES = 4.777314267823516
X0, Y0 = -18_000_000.0, 10_500_000.0  # quad's upper-left corner, EPSG:3857, about 68 N
QUAD_PX = 1024
COLS = ["Tile_ID", "centroid_lat", "centroid_lon", "TrainClass", "RegionName", "UIDs", "Version"]


class _Blob:
    def __init__(self, path: Path):
        self.path = path

    def exists(self) -> bool:
        return self.path.exists()

    def download_to_filename(self, dst: str) -> None:
        shutil.copy(self.path, dst)

    def upload_from_filename(self, src: str) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(src, self.path)


@pytest.fixture
def bucket(tmp_path, monkeypatch) -> Path:
    """A local folder as the bucket; Colab, GCS and /vsigs/ reads are redirected to it."""
    root = tmp_path / "bucket"
    root.mkdir()

    colab = types.ModuleType("google.colab")
    colab.auth = types.SimpleNamespace(authenticate_user=lambda: None)
    storage = types.ModuleType("google.cloud.storage")
    storage.Client = lambda: types.SimpleNamespace(
        bucket=lambda name: types.SimpleNamespace(blob=lambda p: _Blob(root / p)))
    cloud = types.ModuleType("google.cloud")
    cloud.storage = storage
    google = types.ModuleType("google")
    google.colab, google.cloud = colab, cloud
    notebook = types.ModuleType("tqdm.notebook")
    from tqdm import tqdm
    notebook.tqdm = tqdm
    for name, mod in {"google": google, "google.colab": colab, "google.cloud": cloud,
                      "google.cloud.storage": storage, "tqdm.notebook": notebook}.items():
        monkeypatch.setitem(sys.modules, name, mod)

    real_open = rasterio.open
    monkeypatch.setattr(rasterio, "open", lambda p, *a, **k: real_open(
        str(p).replace("/vsigs/bkt", str(root)), *a, **k))
    # runpy functions cannot be pickled to worker processes
    monkeypatch.setattr(concurrent.futures, "ProcessPoolExecutor",
                        concurrent.futures.ThreadPoolExecutor)

    region = gpd.GeoDataFrame({"ECO_NAME": ["R"]}, geometry=[box(-179, 60, -100, 80)], crs=4326)
    region.to_file(root / "regions.geojson", driver="GeoJSON")
    for k, v in {"BUCKET": "bkt", "METADATA_SUBREGIONS": "regions.geojson", "MAX_WORKERS": "1",
                 "WORK_DIR": str(tmp_path / "work"), "METADATA_VERSION": "test"}.items():
        monkeypatch.setenv(k, v)
    for k in ("TARGET_TILES", "TEST_LIMIT", "METADATA_FILENAME"):
        monkeypatch.delenv(k, raising=False)
    return root


def _write_quad(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", driver="GTiff", width=QUAD_PX, height=QUAD_PX, count=3,
                       dtype="uint8", crs="EPSG:3857",
                       transform=from_origin(X0, Y0, RES, RES)) as dst:
        dst.write(np.full((3, QUAD_PX, QUAD_PX), 90, np.uint8))


def _tile_box(col: int = 256, row: int = 256):
    """Footprint of the 512 px tile at a pixel offset in the quad."""
    x, y = X0 + col * RES, Y0 - row * RES
    return box(x, y - 512 * RES, x + 512 * RES, y)


def _to_file(path: Path, geom, **cols) -> None:
    gdf = gpd.GeoDataFrame({k: [v] for k, v in cols.items()}, geometry=[geom], crs=3857)
    gdf.to_crs(4326).to_file(path, driver="GeoJSON")


def _run(kind: str, root: Path, monkeypatch, mosaic: str) -> pd.DataFrame:
    """Run one script on one quad of `mosaic`; return the metadata it leaves behind."""
    footprint = _tile_box()
    rts = footprint.centroid.buffer(200)
    if kind == "positive":
        _write_quad(root / f"quads/9/8/{mosaic}_9-8_quad.tif")
        _to_file(root / "pos.geojson", rts, a=1)
        _to_file(root / "ign.geojson", rts.buffer(50), a=1)
        _to_file(root / "grid.geojson", footprint, Name="tile_9_8_c1_r1", train_selected=1)
        env = {"DATA_ROOT": "train/", "POSITIVE_GEOJSON": "pos.geojson",
               "IGNORE_GEOJSON": "ign.geojson", "TILE_BOUNDARIES_GEOJSON": "grid.geojson",
               "INPUT_PREFIX": "quads", "MOSAIC_NAME": mosaic}
    else:
        _write_quad(root / f"quads/{mosaic}_9-8_quad.tif")
        _to_file(root / "neg.geojson", rts, TrainClass="Negative")
        quad = box(X0, Y0 - QUAD_PX * RES, X0 + QUAD_PX * RES, Y0)
        _to_file(root / "grid.geojson", quad, delivery_location="quads", basemap_name=mosaic,
                 grid_column=9, grid_row=8)
        env = {"DATA_ROOT": "train", "POLYGON_GEOJSON_BLOB": "neg.geojson",
               "GRID_GEOJSON_BLOB": "grid.geojson"}
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    runpy.run_path(str(SCRIPTS / f"{kind}_tile_creation.py"))
    return pd.read_csv(root / "train/metadata.csv", dtype={"Tile_ID": str})


def _mosaic(year: int) -> str:
    return f"global_quarterly_{year}q3_mosaic"


KINDS = pytest.mark.parametrize("kind", ["positive", "negative"])


@KINDS
@pytest.mark.parametrize("year", [2024, 2022])
def test_tile_id_and_files_carry_the_imagery_year(kind, year, bucket, monkeypatch):
    meta = _run(kind, bucket, monkeypatch, _mosaic(year))
    assert list(meta.columns) == COLS and len(meta) == 1
    row = meta.iloc[0]
    # the same id the mining code gives this tile
    expected = mn.staged_tile_id(mn.geohash(row.centroid_lat, row.centroid_lon), year)
    assert row.Tile_ID == expected
    assert row.TrainClass == kind
    folders = ["PLANET-RGB", "labels"] if kind == "positive" else ["PLANET-RGB"]
    written = sorted(p.relative_to(bucket / "train").as_posix()
                     for p in (bucket / "train").rglob("*.tif"))
    assert written == sorted(f"{f}/{expected}.tif" for f in folders)


@KINDS
def test_the_same_ground_in_another_year_is_a_new_tile(kind, bucket, monkeypatch):
    _run(kind, bucket, monkeypatch, _mosaic(2024))
    meta = _run(kind, bucket, monkeypatch, _mosaic(2022))
    assert [i.split("_")[1] for i in meta.Tile_ID] == ["2024", "2022"]
    assert meta.Tile_ID.str.split("_").str[0].nunique() == 1


@KINDS
def test_a_rerun_of_the_same_year_adds_nothing_and_a_bare_id_is_2024(kind, bucket, monkeypatch):
    meta = _run(kind, bucket, monkeypatch, _mosaic(2024))
    meta["Tile_ID"] = meta.Tile_ID.str.split("_").str[0]  # as in D1.0
    meta.to_csv(bucket / "train/metadata.csv", index=False)
    again = _run(kind, bucket, monkeypatch, _mosaic(2024))
    assert again.Tile_ID.tolist() == meta.Tile_ID.tolist()


@KINDS
def test_a_quad_name_without_a_year_stops_before_anything_is_written(kind, bucket, monkeypatch):
    with pytest.raises(ValueError, match="no imagery year"):
        _run(kind, bucket, monkeypatch, "some_mosaic")
    assert not (bucket / "train").exists()


def test_validator_flags_a_repeated_centroid_only_within_one_year(bucket, monkeypatch):
    monkeypatch.setenv("DATA_ROOT", "train")
    suite_cls = runpy.run_path(str(SCRIPTS / "validate_training_data.py"))["TileValidationSuite"]

    def failures(ids: list[str]) -> list:
        suite = suite_cls()
        suite._df = pd.DataFrame({"Tile_ID": ids, "centroid_lat": 68.0, "centroid_lon": -160.0,
                                  "TrainClass": "negative"})
        suite.test_no_duplicate_centroids()
        return suite.failures

    assert not failures(["aaaa", "aaaa_2025"])
    assert failures(["aaaa", "aaaa_2024"])  # a bare id is 2024
