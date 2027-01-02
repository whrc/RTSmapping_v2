"""Train the tile-wise filter on the review verdicts of 2025, with or without the 2024 tiles.

One sample is one polygon (2025) or one D1.0 tile (2024). Its label is RTS or not. The tile is
not centred on the polygon, and the max pooling skips what nobody reviewed (255). Plan, rule and
results: docs/tile_filter.md §7.3.

    # On the VM, in the training image. Every step skips what is finished, so a stopped job goes on.
    python scripts/train_tile_filter.py cache --dir /outputs/D1.0/tile_filter_verdicts
    python scripts/train_tile_filter.py test  --dir /outputs/D1.0/tile_filter_verdicts   # A, B, C0..C4

``--dir`` holds ``samples.parquet`` (one row per sample: ``key``, ``rts_id`` or ``tile_id``, ``year``,
``status`` rts | false | open, ``split``, ``group``, ``fold``, ``ea_x``, ``ea_y``, the bounds of the centred
512 px tile and ``view_m``, the side of the reviewed square) and ``all_polygons.gpkg`` (every polygon of the map).
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.normalization import apply_norm, build_norm_arrays, fill_nodata_with_mean, load_stats  # noqa: E402
from inference.quad_index import RESOLUTION_M  # noqa: E402
from training.ema import EMAModel  # noqa: E402
from utils.logging import setup_logging  # noqa: E402
from utils.seed import seed_everything  # noqa: E402

logger = logging.getLogger(__name__)

TILE = 512
STRIDE = 32                       # of the deepest encoder features
NDVI_LO, NDVI_STEP, NDVI_NONE = -1.0, 2.0 / 254, 255    # NDVI as uint8 in the cache: a step of 0.008
BUFFER_M = 10_000.0               # docs/embedding_postfilter.md §4


# --------------------------------------------------------------------------
# the cache: one canvas per sample, the tile with the margin of the jitter
# --------------------------------------------------------------------------
def pack_ndvi(ndvi: np.ndarray) -> np.ndarray:
    """NDVI [-1, 1] as uint8; 255 where there is none."""
    ok = np.isfinite(ndvi)
    out = np.full(ndvi.shape, NDVI_NONE, np.uint8)
    out[ok] = np.clip(np.round((ndvi[ok] - NDVI_LO) / NDVI_STEP), 0, 254).astype(np.uint8)
    return out


def unpack_ndvi(code: np.ndarray) -> np.ndarray:
    """Inverse of ``pack_ndvi``; NaN where there is none."""
    out = code.astype(np.float32) * NDVI_STEP + NDVI_LO
    out[code == NDVI_NONE] = np.nan
    return out


def own_and_ignore(geom, others: list, bounds: tuple, view_m: float, size: int) -> tuple[np.ndarray, np.ndarray]:
    """The polygon itself, and the pixels that are 255: outside the reviewed square, or in another polygon.

    Args:
        geom: the polygon of the sample.
        others: every other polygon of the map that touches ``bounds``.
        bounds: canvas bounds, EPSG:3857.
        view_m: side of the square that the reviewer saw, centred on the polygon's bounding box.
        size: canvas edge in pixels.

    Returns:
        Two bool masks (size, size). A pixel of the polygon itself is never 255.
    """
    from rasterio.features import rasterize
    from rasterio.transform import from_bounds
    from shapely.geometry import box

    tr = from_bounds(*bounds, size, size)

    def burn(shapes: list, touched: bool) -> np.ndarray:
        return rasterize(shapes, out_shape=(size, size), transform=tr, all_touched=touched).astype(bool) \
            if shapes else np.zeros((size, size), bool)

    own = burn([geom], True)
    b = geom.bounds
    cx, cy, h = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2, view_m / 2
    seen = burn([box(cx - h, cy - h, cx + h, cy + h)], False)
    return own, (~seen | burn(others, True)) & ~own


class _Canvas2025(Dataset):
    """Reads the canvases of 2025 polygons from the imagery that the model scored."""

    def __init__(self, rows: pd.DataFrame, polygons: str, quads: pd.DataFrame, s2: pd.DataFrame, size: int):
        import geopandas as gpd
        from inference.tiles import _BBoxIndex

        self.rows, self.size = rows.reset_index(drop=True), size
        self.polys = gpd.read_file(polygons)[["rts_id", "geometry"]]
        self.row_of = {int(i): k for k, i in enumerate(self.polys["rts_id"])}
        self.polys.sindex  # built once, before the workers start
        self.quads, self.s2 = quads, s2
        self.qi, self.si = _BBoxIndex(quads), _BBoxIndex(s2)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> tuple[int, np.ndarray, np.ndarray]:
        from inference.tiles import read_ndvi_tile, read_tile
        from shapely.geometry import box

        r, m = self.rows.iloc[i], (self.size - TILE) // 2 * RESOLUTION_M
        b = (r.minx - m, r.miny - m, r.maxx + m, r.maxy + m)
        rgb, nodata = read_tile(b, self.quads, self.size, hits=self.qi.hits(b))
        ndvi = read_ndvi_tile(b, self.s2, self.size, hits=self.si.hits(b))
        k = self.row_of[int(r.rts_id)]
        near = [j for j in self.polys.sindex.query(box(*b), predicate="intersects") if j != k]
        own, ign = own_and_ignore(self.polys.geometry.iloc[k], list(self.polys.geometry.iloc[near]), b, r.view_m, self.size)
        return int(r.pos), np.concatenate([rgb.astype(np.uint8), pack_ndvi(ndvi)[None]]), \
            np.packbits(np.stack([own, ign | (nodata & ~own), nodata]), axis=-1)


class _Canvas2024(Dataset):
    """Reads D1.0 tiles into the middle of a canvas; the margin holds no image and is 255."""

    def __init__(self, rows: pd.DataFrame, root: str, size: int):
        self.rows, self.root, self.size = rows.reset_index(drop=True), root, size

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> tuple[int, np.ndarray, np.ndarray]:
        import rasterio

        r, m = self.rows.iloc[i], (self.size - TILE) // 2
        mid = (slice(m, m + TILE), slice(m, m + TILE))

        def read(sub: str, band) -> np.ndarray:
            with rasterio.open(f"{self.root}/{sub}/{r.tile_id}.tif") as src:
                return src.read(band)

        img = np.zeros((4, self.size, self.size), np.uint8)
        img[3] = NDVI_NONE
        img[(slice(0, 3), *mid)] = read("PLANET-RGB", [1, 2, 3]).astype(np.uint8)
        img[(3, *mid)] = pack_ndvi(read("EXTRA", 1).astype(np.float32))
        own, nodata = np.zeros((self.size,) * 2, bool), np.ones((self.size,) * 2, bool)
        nodata[mid] = False     # black water is 0 in all bands too, so inside the tile 0 stays an image value
        ign = nodata.copy()
        if r.status == "rts":
            label = read("labels", 1)
            own[mid], ign[mid] = label == 1, label == 255
        return int(r.pos), img, np.packbits(np.stack([own, ign, nodata]), axis=-1)


def open_cache(d: Path, n: int, size: int, mode: str) -> tuple[np.memmap, np.memmap]:
    """The two arrays of the cache, uint8: images (n, 4, size, size) and the bit masks own, 255 and
    no image (n, 3, size, size / 8)."""
    return (np.memmap(d / "images.u8", np.uint8, mode, shape=(n, 4, size, size)),
            np.memmap(d / "masks.u8", np.uint8, mode, shape=(n, 3, size, size // 8)))


def build_cache(d: Path, cfg: dict, limit: int | None = None) -> None:
    """Read every sample once onto the disk; the rows that are done are kept over a restart."""
    from inference.quad_index import load_quad_index
    from inference.s2_index import load_s2_index
    from scripts.eval_cgm import _local_copy

    mining = yaml.safe_load(Path(cfg["mining_config"]).read_text(encoding="utf-8"))
    os.environ.setdefault("GS_USER_PROJECT", mining["billing_project"])
    s = pd.read_parquet(d / "samples.parquet")
    s["pos"] = np.arange(len(s))
    size = TILE + 2 * cfg["tile"]["jitter_px"]
    done_path = d / "done.npy"
    done = np.load(done_path) if done_path.exists() else np.zeros(len(s), bool)
    if len(done) != len(s):
        raise ValueError("the cache belongs to another samples.parquet")
    img, msk = open_cache(d, len(s), size, "r+" if (d / "images.u8").exists() else "w+")
    todo = s[~done] if limit is None else s[~done].groupby("year").head(limit)
    idx = {}
    for k, load in (("quad_index", load_quad_index), ("s2_index", load_s2_index)):
        idx[k] = load(_local_copy(mining["imagery"][k], d / "index", mining["billing_project"]))
        for old, new in (mining["imagery"].get("path_rewrite") or {}).items():
            idx[k]["gcs_path"] = idx[k]["gcs_path"].str.replace(old, new, regex=False)
    parts = [_Canvas2024(todo[todo.year == 2024], cfg["d1_root"], size),
             _Canvas2025(todo[todo.year == 2025], str(d / "all_polygons.gpkg"), idx["quad_index"], idx["s2_index"], size)]
    for ds in parts:
        if not len(ds):
            continue
        nw = min(cfg["training"]["num_workers"], len(ds))
        loader = DataLoader(ds, batch_size=8, num_workers=nw, collate_fn=list,
                            multiprocessing_context="forkserver" if nw else None)
        for b, batch in enumerate(loader):
            for pos, im, mk in batch:
                img[pos], msk[pos] = im, mk
                done[pos] = True
            if b % 100 == 99 or b == len(loader) - 1:
                img.flush(), msk.flush()
                np.save(done_path, done)
                logger.info("cache %d / %d", done.sum(), len(s))
    logger.info("cache complete: %s", bool(done.all()))


# --------------------------------------------------------------------------
# a tile out of a canvas
# --------------------------------------------------------------------------
def origin_range(own: np.ndarray, size: int, edge: int) -> tuple[tuple[int, int], tuple[int, int]]:
    """Lowest and highest (row, column) origin of a tile that holds the whole polygon ``edge`` px inside.

    A polygon that does not fit gives the centred tile only. A sample with no polygon may take any origin.
    """
    out = []
    for axis in (1, 0):
        hit, mid = np.flatnonzero(own.any(axis=axis)), (size - TILE) // 2
        if not len(hit):
            out.append((0, size - TILE))
            continue
        lo, hi = max(0, int(hit[-1]) + 1 + edge - TILE), min(size - TILE, int(hit[0]) - edge)
        out.append((lo, hi) if lo <= hi else (mid, mid))
    return out[0], out[1]


def score_origins(rows: tuple[int, int], cols: tuple[int, int], size: int, off: int) -> list[tuple[int, int]]:
    """The five fixed tiles of the scoring, moved into the allowed range."""
    mid = (size - TILE) // 2
    return [(int(np.clip(mid + dy, *rows)), int(np.clip(mid + dx, *cols)))
            for dy, dx in ((0, 0), (-off, 0), (off, 0), (0, -off), (0, off))]


def cell_mask(own: np.ndarray, ign: np.ndarray) -> np.ndarray:
    """Which cells of the pooling count: no 255 pixel in the cell, or the polygon itself in it."""
    n = own.shape[0] // STRIDE

    def any_in_cell(m: np.ndarray) -> np.ndarray:
        return m.reshape(n, STRIDE, n, STRIDE).any(axis=(1, 3))

    return any_in_cell(own) | ~any_in_cell(ign)


class TileSamples(Dataset):
    """Tiles out of the cache: random ones for training, or the five fixed ones for scoring."""

    def __init__(self, d: Path, rows: pd.DataFrame, n_cache: int, cfg: dict, train: bool):
        self.d, self.pos, self.n_cache, self.cfg, self.train = d, rows["pos"].to_numpy(), n_cache, cfg, train
        t = cfg["training"]["target_rts"]
        self.target = np.where(rows["status"].to_numpy() == "rts", t, 0.0).astype(np.float32)
        self.size = TILE + 2 * cfg["tile"]["jitter_px"]
        self.norm = build_norm_arrays(load_stats(cfg["normalization_stats"]), with_extra=True)
        self.epoch, self._maps, self._color = 0, None, None
        if train:
            from data.transforms import build_train_transforms
            from utils.config import load_config
            self._color = build_train_transforms(TILE, load_config(cfg["augmentation_config"])["augmentation"])._color

    def __len__(self) -> int:
        return len(self.pos)

    def _tile(self, img: np.ndarray, own: np.ndarray, ign: np.ndarray, nodata: np.ndarray, o: tuple[int, int],
              rng: np.random.Generator | None) -> tuple[np.ndarray, np.ndarray]:
        w = (slice(o[0], o[0] + TILE), slice(o[1], o[1] + TILE))
        rgb, ndvi, own, ign = img[(slice(0, 3), *w)].copy(), unpack_ndvi(img[(3, *w)]), own[w], ign[w]
        rgb = fill_nodata_with_mean(rgb, np.broadcast_to(nodata[w], rgb.shape), self.norm["mean"][:3], channel_axis=0)
        if rng is not None:
            rgb = self._color(image=np.ascontiguousarray(rgb.transpose(1, 2, 0)))["image"].transpose(2, 0, 1)
        x = apply_norm(np.concatenate([rgb.astype(np.float32), ndvi[None]]), self.norm)
        keep = cell_mask(own, ign)
        if rng is not None:
            k, flip = int(rng.integers(4)), bool(rng.integers(2))
            x, keep = np.rot90(x, k, (1, 2)), np.rot90(keep, k)
            if flip:
                x, keep = x[:, :, ::-1], keep[:, ::-1]
        return np.ascontiguousarray(x), np.ascontiguousarray(keep)

    def __getitem__(self, i: int) -> dict:
        if self._maps is None:
            self._maps = open_cache(self.d, self.n_cache, self.size, "r")
        pos = int(self.pos[i])
        img = np.asarray(self._maps[0][pos])
        own, ign, nodata = np.unpackbits(np.asarray(self._maps[1][pos]), axis=-1).astype(bool)
        t = self.cfg["tile"]
        rows, cols = origin_range(own, self.size, t["edge_px"])
        if self.train:
            rng = np.random.default_rng([self.cfg["seed"], self.epoch, pos])
            self._color.set_random_seed(int(rng.integers(2**31)))
            tiles = [self._tile(img, own, ign, nodata, (int(rng.integers(rows[0], rows[1] + 1)),
                                                   int(rng.integers(cols[0], cols[1] + 1))), rng)]
        else:
            tiles = [self._tile(img, own, ign, nodata, o, None) for o in score_origins(rows, cols, self.size, t["score_offset_px"])]
        return {"x": torch.from_numpy(np.stack([a for a, _ in tiles])),
                "keep": torch.from_numpy(np.stack([b for _, b in tiles])), "y": self.target[i], "pos": pos}


# --------------------------------------------------------------------------
# the model
# --------------------------------------------------------------------------
class VerdictFilter(nn.Module):
    """Encoder, max pooling over the cells that count, dropout, one linear layer."""

    def __init__(self, backbone: str, dropout: float, pretrained: bool = True):
        super().__init__()
        from segmentation_models_pytorch.encoders import get_encoder

        self.encoder = get_encoder(backbone, in_channels=4, depth=5, weights="imagenet" if pretrained else None)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(self.encoder.out_channels[-1], 1))

    def forward(self, x: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
        f = self.encoder(x)[-1]
        f = f.masked_fill(~keep[:, None], torch.finfo(f.dtype).min).amax(dim=(2, 3))
        # A tile with no cell left would give -inf features; it gets zeros, the same for every such tile.
        return self.head(torch.where(keep.flatten(1).any(1)[:, None], f, torch.zeros_like(f))).squeeze(1)


def _loader(ds: Dataset, cfg: dict, shuffle: bool, batch: int) -> DataLoader:
    g = torch.Generator()
    g.manual_seed(cfg["seed"] + getattr(ds, "epoch", 0))
    return DataLoader(ds, batch_size=batch, shuffle=shuffle, drop_last=shuffle, generator=g, pin_memory=True,
                      num_workers=cfg["training"]["num_workers"])


def _forward(model: nn.Module, x: torch.Tensor, keep: torch.Tensor, device: torch.device) -> torch.Tensor:
    with torch.autocast(device.type, dtype=torch.bfloat16):
        return model(x.to(device, non_blocking=True), keep.to(device, non_blocking=True)).float()


def score(model: nn.Module, d: Path, rows: pd.DataFrame, n_cache: int, cfg: dict, device: torch.device) -> pd.DataFrame:
    """The mean logit of the five fixed tiles of every row."""
    model.eval()
    out = []
    with torch.no_grad():
        for b in _loader(TileSamples(d, rows, n_cache, cfg, train=False), cfg, False, 6):
            n, k = b["x"].shape[:2]
            z = _forward(model, b["x"].flatten(0, 1), b["keep"].flatten(0, 1), device).view(n, k)
            out.append(pd.DataFrame({"pos": b["pos"].numpy(), "logit": z.mean(1).cpu().numpy(),
                                     "spread": z.std(1).cpu().numpy()}))
    return pd.concat(out).merge(rows[["pos", "rts_id"]], on="pos").drop(columns="pos")


def train_run(name: str, d: Path, train: pd.DataFrame, test: pd.DataFrame, n_cache: int, cfg: dict,
              device: torch.device) -> pd.DataFrame:
    """Train one run for the fixed number of epochs and score its test rows; both survive a restart."""
    run, t = d / "runs" / name, cfg["training"]
    run.mkdir(parents=True, exist_ok=True)
    if (run / "scores.csv").exists():
        logger.info("%s: finished before", name)
        return pd.read_csv(run / "scores.csv")
    seed_everything(cfg["seed"], deterministic=False)
    model = VerdictFilter(cfg["model"]["backbone"], cfg["model"]["dropout"]).to(device)
    opt = torch.optim.AdamW([{"params": model.encoder.parameters(), "lr": t["encoder_lr"]},
                             {"params": model.head.parameters(), "lr": t["head_lr"]}], weight_decay=t["weight_decay"])
    per = len(train) // t["batch_size"]
    warm, total = t["warmup_epochs"] * per, t["epochs"] * per
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    ema, first = EMAModel(model, t["ema_decay"]), 0
    if (run / "last.pth").exists():
        c = torch.load(run / "last.pth", map_location=device, weights_only=False)
        model.load_state_dict(c["model"]), opt.load_state_dict(c["opt"]), sched.load_state_dict(c["sched"])
        ema.load_state_dict(c["ema"])
        first = c["epoch"]
    logger.info("%s: %d training tiles (%d rts, %d of 2024), %d test polygons, from epoch %d", name, len(train),
                (train.status == "rts").sum(), (train.year == 2024).sum(), len(test), first + 1)
    ds = TileSamples(d, train, n_cache, cfg, train=True)
    for epoch in range(first, t["epochs"]):
        ds.epoch = epoch
        model.train()
        losses = []
        for b in _loader(ds, cfg, True, t["batch_size"]):
            z = _forward(model, b["x"][:, 0], b["keep"][:, 0], device)
            loss = nn.functional.binary_cross_entropy_with_logits(z, b["y"].to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), t["grad_clip"])
            opt.step(), sched.step(), ema.update(model)
            losses.append(loss.detach())
        mean = float(torch.stack(losses).mean())
        logger.info("%s: epoch %d / %d, loss %.4f", name, epoch + 1, t["epochs"], mean)
        if not math.isfinite(mean):
            raise RuntimeError(f"{name}: the loss is not finite")
        tmp = run / "tmp.pth"
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "ema": ema.state_dict(), "epoch": epoch + 1}, tmp)
        tmp.replace(run / "last.pth")
    with ema.swap_in(model):
        out = score(model, d, test, n_cache, cfg, device)
        torch.save(model.state_dict(), run / "filter.pth")
    out.to_csv(run / "scores.csv", index=False)
    (run / "last.pth").unlink()
    return out


# --------------------------------------------------------------------------
# who trains and who is scored
# --------------------------------------------------------------------------
def training_rows(s: pd.DataFrame, test: pd.DataFrame, use_2024: bool, splits: tuple[str, ...] | None) -> pd.DataFrame:
    """Samples with a firm label, at least 10 km from every test polygon.

    Args:
        s: all samples.
        test: the test polygons of the run.
        use_2024: add the D1.0 tiles.
        splits: keep only these splits (None = all).
    """
    from scipy.spatial import cKDTree

    m = s["status"].isin(["rts", "false"]) & ~s["pos"].isin(test["pos"])
    if not use_2024:
        m &= s["year"] == 2025
    if splits is not None:
        m &= s["split"].isin(splits)
    gap, _ = cKDTree(test[["ea_x", "ea_y"]].to_numpy()).query(s[["ea_x", "ea_y"]].to_numpy(), k=1)
    return s[m & (gap >= BUFFER_M)]


def cmd_test(d: Path, cfg: dict) -> None:
    """Runs A and B, the choice between them, and C0 to C4 (docs/tile_filter.md §7.3)."""
    from sklearn.metrics import roc_auc_score

    s = pd.read_parquet(d / "samples.parquet")
    s["pos"] = np.arange(len(s))
    if not np.load(d / "done.npy").all():
        raise RuntimeError("the cache is not complete")
    device, n = torch.device("cuda" if torch.cuda.is_available() else "cpu"), len(s)
    sec6 = s[s["group"].isin(["e2", "fresh"])]
    auroc = {}
    for name, with_2024 in (("A", False), ("B", True)):
        out = train_run(name, d, training_rows(s, sec6, with_2024, ("train",)), sec6, n, cfg, device)
        m = out.merge(s.loc[s["group"] == "e2", ["rts_id", "status"]], on="rts_id")
        m = m[m["status"] != "open"]
        auroc[name] = float(roc_auc_score(m["status"] == "rts", m["logit"]))
    use = auroc["B"] >= auroc["A"] - cfg["choose_2024"]["max_auroc_loss"]
    (d / "choice.json").write_text(json.dumps({"auroc_e2": auroc, "use_2024": bool(use)}), encoding="utf-8")
    logger.info("AUROC on the val polygons: A %.4f, B %.4f; 2024 is %s", auroc["A"], auroc["B"], "used" if use else "not used")
    y25 = s[s["year"] == 2025]
    for k in sorted(y25["fold"].unique()):
        test = y25[y25["fold"] == k]
        train_run(f"C{k}", d, training_rows(s, test, use, None), test, n, cfg, device)
    (d / "ALL_DONE").write_text("ok", encoding="utf-8")


def main() -> int:
    """Command line entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["cache", "test"])
    ap.add_argument("--dir", required=True)
    ap.add_argument("--config", default="configs/tile_filter_verdicts.yaml")
    ap.add_argument("--limit", type=int, help="cache: at most this many samples of each year (a trial)")
    args = ap.parse_args()
    setup_logging()
    cfg, d = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")), Path(args.dir)
    build_cache(d, cfg, args.limit) if args.step == "cache" else cmd_test(d, cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
