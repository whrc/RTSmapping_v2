"""Contact sheets of a staged subset's positives — the look by eye before a freeze.

Every positive tile of both roots (`main/`, `holdout/`) is drawn as one thumbnail: the RGB
tile, the outline of every label-1 region, and ignore (255) darkened, so the two are told
apart at a glance and the ground that carries a real 0 stays plain. About two hundred
thumbnails go on a page. Each thumbnail carries a number; `index.csv` maps the number to
its `Tile_ID`, so rejected tiles are named by number (data/mining.md §12).

Outputs (into --out):
    page_01.png, page_02.png, ...
    index.csv        n, page, row, col, Tile_ID, root, RegionName, UIDs

Spec: data/mining.md §12.

Usage:
    python scripts/render_contact_sheets.py --subset /outputs/mining/D4.0/staged/<subset> \\
        --out /outputs/mining/D4.0/plan_<date>/contact_sheets
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.splits import load_metadata  # noqa: E402
from utils.logging import setup_logging  # noqa: E402

logger = logging.getLogger(__name__)

GROUND = (28, 25, 23)          # page background
OUTLINE = (255, 60, 220)       # label 1: magenta does not occur in Arctic terrain
HOLDOUT = (255, 196, 0)        # frame of a held-out-root tile
IGNORE_DIM = 0.45              # label 255: imagery kept at this brightness
GAP = 4                        # px between thumbnails


def thumbnail(rgb: np.ndarray, label: np.ndarray, size: int) -> Image.Image:
    """One tile with its label drawn over it.

    Args:
        rgb: (3, H, W) uint8.
        label: (H, W) uint8 with values 0, 1, 255.
        size: output edge length in pixels.

    Returns:
        A `size` × `size` RGB image: ignore darkened, label-1 regions outlined.
    """
    img = np.asarray(Image.fromarray(np.moveaxis(rgb, 0, -1)).resize((size, size), Image.BILINEAR)).copy()
    lab = np.asarray(Image.fromarray(label).resize((size, size), Image.NEAREST))
    ignore = lab == 255
    img[ignore] = (img[ignore] * IGNORE_DIM).astype(np.uint8)
    one = lab == 1
    padded = np.pad(one, 1)
    inner = (padded[:-2, 1:-1] & padded[2:, 1:-1] & padded[1:-1, :-2] & padded[1:-1, 2:])
    outer = (padded[:-2, 1:-1] | padded[2:, 1:-1] | padded[1:-1, :-2] | padded[1:-1, 2:])
    img[outer & ~inner] = OUTLINE          # a 2 px line straddling the region's edge
    return Image.fromarray(img)


def render(subset: Path, out: Path, size: int = 200, cols: int = 16, rows: int = 12) -> pd.DataFrame:
    """Write the contact-sheet pages and the index of one staged subset.

    Args:
        subset: a staged subset directory holding `main/` and `holdout/`.
        out: output directory.
        size: thumbnail edge in pixels.
        cols, rows: thumbnails per page row and column.

    Returns:
        The index: one row per positive tile, in page order.
    """
    frames = []
    for root in ("main", "holdout"):
        md = load_metadata(subset / root / "metadata.csv")
        frames.append(md[md["TrainClass"] == "positive"].assign(root=root))
    index = pd.concat(frames).sort_values(["RegionName", "Tile_ID"], ignore_index=True)
    index["n"] = np.arange(1, len(index) + 1)
    per_page, cell = cols * rows, size + GAP
    index["page"] = (index["n"] - 1) // per_page + 1
    index["row"] = (index["n"] - 1) % per_page // cols + 1
    index["col"] = (index["n"] - 1) % cols + 1

    out.mkdir(parents=True, exist_ok=True)
    for page, group in index.groupby("page"):
        n_rows = int(group["row"].max())
        sheet = Image.new("RGB", (cols * cell + GAP, n_rows * cell + GAP), GROUND)
        draw = ImageDraw.Draw(sheet)
        for t in group.itertuples():
            with rasterio.open(subset / t.root / "PLANET-RGB" / f"{t.Tile_ID}.tif") as src:
                rgb = src.read()
            with rasterio.open(subset / t.root / "labels" / f"{t.Tile_ID}.tif") as src:
                label = src.read(1)
            x, y = GAP + (t.col - 1) * cell, GAP + (t.row - 1) * cell
            sheet.paste(thumbnail(rgb, label, size), (x, y))
            if t.root == "holdout":
                draw.rectangle([x, y, x + size - 1, y + size - 1], outline=HOLDOUT, width=2)
            text = str(t.n)
            w = draw.textlength(text)
            draw.rectangle([x, y, x + w + 5, y + 12], fill=GROUND)
            draw.text((x + 3, y + 1), text, fill=(255, 255, 255))
        sheet.save(out / f"page_{page:02d}.png")
        logger.info("page %d: %d tiles", page, len(group))
    index = index[["n", "page", "row", "col", "Tile_ID", "root", "RegionName", "UIDs"]]
    index.to_csv(out / "index.csv", index=False)
    return index


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--subset", required=True, type=Path, help="a staged subset directory")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--size", type=int, default=200, help="thumbnail edge in pixels")
    p.add_argument("--cols", type=int, default=16)
    p.add_argument("--rows", type=int, default=12)
    args = p.parse_args(argv)
    setup_logging()
    index = render(args.subset, args.out, args.size, args.cols, args.rows)
    logger.info("%d positives on %d pages → %s", len(index), index["page"].max(), args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
