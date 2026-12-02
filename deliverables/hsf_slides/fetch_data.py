"""Copy the delivered products the slides read into ``data/``.

Run from this folder: ``python fetch_data.py``. Files already present are skipped.
"""
from __future__ import annotations

import logging
import shutil
import subprocess
import urllib.request
from pathlib import Path

import yaml

HERE = Path(__file__).parent
log = logging.getLogger("fetch_data")


def load_config() -> dict:
    """Read ``config.yaml`` next to this file."""
    return yaml.safe_load((HERE / "config.yaml").read_text(encoding="utf-8"))


def main() -> int:
    """Copy every file listed in the config; return 0 on success."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cfg = load_config()
    data = HERE / cfg["data_dir"]
    data.mkdir(exist_ok=True)
    gsutil = shutil.which("gsutil") or shutil.which("gsutil.cmd")
    for name in cfg["files"]:
        name = name.format(cut=cfg["review_cut"])
        if (data / name).exists():
            log.info("have %s", name)
            continue
        log.info("copy %s", name)
        subprocess.run([gsutil, "cp", f"{cfg['products_uri']}/{name}", str(data / name)], check=True)
    fonts = HERE / "fonts"
    fonts.mkdir(exist_ok=True)
    for name, url in cfg["fonts"].items():
        if not (fonts / name).exists():
            log.info("download %s", name)
            urllib.request.urlretrieve(url, fonts / name)
    if not (fonts / "AlbertSans-Regular.ttf").exists():      # static weights from the variable font
        from fontTools.ttLib import TTFont
        from fontTools.varLib.instancer import instantiateVariableFont
        for weight, label in ((400, "Regular"), (500, "Medium"), (600, "SemiBold")):
            instantiateVariableFont(TTFont(fonts / "AlbertSans-VF.ttf"), {"wght": weight},
                                    updateFontNames=True).save(fonts / f"AlbertSans-{label}.ttf")
    arts = data / cfg["arts_file"]
    if not arts.exists():
        log.info("download %s", cfg["arts_file"])
        urllib.request.urlretrieve(cfg["arts_url"], arts)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
