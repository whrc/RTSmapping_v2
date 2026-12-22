"""Hash a staged subset in its bucket — the freeze record of `versions.yaml` (SCHEME 4).

A subset is frozen once its `sha256` is in the registry. The hash covers the files that
define its tiles and labels — `metadata.csv`, `splits.yaml`, `labels/` and `PLANET-RGB/`,
at the root or under `main/` and `holdout/` — as the sorted lines `path size crc32c` of
the bucket listing, so nothing is downloaded. Derived bands (`EXTRA*/`) and working files
are outside the hash: adding a band later does not break the freeze.

Usage:
    python scripts/subset_hash.py D1.0 --billing-project <project>   # prints the hash; exit 1
                                                                      # when it differs from the registry
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import re
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.check_versions import subset_root  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

HASHED = re.compile(r"(?:main/|holdout/)?(?:metadata\.csv|splits\.yaml|labels/.+|PLANET-RGB/.+)")


def digest(listing: list[tuple[str, str, str]]) -> tuple[str, int]:
    """sha256 over the hashed files of a subset.

    Args:
        listing: (path relative to the subset root, size, crc32c) of every object under it.

    Returns:
        (hex digest, number of files hashed).
    """
    lines = sorted(f"{path} {size} {crc}" for path, size, crc in listing if HASHED.fullmatch(path))
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest(), len(lines)


def list_bucket(root: str, billing: str | None) -> list[tuple[str, str, str]]:
    """(relative path, size, crc32c) of every object under a gs:// root."""
    prefix = root.rstrip("/").split("/", 3)[3] + "/"
    cmd = [shutil.which("gcloud") or "gcloud", "storage", "objects", "list", f"{root.rstrip('/')}/**",
           "--format=value(name,size,crc32c_hash)"] + (["--billing-project", billing] if billing else [])
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    rows = [line.split("\t") for line in out.splitlines() if line.strip()]
    return [(name[len(prefix):], size, crc) for name, size, crc in rows]


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("subset", help="a subset name registered in versions.yaml")
    p.add_argument("--billing-project", help="payer for a Requester Pays bucket")
    args = p.parse_args(argv)

    reg = yaml.safe_load((Path(__file__).resolve().parent.parent / "versions.yaml").read_text(encoding="utf-8"))
    subset = next((s for s in reg.get("subsets", []) if s["name"] == args.subset), None)
    if subset is None:
        logger.error("%s is not a registered subset — add its name to versions.yaml first", args.subset)
        return 1
    value, n = digest(list_bucket(subset_root(reg, subset), args.billing_project))
    logger.info("%s  (%d files under %s)", value, n, subset_root(reg, subset))
    if "sha256" not in subset:
        logger.info("not frozen yet: add `sha256: %s` to the subset's entry", value)
        return 0
    if subset["sha256"] != value:
        logger.error("MISMATCH: versions.yaml records %s — a hashed file changed after the freeze", subset["sha256"])
        return 1
    logger.info("matches versions.yaml")
    return 0


if __name__ == "__main__":
    sys.exit(main())
