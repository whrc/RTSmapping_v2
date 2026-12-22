"""Tests for scripts/subset_hash.py — the freeze hash of a staged subset (versions.yaml SCHEME 4).

Listings are synthetic; no bucket, no network.
"""

from __future__ import annotations

from scripts.subset_hash import digest

LISTING = [("metadata.csv", "10", "aa=="), ("splits.yaml", "5", "bb=="),
           ("labels/t1.tif", "7", "cc=="), ("PLANET-RGB/t1.tif", "9", "dd==")]


def test_hash_ignores_listing_order_and_unhashed_files():
    extra = [("EXTRA/t1.tif", "3", "ee=="), ("metadata.csv.pre_hotfix", "10", "ff=="),
             ("labels_noignore_train/t1.tif", "7", "gg=="), ("qc/report.json", "1", "hh==")]
    assert digest(LISTING) == digest(list(reversed(LISTING)) + extra)
    assert digest(LISTING)[1] == 4


def test_hash_changes_when_a_label_or_the_tile_list_changes():
    base = digest(LISTING)[0]
    relabelled = [r if r[0] != "labels/t1.tif" else ("labels/t1.tif", "7", "zz==") for r in LISTING]
    assert digest(relabelled)[0] != base
    assert digest(LISTING + [("PLANET-RGB/t2.tif", "9", "dd==")])[0] != base


def test_main_and_holdout_folders_of_a_mined_subset_are_hashed():
    mined = [("main/metadata.csv", "10", "aa=="), ("holdout/metadata.csv", "4", "bb=="),
             ("main/labels/t1_2025.tif", "7", "cc=="), ("holdout/PLANET-RGB/t2_2025.tif", "9", "dd=="),
             ("main/version.json", "2", "ee=="), ("main/EXTRA/t1_2025.tif", "3", "ff==")]
    assert digest(mined)[1] == 4
