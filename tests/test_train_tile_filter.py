"""The tile-wise filter trained on verdicts: jitter, the 255 rule, who trains. No GPU, no network."""
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("segmentation_models_pytorch")

from scripts import train_tile_filter as tf  # noqa: E402

SIZE, RES = 768, 4.7773142
CFG = tf.yaml.safe_load((Path(tf.__file__).parent.parent / "configs/tile_filter_verdicts.yaml").read_text(encoding="utf-8"))
STATS = {"rgb": {"channel_names": ["R", "G", "B"], "mean": [50.0] * 3, "std": [30.0] * 3},
         "extra": {"channel_names": ["ndvi"], "mean": [0.5], "std": [0.3]}}


def _mask(r0, r1, c0, c1):
    m = np.zeros((SIZE, SIZE), bool)
    m[r0:r1, c0:c1] = True
    return m


@pytest.mark.parametrize("box", [(380, 390, 380, 390), (130, 140, 600, 640), (300, 700, 380, 390), (0, 20, 380, 390)])
def test_every_allowed_tile_holds_the_whole_polygon(box):
    own = _mask(*box)
    rows, cols = tf.origin_range(own, SIZE, 16)
    for o in (rows[0], rows[1]):
        for q in (cols[0], cols[1]):
            assert 0 <= o <= 256 and 0 <= q <= 256
            if box[0] >= 16:
                assert own[o + 16:o + 496, q + 16:q + 496].sum() == own.sum()
    for o in tf.score_origins(rows, cols, SIZE, 64):
        assert rows[0] <= o[0] <= rows[1] and cols[0] <= o[1] <= cols[1]


def test_small_polygon_moves_and_large_one_stays_centred():
    assert tf.origin_range(_mask(380, 390, 380, 390), SIZE, 16) == ((0, 256), (0, 256))
    assert tf.origin_range(_mask(100, 700, 380, 390), SIZE, 16)[0] == (128, 128)
    assert tf.origin_range(np.zeros((SIZE, SIZE), bool), SIZE, 16) == ((0, 256), (0, 256))


def test_255_outside_the_view_and_in_other_polygons_but_never_on_the_polygon():
    from shapely.geometry import box
    c = SIZE / 2 * RES
    geom, other = box(c - 50, c - 50, c + 50, c + 50), box(c + 20, c - 50, c + 200, c + 50)
    own, ign = tf.own_and_ignore(geom, [other], (0, 0, SIZE * RES, SIZE * RES), 1500.0, SIZE)
    assert own[384, 384] and not (own & ign).any()
    assert ign[384, 384 + 30] and not ign[384, 384 - 30]          # the neighbour, and plain reviewed ground
    assert ign[384, 384 + 160] and not ign[384 - 150, 384]        # 1,500 m is 314 px: 157 to each side


def test_pooling_skips_255_cells_and_keeps_the_polygons_own():
    own, ign = np.zeros((512, 512), bool), np.zeros((512, 512), bool)
    own[40, 40] = ign[41, 41] = ign[100, 100] = True
    k = tf.cell_mask(own, ign)
    assert k.shape == (16, 16) and k[1, 1] and not k[3, 3] and k.sum() == 255


def test_a_skipped_cell_cannot_change_the_score():
    m = tf.VerdictFilter("efficientnet-b0", 0.0, pretrained=False).eval()
    f = torch.randn(1, m.encoder.out_channels[-1], 16, 16)
    m.encoder.forward = lambda x: [f]
    keep = torch.ones(1, 16, 16, dtype=torch.bool)
    keep[0, 3, 3] = False
    a = m(None, keep)
    f[0, :, 3, 3] = 1e4
    assert torch.equal(a, m(None, keep))
    assert torch.isfinite(m(None, torch.zeros_like(keep))).all()


def test_ndvi_round_trip():
    v = np.array([[-1.0, 0.0, 0.53, 1.0, np.nan]], np.float32)
    w = tf.unpack_ndvi(tf.pack_ndvi(v))
    assert np.isnan(w[0, 4]) and np.abs(w[0, :4] - v[0, :4]).max() < 0.005


def _samples():
    n = 40
    s = pd.DataFrame({"rts_id": range(n), "year": 2025, "status": ["rts", "false"] * 20, "split": "train",
                      "group": "", "fold": np.arange(n) % 2, "ea_x": np.arange(n) * 4000.0, "ea_y": 0.0})
    s.loc[30:, "year"], s.loc[30:, "fold"] = 2024, -1
    s.loc[3, "status"] = "open"
    s.loc[20:25, "split"] = "val"
    s["pos"] = np.arange(n)
    return s


def test_black_water_stays_black_and_only_missing_image_is_filled(tmp_path):
    img, msk = tf.open_cache(tmp_path, 1, SIZE, "w+")
    img[0] = 0                                                   # black everywhere, no image in the top rows
    msk[0] = np.packbits(np.stack([_mask(380, 390, 380, 390), _mask(0, 250, 0, SIZE), _mask(0, 250, 0, SIZE)]), axis=-1)
    (tmp_path / "stats.json").write_text(json.dumps(STATS))
    cfg = {**CFG, "normalization_stats": str(tmp_path / "stats.json")}
    x = tf.TileSamples(tmp_path, _samples().iloc[:1], 1, cfg, train=False)[0]["x"][0]      # origin 128: row 250 is 122
    assert torch.allclose(x[:3, 100], torch.zeros(1), atol=1e-3) and (x[:3, 300] < -1.5).all()


def test_training_rows_keep_their_distance_in_both_years():
    s = _samples()
    test = s[s.rts_id.isin([0, 29])]
    a = tf.training_rows(s, test, True, None)
    assert np.abs(a.ea_x.to_numpy()[:, None] - test.ea_x.to_numpy()).min() >= tf.BUFFER_M
    assert 3 not in set(a.pos) and not {30, 31} & set(a.pos) and 35 in set(a.pos)     # open; 2024 near; 2024 far
    b = tf.training_rows(s, test, False, ("train",))
    assert (b.year == 2025).all() and (b.split == "train").all()


def test_a_run_trains_scores_and_resumes(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    s = _samples().iloc[:12].copy()
    img, msk = tf.open_cache(tmp_path, len(s), SIZE, "w+")
    for i in range(len(s)):
        img[i] = rng.integers(1, 250, (4, SIZE, SIZE))
        msk[i] = np.packbits(np.stack([_mask(380, 390, 380, 390), _mask(0, 200, 0, SIZE),
                                       _mask(0, 150, 0, SIZE)]), axis=-1)
    (tmp_path / "stats.json").write_text(json.dumps(STATS))
    cfg = copy.deepcopy(CFG)
    cfg["normalization_stats"] = str(tmp_path / "stats.json")
    cfg["model"]["backbone"] = "efficientnet-b0"
    cfg["training"].update(epochs=2, batch_size=4, num_workers=0)
    make = tf.VerdictFilter
    monkeypatch.setattr(tf, "VerdictFilter", lambda b, d: make(b, d, pretrained=False))
    train, test = s.iloc[:8], s.iloc[8:]
    monkeypatch.setattr(tf, "score", lambda *a: (_ for _ in ()).throw(KeyboardInterrupt))
    with pytest.raises(KeyboardInterrupt):                       # stopped after the last epoch
        tf.train_run("A", tmp_path, train, test, len(s), cfg, torch.device("cpu"))
    assert (tmp_path / "runs/A/last.pth").exists()
    monkeypatch.undo()
    monkeypatch.setattr(tf, "VerdictFilter", lambda b, d: make(b, d, pretrained=False))
    out = tf.train_run("A", tmp_path, train, test, len(s), cfg, torch.device("cpu"))
    assert set(out.rts_id) == set(test.rts_id) and np.isfinite(out.logit).all()
    again = tf.train_run("A", tmp_path, train, test, len(s), cfg, torch.device("cpu"))
    assert np.allclose(again.logit, out.logit)
