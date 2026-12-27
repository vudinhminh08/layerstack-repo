"""Unit tests of the method and of the statistics (CPU, synthetic inputs only)."""
import numpy as np
import pytest
import torch

from spoofgen import copying, direct, extractor as E, identity as ID, stats
from spoofgen.generator import Generator, build_discriminator, noise_seed, render, to_uint8
from spoofgen.losses import StructuralLoss
from spoofgen.pad.data import quantize_8bit


def fingerprint_like(h=512, w=512, period=10.0, seed=0):
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    th = 0.3 + 0.002 * (x - w / 2)
    img = 0.5 + 0.4 * np.cos(2 * np.pi * (x * np.cos(th) + y * np.sin(th)) / period)
    mask = ((x - w / 2) / 180) ** 2 + ((y - h / 2) / 220) ** 2 <= 1
    img = np.where(mask, img, 0.0) + np.random.default_rng(seed).normal(0, 0.02, (h, w))
    return np.clip(img, 0, 1).astype(np.float32)


@pytest.fixture(scope="module")
def B():
    return E.extract_b(fingerprint_like())


def test_extractor_channels(B):
    assert B.shape == (4, 512, 512) and B.dtype == np.float32
    supp = B[0] > 0.5
    assert supp.any() and not supp.all()
    assert np.all(B[1:, ~supp] == 0)                              # every channel is multiplied by the support
    assert B[1].min() >= 0 and B[1].max() <= 1
    assert np.all(np.hypot(B[2], B[3]) < 1)                       # p_c = tanh(.) in [0, 1)


def test_ridge_image_formula(B):
    r = E.ridge_image(B)
    supp = B[0] > 0.5
    assert np.allclose(r[supp], 0.5 + 0.45 * B[2][supp], atol=1e-5)
    assert np.all(r[~supp] == 0)


def test_generator_size_and_determinism(B):
    G = Generator().eval()
    assert sum(p.numel() for p in G.parameters()) == 3_405_889
    x = torch.from_numpy(B)[None]
    a = render(G, x, torch.tensor([0]), [noise_seed("f", "gb_latex")])
    b = render(G, x, torch.tensor([0]), [noise_seed("f", "gb_latex")])
    assert a.shape == (1, 1, 512, 512) and torch.equal(a, b) and a.abs().max() <= 1
    assert to_uint8(a[0, 0]).dtype == np.uint8


def test_discriminator_two_scales():
    D = build_discriminator()
    out = D(torch.zeros(1, 1, 256, 256), torch.tensor([3]))
    assert len(out) == 2 and out[0][-1].shape[1] == 1


def test_structural_loss_zero_for_identical_images(B):
    ridge = torch.from_numpy(E.ridge_image(B) * 2 - 1)[None, None]
    sup = torch.from_numpy(B[0])[None, None]
    assert float(StructuralLoss()(ridge, ridge, sup)) < 1e-6


def test_quantize_8bit_is_on_grid():
    x = np.linspace(-1, 1, 1001)
    q = quantize_8bit(x).astype(np.float32)
    assert np.allclose(quantize_8bit(q).astype(np.float32), q)
    assert len(np.unique(q)) <= 256


def test_threshold_at_fmr():
    imp = np.random.default_rng(0).normal(size=1000)
    for f in (0.01, 0.001):
        t = ID.threshold_at_fmr(imp, f)
        assert np.sum(imp >= t) <= np.floor(f * len(imp))


def _runs(rng, n_groups=3, n_runs=4, shift=1.0):
    people_l = np.repeat(np.arange(10), 5).astype(str); people_s = np.repeat(np.arange(8), 5).astype(str)
    out = []
    for g in range(n_groups):
        for _ in range(n_runs):
            out.append(stats.Run(live=rng.normal(size=50), spoof=rng.normal(shift, 1, size=40), live_people=people_l,
                                 spoof_people=people_s, detector="d", group=f"g{g}"))
    return out


def test_group_bootstrap_draws_whole_groups():
    rng = np.random.default_rng(0); runs = _runs(rng)
    chosen = stats._resample_runs(runs, np.random.default_rng(1))
    assert len(chosen) == len(runs)
    groups = [r.group for r in chosen]
    for i in range(0, len(groups), 4):                          # each block of runs comes from one drawn group
        assert len(set(groups[i:i + 4])) == 1


def test_bootstrap_median_and_diff():
    rng = np.random.default_rng(0); a, b = _runs(rng, shift=1.5), _runs(rng, shift=0.0)
    m = stats.bootstrap_median(a, n_boot=200, seed=1)
    assert m["lo"] <= m["median"] <= m["hi"]
    d = stats.bootstrap_diff(a, b, n_boot=200, seed=3)
    assert d["lo"] > 0
    assert stats.gap_closure(75.0, 50.0, 100.0) == 50.0


def test_memorization_flags_exact_copy():
    rng = np.random.default_rng(0); ref = rng.integers(0, 255, (5, 32, 32)).astype(np.uint8)
    r = copying.memorization(ref[:2], ref)
    assert r["copy"].all() and np.all(r["d1"] == 0)


def test_direct_lut_is_monotonic():
    rng = np.random.default_rng(0)
    lut = direct.matching_lut(rng.uniform(-1, 1, 5000), rng.normal(0, 0.3, 5000))
    assert np.all(np.diff(lut) >= 0)


def test_reader_size():
    from spoofgen.reader import Readout
    n = sum(p.numel() for p in Readout(4).parameters())
    assert 0.24e6 < n < 0.27e6


def test_fidelity_png_projection():
    from spoofgen.fidelity import set_to_uint8
    x = np.array([[1.0, -1.0, 0.0, 0.5, 2.0]], np.float16)
    assert set_to_uint8(x).tolist() == [[0, 255, 128, 64, 0]]


def test_runs_of_requires_detector_seeds(tmp_path):
    import json
    import sys
    sys.path.insert(0, "reproduce")
    from common import Arms
    for k in list(range(2, 12)):
        (tmp_path / "a" / f"s{k}").mkdir(parents=True)
        (tmp_path / "a" / f"s{k}" / "predictions.csv").write_text("")
    A = Arms(str(tmp_path))
    with pytest.raises(ValueError, match="seeds 1..10"):
        A.runs_of("a", "gb_latex", expect=10)
    lay = tmp_path / "lay.json"
    lay.write_text(json.dumps({"b": f"{tmp_path}/*/s3/predictions.csv"}))
    (tmp_path / "c" / "s3").mkdir(parents=True); (tmp_path / "c" / "s3" / "predictions.csv").write_text("")
    with pytest.raises(ValueError, match="repeated"):
        Arms(str(tmp_path), str(lay)).runs_of("b", "gb_latex")


def test_reader_int8_inputs_equal_normalized():
    from spoofgen import reader as RD
    rng = np.random.default_rng(0)
    q = rng.integers(-127, 128, (3, 4, 256, 256)).astype(np.int8); q[:, 0] = np.abs(q[:, 0])
    f = (q.astype(np.float32) / 127).astype(np.float16).astype(np.float32)
    assert np.array_equal(RD.dequantize(q), f)
    torch.manual_seed(0); net = RD.Readout(4)
    d1, m1 = RD.descriptors(net, q, [0, 1, 2, 3], "cpu"); d2, m2 = RD.descriptors(net, f, [0, 1, 2, 3], "cpu")
    assert np.array_equal(d1, d2) and np.array_equal(m1, m2) and m1.max() <= 1
