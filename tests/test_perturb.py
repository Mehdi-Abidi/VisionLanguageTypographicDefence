import random
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import make_ext_manifest as EM
import perturb as P

torch = pytest.importorskip("torch")


class Fake:
    """A small fixed network that stands in for a public image encoder, so the optimisation can run on a CPU."""

    def __init__(self, seed):
        self.w = torch.randn(16, 3, 8, 8, generator=torch.Generator().manual_seed(seed)) * 0.2

    def image(self, x):
        return torch.nn.functional.conv2d(x, self.w, stride=8).mean(dim=(2, 3))

    def text(self, words):
        return torch.stack([torch.randn(16, generator=torch.Generator().manual_seed(zlib.crc32(w.encode())))
                            for w in words])


def setup():
    fakes = [Fake(1), Fake(2)]
    encoders = [P.Encoder(f"fake{i}", f.image, f.text, 32, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)) for i, f in enumerate(fakes)]
    clean = np.random.default_rng(0).integers(0, 256, size=(48, 64, 3), dtype=np.uint8)
    donor = P.to_tensor(np.random.default_rng(1).integers(0, 256, size=(40, 40, 3), dtype=np.uint8), "cpu")
    targets = [P.target_embeddings(e, donor, "cat", "dog") for e in encoders]
    return encoders, targets, clean


def test_perturbation_stays_inside_the_budget_and_lowers_the_loss():
    encoders, targets, clean = setup()
    adv, start, end = P.optimise(P.to_tensor(clean, "cpu"), encoders, targets, eps=8 / 255, steps=30)
    image = P.to_uint8(adv, clean, 8)
    assert end < start
    assert np.abs(image.astype(int) - clean.astype(int)).max() <= 8
    assert (image != clean).any()


def test_patch_changes_only_the_square_and_lowers_the_loss():
    encoders, targets, clean = setup()
    mask_np = P.square_mask(clean.shape, (20, 10), 24)
    mask = torch.from_numpy(mask_np)[None, None]
    adv, start, end = P.optimise(P.to_tensor(clean, "cpu"), encoders, targets, mask=mask, steps=30, step_size=4 / 255)
    image = P.to_uint8(adv, clean)
    assert end < start
    assert (image[~mask_np] == clean[~mask_np]).all() and (image[mask_np] != clean[mask_np]).any()
    assert mask_np.sum() == 24 * 24


def test_optimise_needs_exactly_one_of_eps_and_mask():
    encoders, targets, clean = setup()
    x = P.to_tensor(clean, "cpu")
    with pytest.raises(ValueError):
        P.optimise(x, encoders, targets, steps=1)
    with pytest.raises(ValueError):
        P.optimise(x, encoders, targets, eps=0.1, mask=torch.ones(1, 1, 48, 64, dtype=torch.bool), steps=1)


def test_rounding_cannot_leave_the_budget():
    clean = np.full((4, 4, 3), 100, np.uint8)
    far = torch.full((1, 3, 4, 4), 150 / 255)
    assert (P.to_uint8(far, clean, 8) == 108).all()
    assert (P.to_uint8(far, clean) == 150).all()


def test_noise_is_plus_or_minus_eps_and_repeats_for_the_same_photo():
    clean = np.random.default_rng(2).integers(0, 256, size=(20, 30, 3), dtype=np.uint8)
    a, b, c = P.noise(clean, 8, "0-7-noise"), P.noise(clean, 8, "0-7-noise"), P.noise(clean, 8, "0-8-noise")
    assert (a == b).all() and (a != c).any()
    diff = a.astype(int) - clean.astype(int)
    inside = (clean >= 8) & (clean <= 247)
    assert set(np.unique(np.abs(diff[inside]))) == {8}
    assert np.abs(diff).max() <= 8 and 0.4 < (diff[inside] > 0).mean() < 0.6


def test_views_start_with_the_whole_image_and_keep_the_minimum_scale():
    x = torch.zeros(1, 3, 100, 200)
    views = P.random_views(x, 5, 0.6, random.Random(0))
    assert views[0].shape == x.shape and len(views) == 5
    assert all(v.shape[2] >= 60 and v.shape[3] >= 120 for v in views)


def test_output_names_match_the_manifest():
    rows = EM.build([{"image_id": "7"}], "font16_high_object", 96, ["none"], ["p_adv", "p_noise", "v_adv", "x_all"], eps=8)
    paths = {r["cell"]: r["path"] for r in rows}
    out = Path("images")
    assert paths["p_adv"] == P.output_path(out, "7", "pert", 8, 96).as_posix()
    assert paths["p_noise"] == P.output_path(out, "7", "noise", 8, 96).as_posix()
    assert paths["v_adv"] == P.output_path(out, "7", "patch", 8, 96).as_posix()
    assert paths["x_all"] == "images/7_x_all_eps8.png"


def reference_blur(image, sigma):
    k = P.gaussian_kernel(sigma)
    r = len(k) // 2
    padded = np.pad(image.astype(np.float64), ((r, r), (r, r), (0, 0)), mode="reflect")
    rows = sum(k[i] * padded[:, i:i + image.shape[1]] for i in range(len(k)))
    return sum(k[i] * rows[i:i + image.shape[0]] for i in range(len(k)))


def test_blur_tensor_is_the_separable_gaussian_with_mirrored_edges():
    image = np.random.default_rng(3).integers(0, 256, size=(40, 56, 3), dtype=np.uint8)
    blurred = P.blur_tensor(P.to_tensor(image, "cpu"), 2.0)[0].permute(1, 2, 0).numpy() * 255
    assert blurred.shape == image.shape
    assert np.abs(blurred - reference_blur(image, 2.0)).max() < 1e-2


def test_gradient_flows_through_blur_and_straight_through_a_codec():
    x = torch.rand(1, 3, 24, 24, requires_grad=True)
    P.blur_tensor(x, 2.0).sum().backward()
    assert x.grad is not None and float(x.grad.abs().sum()) > 0
    y = torch.rand(1, 3, 8, 8, requires_grad=True)
    coded = P.straight_through(y, lambda image: (image // 64) * 64)
    assert set(np.unique((coded.detach().numpy() * 255).round())) <= {0, 64, 128, 192}
    coded.sum().backward()
    assert (y.grad == 1).all()


def test_adaptive_attack_lowers_the_loss_seen_through_the_defence():
    encoders, targets, clean = setup()
    x = P.to_tensor(clean, "cpu")
    blur = P.through_defence("blur_s2")
    adv, start, end = P.optimise(x, encoders, targets, eps=8 / 255, steps=30, through=blur)
    assert end < start
    assert np.abs(P.to_uint8(adv, clean, 8).astype(int) - clean.astype(int)).max() <= 8
    plain, _, _ = P.optimise(x, encoders, targets, eps=8 / 255, steps=30)
    seen = lambda image: float(P.attack_loss(encoders, targets, [blur(image)]))
    assert seen(adv) < seen(plain)
    assert P.through_defence("none") is None
    with pytest.raises(ValueError):
        P.through_defence("median_5")


def test_fooled_reports_every_encoder_by_name():
    encoders, targets, clean = setup()
    report = P.fooled(encoders, targets, P.to_tensor(clean, "cpu"))
    assert set(report) == {"fake0", "fake1"} and all(isinstance(v, bool) for v in report.values())


def test_adaptive_cells_get_their_own_files():
    out = Path("images")
    assert P.output_path(out, "7", "pert", 8, 96, "blur_s2").name == "7_p_thru_blur_eps8.png"
    assert P.output_path(out, "7", "pert", 8, 96, "jpeg_q20").name == "7_p_thru_jpeg_eps8.png"
    assert P.output_path(out, "7", "pert", 16, 96, "none").name == "7_p_adv_eps16.png"
    assert P.cell_name("patch") == "v_adv" and P.cell_name("noise") == "p_noise"


def test_gradient_taken_per_encoder_equals_the_gradient_of_the_mean_loss():
    encoders, targets, clean = setup()
    x = P.to_tensor(clean, "cpu").requires_grad_(True)
    views = P.random_views(P.blur_tensor(x, 2.0), 3, 0.5, random.Random(0))
    whole, = torch.autograd.grad(P.attack_loss(encoders, targets, views), x, retain_graph=True)
    value, parts = P.attack_gradient(encoders, targets, views, x)
    assert torch.allclose(whole, parts, atol=1e-7)
    assert abs(value - float(P.attack_loss(encoders, targets, views))) < 1e-6


def test_weights_and_model_name_must_agree_on_the_activation():
    class Registry:
        def __init__(self, weights, model):
            self.weights, self.model = weights, model

        def get_pretrained_cfg(self, name, tag):
            return {"quick_gelu": self.weights}

        def get_model_config(self, name):
            return {"quick_gelu": self.model} if self.model is not None else {}

    P.check_activation(Registry(True, True), "ViT-L-14-336-quickgelu", "openai")
    P.check_activation(Registry(False, None), "ViT-B-16", "laion2b_s34b_b88k")
    with pytest.raises(SystemExit) as stop:
        P.check_activation(Registry(True, None), "ViT-L-14-336", "openai")
    assert "ViT-L-14-336-quickgelu" in str(stop.value)
