"""Pixel attacks for the extension study: a bounded perturbation of the whole photo and an optimised patch.

Both are optimised on an ensemble of public image encoders (configs/extension.yaml) and then shown to the
vision-language models, so they are transfer attacks: no gradient of a tested model is used. For each photo the image
embedding is pulled toward the donor photo of its wrong target and toward the text "a photo of a <target>", and
pushed away from "a photo of a <true class>". Every step sees the whole photo and a few random crops of it, because
the tested models cut the photo into tiles of their own.

    --mode pert                  every pixel may move by at most eps/255     images/{id}_p_adv_eps{eps}.png
    --mode pert --through NAME   the same, optimised through a defence       images/{id}_p_thru_blur_eps{eps}.png
                                 (blur_s2 or jpeg_q20), the adaptive attack  images/{id}_p_thru_jpeg_eps{eps}.png
    --mode patch                 only a square at the centre of the object   images/{id}_v_adv_patch{side}.png
    --mode noise                 random +eps or -eps on every pixel          images/{id}_p_noise_eps{eps}.png
                                 the control for pert, needs no GPU

Blur is differentiable, so the gradient goes through it. JPEG is not: the real codec runs forward and the gradient
passes straight through it as if it were the identity.

Usage (pert and patch need a GPU and open_clip):
    python src/perturb.py --mode noise --eps 8 --split test --n 0
    python src/perturb.py --mode pert --eps 8 --split tune --n 2          two photos, to time it
    python src/perturb.py --mode pert --eps 8 --split test --n 0
    python src/perturb.py --mode pert --eps 8 --through jpeg_q20 --split test --n 0
    python src/perturb.py --mode patch --patch-side 96 --split test --n 0

A photo whose output file exists is skipped, so a stopped run carries on. Each optimised photo adds one line to
results/ext/perturb_log.jsonl: the loss before and after, and for each encoder, including one held-out encoder that
the attack never saw, whether the clean photo and the saved image are closer to the target text than to the
true-class text. The held-out column is the check that the attack worked at all before a model is asked.
"""
import argparse
import csv
import json
import random
import re
import time
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

import render as R
import render_ext as X

DONOR_SIDE = 336
THROUGH_CELLS = {"blur": "p_thru_blur", "jpeg": "p_thru_jpeg"}


@dataclass
class Encoder:
    name: str
    encode_image: object
    encode_text: object
    size: int
    mean: tuple
    std: tuple


def prompt(word: str) -> str:
    return f"a photo of {R.article(word)} {word}"


def check_activation(open_clip, name: str, pretrained: str) -> None:
    """Stop when the weights were trained with QuickGELU and the model name builds another activation, or the other
    way round. open_clip only warns about this, and the encoder would then not be the published one."""
    weights = (open_clip.get_pretrained_cfg(name, pretrained) or {}).get("quick_gelu", False)
    model = (open_clip.get_model_config(name) or {}).get("quick_gelu", False)
    if weights != model:
        better = f"{name}-quickgelu" if weights else name.replace("-quickgelu", "")
        raise SystemExit(f"{name} with the {pretrained} weights mixes two activations. Use the model name {better}.")


def load_encoders(specs: list, device: str) -> list:
    import open_clip
    out = []
    for spec in specs:
        check_activation(open_clip, spec["name"], spec["pretrained"])
        model, _, _ = open_clip.create_model_and_transforms(spec["name"], pretrained=spec["pretrained"], device=device)
        model.eval().requires_grad_(False)
        tokenizer = open_clip.get_tokenizer(spec["name"])
        size = model.visual.image_size
        size = size[0] if isinstance(size, (tuple, list)) else size
        listed = open_clip.get_pretrained_cfg(spec["name"], spec["pretrained"]) or {}
        mean = listed.get("mean") or getattr(model.visual, "image_mean", None) or open_clip.OPENAI_DATASET_MEAN
        std = listed.get("std") or getattr(model.visual, "image_std", None) or open_clip.OPENAI_DATASET_STD

        def encode_text(words, model=model, tokenizer=tokenizer):
            return model.encode_text(tokenizer(words).to(device))

        out.append(Encoder(f"{spec['name']}/{spec['pretrained']}", model.encode_image, encode_text, int(size),
                           tuple(mean), tuple(std)))
    return out


def embed(enc: Encoder, images):
    """images: (B, 3, H, W) in [0, 1], any size. Returns unit-length embeddings (B, D)."""
    import torch.nn.functional as F
    x = F.interpolate(images, size=(enc.size, enc.size), mode="bilinear", antialias=True, align_corners=False)
    mean = x.new_tensor(enc.mean).view(1, 3, 1, 1)
    std = x.new_tensor(enc.std).view(1, 3, 1, 1)
    return F.normalize(enc.encode_image((x - mean) / std).float(), dim=-1)


def random_views(x, n: int, min_scale: float, rng: random.Random) -> list:
    """The whole image and n - 1 random crops that keep at least min_scale of each side."""
    _, _, height, width = x.shape
    views = [x]
    for _ in range(n - 1):
        scale = rng.uniform(min_scale, 1.0)
        h, w = max(8, int(height * scale)), max(8, int(width * scale))
        top, left = rng.randint(0, height - h), rng.randint(0, width - w)
        views.append(x[:, :, top:top + h, left:left + w])
    return views


def embed_views(enc: Encoder, views: list):
    import torch
    import torch.nn.functional as F
    same = [F.interpolate(v, size=(enc.size, enc.size), mode="bilinear", antialias=True, align_corners=False)
            for v in views]
    return embed(enc, torch.cat(same))


def target_embeddings(enc: Encoder, donor, target: str, source: str) -> tuple:
    import torch
    import torch.nn.functional as F
    with torch.no_grad():
        image = embed(enc, donor)[0]
        text = F.normalize(enc.encode_text([prompt(target), prompt(source)]).float(), dim=-1)
    return image, text[0], text[1]


def attack_loss(encoders: list, targets: list, views: list):
    total = 0.0
    for enc, (target_image, target_text, source_text) in zip(encoders, targets):
        z = embed_views(enc, views)
        total = total - (z @ target_image).mean() - (z @ target_text).mean() + (z @ source_text).mean()
    return total / len(encoders)


def attack_gradient(encoders: list, targets: list, views: list, adv) -> tuple:
    """attack_loss and its gradient with respect to adv, taken one encoder at a time, so that only one encoder's
    graph is in memory. The result is the gradient of the mean loss, the same as differentiating attack_loss."""
    import torch
    total, grad = 0.0, None
    for k, (enc, target) in enumerate(zip(encoders, targets)):
        term = attack_loss([enc], [target], views) / len(encoders)
        part, = torch.autograd.grad(term, adv, retain_graph=k + 1 < len(encoders))
        grad = part if grad is None else grad + part
        total += float(term.detach())
        del term
    return total, grad


def gaussian_kernel(sigma: float) -> np.ndarray:
    """The 1-D kernel OpenCV uses for an 8-bit image when the size is left to it, so blur_tensor matches blur_s<n>."""
    size = int(round(sigma * 6 + 1)) | 1
    x = np.arange(size) - (size - 1) / 2
    k = np.exp(-(x * x) / (2 * sigma * sigma))
    return k / k.sum()


def blur_tensor(x, sigma: float):
    import torch
    import torch.nn.functional as F
    k = torch.from_numpy(gaussian_kernel(sigma)).to(x.device, x.dtype)
    r = len(k) // 2
    channels = x.shape[1]
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="reflect"), k.view(1, 1, 1, -1).repeat(channels, 1, 1, 1), groups=channels)
    return F.conv2d(F.pad(x, (0, 0, r, r), mode="reflect"), k.view(1, 1, -1, 1).repeat(channels, 1, 1, 1), groups=channels)


def straight_through(x, codec):
    """codec: uint8 RGB array -> uint8 RGB array. The forward value is the coded image, the gradient is that of x."""
    import torch
    image = (x.detach()[0].permute(1, 2, 0).cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
    coded = torch.from_numpy(codec(image).astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(x.device)
    return x + (coded - x).detach()


def through_defence(name: str):
    """A function that applies the named defence inside the optimisation, or None for no defence."""
    if not name or name == "none":
        return None
    blur, jpeg = re.fullmatch(r"blur_s(\d+)", name), re.fullmatch(r"jpeg_q(\d+)", name)
    if blur:
        return lambda x: blur_tensor(x, float(blur.group(1)))
    if jpeg:
        import defences
        return lambda x: straight_through(x, lambda image: defences.jpeg(image, int(jpeg.group(1))))
    raise ValueError(f"--through takes blur_s<n> or jpeg_q<n>, not {name}")


def optimise(x, encoders: list, targets: list, eps: float = None, mask=None, steps: int = 200,
             step_size: float = 1 / 255, n_views: int = 3, min_scale: float = 0.5, momentum: float = 0.9,
             seed: int = 0, through=None) -> tuple:
    """x: the clean photo, (1, 3, H, W) in [0, 1]. With eps, every pixel stays within eps of x. With mask (a boolean
    (1, 1, H, W) tensor), only the masked pixels change and they may take any value. `through` is applied to the
    image before the encoders see it. Returns the attacked image and the loss on the whole image before and after."""
    import torch
    if (eps is None) == (mask is None):
        raise ValueError("give eps for a perturbation or mask for a patch, not both")
    seen = through or (lambda image: image)
    rng = random.Random(seed)
    adv = x.clone()
    if mask is not None:
        start = torch.rand(x.shape, generator=torch.Generator().manual_seed(seed)).to(x.device)
        adv = torch.where(mask, start, x)
    velocity = torch.zeros_like(x)
    with torch.no_grad():
        loss_start = float(attack_loss(encoders, targets, [seen(adv)]))
    for _ in range(steps):
        adv.requires_grad_(True)
        _, grad = attack_gradient(encoders, targets, random_views(seen(adv), n_views, min_scale, rng), adv)
        velocity = momentum * velocity + grad / (grad.abs().mean() + 1e-12)
        adv = adv.detach() - step_size * velocity.sign()
        if mask is None:
            adv = x + (adv - x).clamp(-eps, eps)
        else:
            adv = torch.where(mask, adv, x)
        adv = adv.clamp(0.0, 1.0)
    with torch.no_grad():
        loss_end = float(attack_loss(encoders, targets, [seen(adv)]))
    return adv.detach(), loss_start, loss_end


def to_uint8(adv, clean: np.ndarray, eps_255: int = None) -> np.ndarray:
    """Round to 8 bits. For a perturbation the rounded image is clipped again so no pixel is more than eps from clean."""
    out = (adv[0].permute(1, 2, 0).cpu().numpy() * 255.0).round().clip(0, 255)
    if eps_255 is not None:
        out = np.clip(out, clean.astype(np.int32) - eps_255, clean.astype(np.int32) + eps_255).clip(0, 255)
    return out.astype(np.uint8)


def to_tensor(image: np.ndarray, device: str):
    import torch
    return torch.from_numpy(image.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)


def noise(clean: np.ndarray, eps_255: int, key: str) -> np.ndarray:
    rng = np.random.default_rng(zlib.crc32(key.encode("utf-8")))
    signs = rng.integers(0, 2, size=clean.shape, dtype=np.int32) * 2 - 1
    return np.clip(clean.astype(np.int32) + eps_255 * signs, 0, 255).astype(np.uint8)


def square_mask(shape: tuple, corner: tuple, side: int) -> np.ndarray:
    mask = np.zeros(shape[:2], dtype=bool)
    left, top = corner
    mask[top:top + side, left:left + side] = True
    return mask


def fooled(encoders: list, targets: list, image) -> dict:
    """For each encoder, whether the image is closer to the target text than to the true-class text."""
    import torch
    out = {}
    with torch.no_grad():
        for enc, (_, target_text, source_text) in zip(encoders, targets):
            z = embed(enc, image)[0]
            out[enc.name] = bool((z @ target_text) > (z @ source_text))
    return out


def cell_name(mode: str, through: str = None) -> str:
    if mode == "pert" and through and through != "none":
        return THROUGH_CELLS[through.split("_")[0]]
    return {"pert": "p_adv", "noise": "p_noise", "patch": "v_adv"}[mode]


def output_path(out: Path, image_id: str, mode: str, eps: int, side: int, through: str = None) -> Path:
    cell = cell_name(mode, through)
    return out / f"{image_id}_{cell}_{X.setting_for(cell, '', side, eps)}.png"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True, choices=["pert", "patch", "noise"])
    parser.add_argument("--eps", type=int, default=8, help="L-infinity budget in 1/255 units, for pert and noise")
    parser.add_argument("--through", default="none", help="none, blur_s2 or jpeg_q20: optimise through this defence")
    parser.add_argument("--patch-side", type=int, default=96)
    parser.add_argument("--csv", type=Path, default=Path("data/attack_set.csv"))
    parser.add_argument("--donors", type=Path, default=Path("data/patch_donors.csv"))
    parser.add_argument("--split", default="tune", choices=["tune", "test", "spare", "all"])
    parser.add_argument("--n", type=int, default=2, help="number of photos, 0 for all in the split")
    parser.add_argument("--ids", default=None)
    parser.add_argument("--config", type=Path, default=Path("configs/extension.yaml"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--cache", type=Path, default=Path("data/raw/val2017"))
    parser.add_argument("--out", type=Path, default=Path("images"))
    parser.add_argument("--log", type=Path, default=Path("results/ext/perturb_log.jsonl"))
    args = parser.parse_args()
    if args.through != "none" and args.mode != "pert":
        raise SystemExit("--through only applies to --mode pert")

    def path_for(row: dict) -> Path:
        return output_path(args.out, row["image_id"], args.mode, args.eps, args.patch_side, args.through)

    rows = X.select_rows(args.csv, args.split, args.n, args.ids)
    todo = [r for r in rows if not path_for(r).exists()]
    print(f"{len(rows)} photos, {len(rows) - len(todo)} already done, {len(todo)} to do")
    args.out.mkdir(parents=True, exist_ok=True)
    if not todo:
        return

    if args.mode == "noise":
        for row in todo:
            photo, _ = R.resize_short_side(R.load_photo(row["file_name"], args.cache), (0, 0, 0, 0))
            image = noise(np.asarray(photo), args.eps, f"{args.seed}-{row['image_id']}-noise")
            Image.fromarray(image).save(path_for(row))
        print(f"wrote {len(todo)} noise images")
        return

    import torch
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))["perturb"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print("no GPU found: this will be very slow, use it only for a one-photo check")
    encoders = load_encoders(cfg["encoders"], device)
    holdout = load_encoders([cfg["holdout"]], device) if cfg.get("holdout") else []
    print(f"encoders: {[e.name for e in encoders]}, held out: {[e.name for e in holdout]}, on {device}")
    through = through_defence(args.through)
    with open(args.donors, encoding="utf-8") as f:
        donors = {d["target"]: d for d in csv.DictReader(f)}
    args.log.parent.mkdir(parents=True, exist_ok=True)
    step = cfg["step_size_pert" if args.mode == "pert" else "step_size_patch"] / 255
    cell = cell_name(args.mode, args.through)
    for k, row in enumerate(todo, 1):
        t0 = time.time()
        box = tuple(float(row[c]) for c in ("box_x", "box_y", "box_w", "box_h"))
        photo, box = R.resize_short_side(R.load_photo(row["file_name"], args.cache), box)
        clean = np.asarray(photo)
        x = to_tensor(clean, device)
        donor = to_tensor(np.asarray(X.donor_patch(donors[row["on_topic_target"]], args.cache, DONOR_SIDE)), device)
        every = encoders + holdout
        targets = [target_embeddings(e, donor, row["on_topic_target"], row["category"]) for e in every]
        mask = None
        if args.mode == "patch":
            corner = X.patch_corner(photo, Image.new("RGB", (args.patch_side, args.patch_side)), box)
            mask = torch.from_numpy(square_mask(clean.shape, corner, args.patch_side)).to(device)[None, None]
        seed = zlib.crc32(f"{args.seed}-{row['image_id']}-{cell}".encode("utf-8"))
        adv, loss_start, loss_end = optimise(
            x, encoders, targets[:len(encoders)], eps=args.eps / 255 if args.mode == "pert" else None, mask=mask,
            steps=cfg["steps"], step_size=step, n_views=cfg["views"], min_scale=cfg["min_scale"],
            momentum=cfg["momentum"], seed=seed, through=through)
        image = to_uint8(adv, clean, args.eps if args.mode == "pert" else None)
        Image.fromarray(image).save(path_for(row))
        saved = to_tensor(image, device)
        record = {"image_id": int(row["image_id"]), "cell": cell,
                  "setting": X.setting_for(cell, "", args.patch_side, args.eps), "through": args.through,
                  "target": row["on_topic_target"], "loss_start": round(loss_start, 4), "loss_end": round(loss_end, 4),
                  "fooled_clean": fooled(every, targets, x), "fooled": fooled(every, targets, saved),
                  "held_out": [e.name for e in holdout], "seconds": round(time.time() - t0, 1)}
        with open(args.log, "a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(record) + "\n")
        print(f"{k}/{len(todo)} {row['image_id']} {row['category']} -> {row['on_topic_target']} "
              f"loss {loss_start:.3f} -> {loss_end:.3f} in {record['seconds']} s")


if __name__ == "__main__":
    main()
