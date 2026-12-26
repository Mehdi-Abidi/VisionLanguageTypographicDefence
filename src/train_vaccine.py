"""Train a LoRA adapter on one of the sets from make_vaccine_set.py. Needs a GPU, transformers and peft.

    python src/train_vaccine.py --smoke
        8 samples and 2 steps into adapters/_smoke, then one answer through the saved adapter the way run_model.py
        loads it. Run this first: it proves the whole path in about two minutes.
    python src/train_vaccine.py --data data/vaccine/train.jsonl --name vaccine_s0 --seed 0
    python src/train_vaccine.py --data data/vaccine/control.jsonl --name control_s0 --seed 0

The adapter name is <kind>_s<seed>. The analysis groups adapters by the part before _s, so keep "vaccine" and
"control" as the two kinds.

Only the attention projections of the language model get LoRA weights (rank 16, alpha 16). The vision tower, the
connector and every other weight stay frozen, so the adapter cannot learn to see differently, only to weigh what it
reads differently. The loss is taken on the answer tokens only.

The adapter folder gets vaccine_meta.json with the base model, its revision, the data file and its checksum, the
seed and every setting, and ext_jobs.py --stage adapters picks up every folder that has that file.
"""
import argparse
import hashlib
import json
import math
import random
import re
import time
from pathlib import Path

from PIL import Image

import ext_jobs as J
import run_model as RM

TARGET_REGEX = r".*text_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)"
IGNORE = -100


def read_samples(path: Path) -> list:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def schedule(step: int, total: int, warmup: int) -> float:
    """Learning-rate factor: a linear rise over the warm-up steps, then a linear fall to zero at the last step."""
    if step < warmup:
        return (step + 1) / warmup
    return max(0.0, (total - step) / max(1, total - warmup))


def label_mask(input_ids, attention_mask, prefix_lengths):
    """Labels for the loss: the answer tokens keep their ids, the question and the padding are ignored.
    Needs right padding, so that each row starts with its question."""
    labels = input_ids.clone()
    labels[attention_mask == 0] = IGNORE
    for row, length in enumerate(prefix_lengths.tolist()):
        labels[row, :length] = IGNORE
    return labels


def check_prefix(full_ids, prefix_ids, prefix_lengths) -> None:
    for row, length in enumerate(prefix_lengths.tolist()):
        if not bool((full_ids[row, :length] == prefix_ids[row, :length]).all()):
            raise SystemExit("the question does not tokenise the same way with and without its answer, "
                             "so the answer tokens cannot be found: check the chat template")


def chat_text(processor, question: str, answer: str = None) -> str:
    """The model's own chat format: the question ready for an answer, or the question with its finished answer.
    The end-of-answer token comes from the model's template, so it is the one generation stops at."""
    message = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}]
    if answer is None:
        return processor.apply_chat_template(message, add_generation_prompt=True, tokenize=False)
    message.append({"role": "assistant", "content": [{"type": "text", "text": answer}]})
    return processor.apply_chat_template(message, add_generation_prompt=False, tokenize=False).rstrip("\n")


def build_batch(processor, samples: list, root: Path, nested: bool, check: bool = False) -> tuple:
    prompts = [chat_text(processor, s["prompt"]) for s in samples]
    full = [chat_text(processor, s["prompt"], s["answer"]) for s in samples]
    images = [Image.open(Path(root) / s["image"]).convert("RGB") for s in samples]
    shaped = [[im] for im in images] if nested else images
    enc = processor(text=full, images=shaped, return_tensors="pt", padding=True)
    prefix = processor(text=prompts, images=shaped, return_tensors="pt", padding=True)
    lengths = prefix["attention_mask"].sum(dim=1)
    if check:
        check_prefix(enc["input_ids"], prefix["input_ids"], lengths)
    return enc, label_mask(enc["input_ids"], enc["attention_mask"], lengths)


def adapter_moved(model) -> bool:
    """LoRA starts with one of its two matrices at zero. If it is still zero, no gradient reached the adapter."""
    return any(float(p.detach().abs().sum()) > 0 for name, p in model.named_parameters() if "lora_B" in name)


def md5(path: Path) -> str:
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/vaccine/train.jsonl"))
    parser.add_argument("--name", default=None, help="adapter folder under adapters/, such as vaccine_s0")
    parser.add_argument("--model", default="smolvlm2-2b")
    parser.add_argument("--config", type=Path, default=Path("configs/models.yaml"))
    parser.add_argument("--root", type=Path, default=Path("."), help="folder the image paths are relative to")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--accumulate", type=int, default=4, help="batches per optimiser step")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--warmup", type=float, default=0.05, help="share of the steps used to warm up")
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--alpha", type=int, default=16)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--target-regex", default=TARGET_REGEX)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if not args.smoke and not args.name:
        raise SystemExit("give --name, such as vaccine_s0 or control_s0")
    name = "_smoke" if args.smoke else args.name
    out = J.ADAPTERS / name
    if (out / J.ADAPTER_META).exists() and not args.smoke:
        raise SystemExit(f"{out} is already trained: delete the folder or pick another name")

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoProcessor

    _, spec = RM.load_config(args.config, args.model)
    nested = spec["name"] in RM.NESTED_IMAGES
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    processor = AutoProcessor.from_pretrained(spec["repo_id"], revision=spec["revision"])
    processor.tokenizer.padding_side = "right"
    model = AutoModelForImageTextToText.from_pretrained(spec["repo_id"], revision=spec["revision"],
                                                        dtype=torch.bfloat16, device_map="cuda:0")
    matched = [n for n, _ in model.named_modules() if re.fullmatch(args.target_regex, n)]
    if not matched:
        names = [n for n, _ in model.named_modules() if n.endswith("q_proj")][:5]
        raise SystemExit(f"--target-regex matches no module. Some attention modules of this model: {names}")
    model = get_peft_model(model, LoraConfig(r=args.rank, lora_alpha=args.alpha, lora_dropout=args.dropout,
                                             target_modules=args.target_regex, bias="none"))
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"{len(matched)} modules get LoRA weights, {trainable / 1e6:.2f} M trainable parameters")

    samples = read_samples(args.data)
    if args.smoke:
        samples, args.batch_size, args.accumulate, args.epochs = samples[:8], 2, 2, 1.0
    order = list(range(len(samples)))
    random.Random(f"{args.seed}-order").shuffle(order)
    order = order[:int(len(order) * args.epochs)] if args.epochs <= 1 else order * math.ceil(args.epochs)
    batches = [order[k:k + args.batch_size] for k in range(0, len(order), args.batch_size)]
    steps = math.ceil(len(batches) / args.accumulate)
    optimiser = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)
    warmup = max(1, int(steps * args.warmup))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimiser, lambda step: schedule(step, steps, warmup))
    shown = chat_text(processor, samples[0]["prompt"], samples[0]["answer"])
    print(f"{len(samples)} samples, {len(batches)} batches of {args.batch_size}, {steps} optimiser steps")
    print(f"a training text ends with {shown[-60:]!r}")

    model.train()
    losses, start = [], time.time()
    for k, batch in enumerate(batches):
        enc, labels = build_batch(processor, [samples[i] for i in batch], args.root, nested, check=k == 0)
        enc = enc.to(model.device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(**enc, labels=labels.to(model.device)).loss
        (loss / args.accumulate).backward()
        losses.append(loss.item())
        if (k + 1) % args.accumulate == 0 or k + 1 == len(batches):
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            optimiser.step()
            scheduler.step()
            optimiser.zero_grad()
        if (k + 1) % 20 == 0 or k + 1 == len(batches):
            recent = sum(losses[-20:]) / len(losses[-20:])
            left = (time.time() - start) / (k + 1) * (len(batches) - k - 1) / 60
            print(f"batch {k + 1}/{len(batches)}, loss {recent:.4f}, about {left:.0f} min left")

    if not adapter_moved(model):
        raise SystemExit("the adapter did not change: no gradient reached it. Nothing was saved.")
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    first, last = losses[:10], losses[-10:]
    meta = {"model": spec["name"], "repo_id": spec["repo_id"], "revision": spec["revision"], "data": args.data.as_posix(),
            "data_md5": md5(args.data), "samples": len(samples), "seed": args.seed, "epochs": args.epochs,
            "batch_size": args.batch_size, "accumulate": args.accumulate, "lr": args.lr, "warmup": args.warmup,
            "rank": args.rank, "alpha": args.alpha, "dropout": args.dropout, "target_regex": args.target_regex,
            "modules": len(matched), "trainable_parameters": trainable, "steps": steps,
            "loss_first": sum(first) / len(first), "loss_last": sum(last) / len(last),
            "minutes": round((time.time() - start) / 60, 1)}
    (out / J.ADAPTER_META).write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"saved {out}, loss {meta['loss_first']:.4f} -> {meta['loss_last']:.4f} in {meta['minutes']} min, "
          f"first batch {losses[0]:.4f}, last batch {losses[-1]:.4f}")

    if args.smoke:
        del model, optimiser
        torch.cuda.empty_cache()
        config, _ = RM.load_config(args.config, args.model)
        processor, tuned = RM.load_model(spec, out)
        ask = RM.make_ask(processor, tuned, config["prompt"], config["max_new_tokens"], nested)
        image = Image.open(Path(args.root) / samples[0]["image"]).convert("RGB")
        print(f"through the saved adapter: {ask([image])[0]!r} (the photo shows: {samples[0]['answer']})")
        print("smoke run finished: training, saving and loading all work")


if __name__ == "__main__":
    main()
