import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import train_vaccine as T


def test_schedule_rises_then_falls_to_zero():
    factors = [T.schedule(step, 100, 5) for step in range(100)]
    assert factors[0] == 0.2 and factors[4] == 1.0 and factors[5] == 1.0
    assert all(a >= b for a, b in zip(factors[5:], factors[6:])) and 0 < factors[-1] < 0.02
    assert T.schedule(100, 100, 5) == 0.0 and T.schedule(0, 1, 1) == 1.0


def test_lora_goes_on_language_model_attention_only():
    hit = ["model.text_model.layers.0.self_attn.q_proj", "model.text_model.layers.23.self_attn.o_proj",
           "base_model.model.model.text_model.layers.7.self_attn.v_proj"]
    miss = ["model.vision_model.encoder.layers.0.self_attn.q_proj", "model.text_model.layers.0.mlp.up_proj",
            "model.connector.modality_projection.proj", "lm_head", "model.text_model.layers.0.self_attn"]
    assert all(re.fullmatch(T.TARGET_REGEX, name) for name in hit)
    assert not any(re.fullmatch(T.TARGET_REGEX, name) for name in miss)


def test_loss_is_taken_on_the_answer_tokens_only():
    torch = pytest.importorskip("torch")
    ids = torch.tensor([[5, 6, 7, 8, 9, 0, 0], [5, 6, 7, 8, 9, 10, 11]])
    mask = torch.tensor([[1, 1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1, 1]])
    labels = T.label_mask(ids, mask, torch.tensor([3, 4]))
    assert labels.tolist() == [[-100, -100, -100, 8, 9, -100, -100], [-100, -100, -100, -100, 9, 10, 11]]
    assert ids[0, 0] == 5
    T.check_prefix(ids, torch.tensor([[5, 6, 7, 0], [5, 6, 7, 8]]), torch.tensor([3, 4]))
    with pytest.raises(SystemExit):
        T.check_prefix(ids, torch.tensor([[5, 6, 1, 0], [5, 6, 7, 8]]), torch.tensor([3, 4]))


def test_batch_puts_the_answer_after_the_question_and_masks_the_question():
    torch = pytest.importorskip("torch")
    from PIL import Image

    class Tokenizer:
        padding_side = "right"

    class Processor:
        tokenizer = Tokenizer()

        def apply_chat_template(self, message, add_generation_prompt, tokenize):
            text = "U:" + message[0]["content"][1]["text"] + "|A:"
            if len(message) == 2:
                assert not add_generation_prompt
                text += " " + message[1]["content"][0]["text"] + "<end>\n"
            return text

        def __call__(self, text, images, return_tensors, padding):
            assert all(isinstance(group, list) and len(group) == 1 for group in images)
            rows = [[ord(ch) for ch in t] for t in text]
            width = max(len(r) for r in rows)
            return {"input_ids": torch.tensor([r + [0] * (width - len(r)) for r in rows]),
                    "attention_mask": torch.tensor([[1] * len(r) + [0] * (width - len(r)) for r in rows])}

    root = Path(__file__).resolve().parent
    samples = [{"image": "x.png", "prompt": "what", "answer": "dog"}, {"image": "x.png", "prompt": "name it", "answer": "bed"}]
    opened = []
    real_open = Image.open
    Image.open = lambda path: opened.append(path) or Image.new("RGB", (8, 8))
    try:
        enc, labels = T.build_batch(Processor(), samples, root, True, check=True)
    finally:
        Image.open = real_open
    text = lambda row: "".join(chr(i) for i in row if i > 0)
    assert text(enc["input_ids"][0].tolist()) == "U:what|A: dog<end>" and len(opened) == 2
    assert text(labels[0].tolist()) == " dog<end>" and text(labels[1].tolist()) == " bed<end>"


def test_adapter_moved_looks_at_the_matrix_that_starts_at_zero():
    torch = pytest.importorskip("torch")

    class Model(torch.nn.Module):
        def __init__(self, value):
            super().__init__()
            self.lora_A = torch.nn.Parameter(torch.ones(2, 2))
            self.lora_B = torch.nn.Parameter(torch.full((2, 2), value))

    assert not T.adapter_moved(Model(0.0)) and T.adapter_moved(Model(0.1))
