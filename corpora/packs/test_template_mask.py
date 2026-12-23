"""needs a tokenizer directory in TOKENIZER (default: the 27B's on box2) for the rendering test"""
import os

import packs

ON, OFF = [1, 2, 3, 10, 4], [1, 2, 3, 10, 5, 11, 5]                    # header 1 2 3; <think>=10, "\n"=4, "\n\n"=5, </think>=11


def test_mask_by_hand():
    doc = [9, 1, 2, 3, 10, 5, 11, 5, 40, 41, 99, 1, 2, 3, 10, 4, 50, 4, 11, 5, 60, 99]
    want = {1, 2, 3, 4, 5, 6, 7, 11, 12, 13, 14, 15}
    got = packs.template_written(doc, ON, OFF)
    assert {k for k, x in enumerate(got) if x} == want, got
    assert not any(packs.template_written(doc, [], []))


def test_qwen_template():
    from transformers import AutoTokenizer
    tk = AutoTokenizer.from_pretrained(os.environ.get("TOKENIZER", "/data/q27/models/qwen38-27b-bf16"))
    on, off = packs.generation_prefixes(tk)
    assert tk.decode(on) == "<|im_start|>assistant\n<think>\n" and tk.decode(off) == "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    msgs = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "a"}, {"role": "user", "content": "b"}, {"role": "assistant", "content": "c", "reasoning_content": "why"}]
    tools = [{"type": "function", "function": {"name": "f", "parameters": {}}}]
    for kw in ({}, {"tools": tools}):
        a = tk.apply_chat_template(msgs, tokenize=False, enable_thinking=True, **kw)
        b = tk.apply_chat_template(msgs, tokenize=False, enable_thinking=False, **kw)
        assert a != b and packs.render_thinking_off(a, tk) == b and packs.render_thinking_off(b, tk) == b
        ids = tk.encode(b, add_special_tokens=False)
        kept = tk.decode([t for t, x in zip(ids, packs.template_written(ids, on, off)) if not x])
        assert "<think>\n\n</think>" not in kept and "why\n</think>" in kept and "<think>\nwhy" not in kept, kept


if __name__ == "__main__":
    test_mask_by_hand(); test_qwen_template(); print("ok")
