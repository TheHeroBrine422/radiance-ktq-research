#!/usr/bin/env python3
"""Token classes of a Qwen3.8 chat document (INDEX #491). A scored position is classed by the token it predicts."""
import re

CLASSES = ("first", "think", "markup", "name", "argname", "argval", "text", "end")
FUNC = re.compile(r"<function=([^>\n]*)>")
PARAM = re.compile(r"<parameter=([^>\n]*)>\n?(.*?)(?=\n?</parameter>|$)", re.S)
CALL = re.compile(r"<tool_call>.*?(?:</tool_call>|$)(?:\n(?=<tool_call>))?", re.S)


def classify_turn(pieces):
    """pieces: the decoded tokens of one assistant turn (after "<|im_start|>assistant\\n", through "<|im_end|>") -> a class per token"""
    text = "".join(pieces)
    think_end = 0
    if text.startswith("<think>"):
        k = text.find("</think>")
        think_end = len(text) if k < 0 else k + len("</think>")
        while think_end < len(text) and text[think_end] == "\n": think_end += 1
    char = ["think"] * think_end + ["text"] * (len(text) - think_end)

    def paint(a, b, c): char[a:b] = [c] * (b - a)

    for call in CALL.finditer(text, think_end):
        paint(call.start(), call.end(), "markup")
        for m in FUNC.finditer(text, call.start(), call.end()): paint(m.start(1), m.end(1), "name")
        for m in PARAM.finditer(text, call.start(), call.end()):
            paint(m.start(1), m.end(1), "argname"); paint(m.start(2), m.end(2), "argval")
    out, at, first_seen = [], 0, False
    for p in pieces:
        if p == "<|im_end|>": out.append("end")
        elif at >= think_end and not first_seen and p.strip(): out.append("first"); first_seen = True
        else: out.append(char[at] if at < len(char) else "text")
        at += len(p)
    return out


def assistant_turns(ids, im_start, im_end, assistant_head):
    """[(a, b)): token ranges of the assistant turns. assistant_head: the ids of "assistant\\n" after <|im_start|>"""
    out, n, h = [], len(ids), len(assistant_head)
    for k in range(n):
        if ids[k] == im_start and list(ids[k + 1:k + 1 + h]) == list(assistant_head):
            a = b = k + 1 + h
            while b < n and ids[b] != im_end: b += 1
            out.append((a, min(b + 1, n)))
    return out
