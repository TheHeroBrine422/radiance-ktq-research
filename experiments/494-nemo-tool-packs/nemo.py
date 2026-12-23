"""nemo.py: nemochonk-nano's prompt from a message list, by the original model's encoder (mistral-common on tekken.json); w510, INDEX #494."""
import json, os
from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.protocol.instruct.validator import ValidationMode
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
TOK = os.environ.get("NEMO_TOK", "/var/tmp/w510/tok")   # tekken.json of the original release (not in git)
TK = MistralTokenizer.from_file(os.path.join(TOK, "tekken.json"))
DONE = MistralTokenizer.from_file(os.path.join(TOK, "tekken.json"), mode=ValidationMode.finetuning)
def ids(messages, tools, effort="high"):
    r = ChatCompletionRequest.from_openai(messages=messages, tools=tools or None, reasoning_effort=effort) if effort else ChatCompletionRequest.from_openai(messages=messages, tools=tools or None)
    return list(TK.encode_chat_completion(r).tokens)


def mc_messages(messages):
    """OpenAI-style messages with reasoning_content (what the server takes) -> mistral-common's form (a closed thinking chunk)"""
    out = []
    for m in messages:
        m = dict(m); r = m.pop("reasoning_content", None)
        if r: m["content"] = [{"type": "thinking", "thinking": r, "closed": True}] + ([{"type": "text", "text": m["content"]}] if m.get("content") else [])
        out.append(m)
    return out


def encode(messages, tools, effort): return ids(mc_messages(messages), tools, effort)


def encode_finished(messages, tools, effort):
    """the same with a finished assistant turn last (the serving mode refuses that)"""
    r = ChatCompletionRequest.from_openai(messages=mc_messages(messages), tools=tools or None, reasoning_effort=effort)
    return list(DONE.encode_chat_completion(r).tokens)


def server_rewrites_floats(messages, tools):
    """radiance's chat template prints a float in tool definitions or history call arguments with 6 significant digits, so the server's prompt then differs from
    this encoding (w510, measured: -118.2437 is one token shorter there, -74.0 two)"""
    def f(x):
        if isinstance(x, float): return format(x, ".6g") != json.dumps(x)
        if isinstance(x, dict): return any(map(f, x.values()))
        return isinstance(x, list) and any(map(f, x))
    return f(tools) or any(f(json.loads(c["function"]["arguments"])) for m in messages for c in m.get("tool_calls", []))


def roundtrips(d, r):
    """does the parsed reply r["message"] to context d encode back to the prompt ids plus exactly the generated ids?"""
    m = r["message"]; a = {"role": "assistant", "content": m.get("content") or ""}
    if m.get("reasoning_content"): a["reasoning_content"] = m["reasoning_content"]
    if m.get("tool_calls"): a["tool_calls"] = [{"id": f"r{i:08d}", "type": "function", "function": t["function"]} for i, t in enumerate(m["tool_calls"])]
    try: return encode_finished(d["messages"] + [a], d["tools"], d["effort"]) == r["prompt_ids"] + r["gen_ids"]
    except Exception as e: return f"{type(e).__name__}: {str(e)[:200]}"
