from classify491 import assistant_turns, classify_turn


def run(pairs):
    assert classify_turn([p for p, _ in pairs]) == [c for _, c in pairs], classify_turn([p for p, _ in pairs])


def test_call_after_empty_think():
    run([("<think>", "think"), ("\n\n", "think"), ("</think>", "think"), ("\n\n", "think"), ("<tool_call>", "first"), ("\n", "markup"), ("<function", "markup"), ("=", "markup"),
         ("get", "name"), ("_time", "name"), (">\n", "markup"), ("<parameter", "markup"), ("=", "markup"), ("zone", "argname"), (">\n", "markup"), ("UTC", "argval"),
         ("\n", "markup"), ("</parameter>", "markup"), ("\n", "markup"), ("</function>", "markup"), ("\n", "markup"), ("</tool_call>", "markup"), ("<|im_end|>", "end")])


def test_text_then_two_calls_multiline_value():
    call = [("<tool_call>", "markup"), ("\n<function=", "markup"), ("f", "name"), (">\n<parameter=", "markup"), ("x", "argname"), (">\n", "markup"), ("a", "argval"), ("\nb", "argval"),
            ("\n</parameter>\n</function>\n", "markup"), ("</tool_call>", "markup")]
    run([("Sure", "first"), (".", "text"), ("\n\n", "text")] + call + [("\n", "markup")] + call + [("<|im_end|>", "end")])


def test_plain_answer_with_reasoning():
    run([("<think>", "think"), ("\n", "think"), ("Hmm", "think"), ("\n</think>", "think"), ("\n\n", "think"), ("No", "first"), (" thanks", "text"), ("<|im_end|>", "end")])


def test_turn_ranges():
    ids = [1, 7, 5, 9, 2, 1, 8, 2, 1, 7, 5, 4]
    assert assistant_turns(ids, 1, 2, [7, 5]) == [(3, 5), (11, 12)]


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"): f(); print("ok", n)
