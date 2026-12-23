"""Re-export of lm_eval.tasks.mbpp.utils for use by curated subset YAMLs."""
import re
from lm_eval.tasks.mbpp.utils import (  # noqa: F401
    pass_at_1,
    list_fewshot_samples,
    build_predictions,
)


# Match a fenced code block. Prefers ```python / ```py, falls back to bare ```.
_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)(?:\n```|\Z)", re.DOTALL)


def _extract_code(resp: str) -> str:
    """Pull the largest ```python``` block from a chat response.

    Chat-tuned IT models often write a paragraph of natural-language
    reasoning ("To solve this problem, we need to ...") followed by the
    code. Upstream `build_predictions` extracts whatever's between the
    first fence pair, but on prose-heavy responses with no fences it
    returns the prose verbatim and exec() throws SyntaxError → 0%.

    This extractor returns the largest ```python``` block. If no fences
    are present, it falls back to scanning for the first `def ...`
    block to the end of the response — best-effort recovery for prose-
    only responses.
    """
    matches = _FENCE_RE.findall(resp)
    if matches:
        return max(matches, key=len)
    # No opened fence. The 3 few-shot targets end in a bare closing ``` (doc_to_target `{{code}}\n```), so a
    # non-thinking model answers `<code>\n```` with no opener: everything before that first fence line is the code.
    # Was: from the first `def` to the END -> kept the stray ``` (guaranteed SyntaxError) and dropped imports above
    # the def (Cyber-Tiel 35B 2026-12-02: mbpp_full 0.03, every answer in that shape).
    body = re.split(r"^[ \t]*```", resp, maxsplit=1, flags=re.MULTILINE)[0]
    # Skip leading prose: start at the first import / def / class / decorator line, imports included.
    m = re.search(r"^(?:import \S|from \S+ import |def |class |@)", body, re.MULTILINE)
    if m:
        return body[m.start():]
    # Last resort — return as-is and let exec fail loudly.
    return body


def pass_at_1_plus(references, predictions) -> float:
    """MBPP+ scoring: the evalplus test program runs hundreds of inputs per problem, so the code_eval
    default 3 s timeout kills correct answers (the HE+ scorer limit is 30 s for the same reason)."""
    from lm_eval.tasks.mbpp.utils import pass_at_k
    if isinstance(references, str):
        references = [references]
    if isinstance(predictions[0], str):
        predictions = [[p] for p in predictions]
    return pass_at_k.compute(references=references, predictions=predictions, k=[1], timeout=30.0)[0]["pass@1"]


def build_predictions_chat(resps, docs):
    """Filter for chat-completions MBPP.

    Same shape as upstream `build_predictions`: list-of-list in, list-of-list
    out, one prediction per response per doc. Each prediction is the largest
    ```python``` block from the model's chat reply.
    """
    out = []
    for resp_list, doc in zip(resps, docs):
        out.append([_extract_code(r) for r in resp_list])
    return out


def _selftest() -> int:
    golds = [
        ("unopened closing fence", "def f(a):\n  return a\n```", "def f(a):\n  return a\n"),
        ("imports above def kept", "import math\ndef f(a):\n    return math.sqrt(a)\n```", "import math\ndef f(a):\n    return math.sqrt(a)\n"),
        ("opened fence unchanged", "Here:\n```python\ndef f():\n    pass\n```\nDone", "def f():\n    pass"),
        ("prose then def, no fence", "To solve it:\ndef f():\n    return 1\n", "def f():\n    return 1\n"),
    ]
    bad = [(t, _extract_code(i), w) for t, i, w in golds if _extract_code(i) != w]
    for t, g, w in bad:
        print(f"FAIL {t}: got {g!r} want {w!r}")
    print(f"MBPP_EXTRACT_SELFTEST {'OK' if not bad else 'FAILED'} ({len(golds) - len(bad)}/{len(golds)})")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(_selftest())
