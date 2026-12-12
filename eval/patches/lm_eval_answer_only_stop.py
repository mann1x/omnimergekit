#!/usr/bin/env python3
"""Answer-only stops for lm-eval local-chat-completions (owner decision 2026-12-12, bm-905).

Problem: lm-eval sends a task's `until` strings to the server as the request `stop`. A reasoning server
(llama.cpp / opencoti `--reasoning-format deepseek`) matches `stop` against the WHOLE generation, the
thinking included. A model that quotes the prompt in its thinking ("...Problem: Convert the point...")
is cut there: on MATH-500 the reasoning stopped at 65 chars, `content` came back empty, and Fix-A then
scored the cut reasoning (0 %). The same request with no stop answered `\\boxed{(3,\\pi/2)}`.
GSM8K / AIME / ARC carry `Question:` and are exposed the same way.

Fix, active ONLY when OMK_ANSWER_ONLY_STOP=1 (installing it is a no-op otherwise):
  * LocalChatCompletion._create_payload sends `"stop": []`, so the server stops only at end-of-generation;
  * every parsed answer is cut client-side at the first `until` string, BEFORE lm-eval caches it, on both
    the async (amodel_call) and sync (generate_until) paths. The reasoning channel is never cut; the
    answer is cut exactly where the server used to cut it.

Usage: python lm_eval_answer_only_stop.py <lm_eval package dir>     (idempotent; asserts every anchor)
Stacks with Fix-A / unbound (different anchors). Apply AFTER them.
"""
import os
import sys

MARK = "OMK_ANSWER_ONLY_STOP"

HELPER = '''

def _omk_cut_answers(answers, until):
    """OMK_ANSWER_ONLY_STOP=1: cut each answer at the first `until` string (client-side answer-only stop)."""
    import os as _os
    if _os.environ.get("OMK_ANSWER_ONLY_STOP") != "1" or not until or answers is None:
        return answers
    stops = [until] if isinstance(until, str) else [s for s in until if s]
    out = []
    for a in answers:
        if isinstance(a, str):
            for s in stops:
                i = a.find(s)
                if i != -1:
                    a = a[:i]
        out.append(a)
    return out
'''


def patch_api_models(path):
    s = open(path).read()
    if "_omk_cut_answers" in s:
        return "already"
    a1 = ("        gen_kwargs = copy.deepcopy(gen_kwargs)\n"
          "        payload = self._create_payload(\n")
    assert s.count(a1) == 1, "amodel_call anchor not unique/found"
    s = s.replace(a1, "        gen_kwargs = copy.deepcopy(gen_kwargs)\n"
                      "        _omk_until = (gen_kwargs or {}).get(\"until\")  # OMK_ANSWER_ONLY_STOP\n"
                      "        payload = self._create_payload(\n")
    a2 = ("            if cache_keys:\n"
          "                for res, cache in zip(answers, cache_keys):\n")
    assert s.count(a2) == 1, "amodel_call cache anchor not unique/found"
    s = s.replace(a2, "            if generate:  # OMK_ANSWER_ONLY_STOP\n"
                      "                answers = _omk_cut_answers(answers, _omk_until)\n" + a2)
    a3 = ("                for generated_text, context in zip(\n"
          "                    self.parse_generations(\n"
          "                        outputs=outputs,\n"
          "                        contexts=contexts,\n"
          "                    ),\n")
    assert s.count(a3) == 1, "generate_until sync anchor not unique/found"
    s = s.replace(a3, "                for generated_text, context in zip(\n"
                      "                    _omk_cut_answers(self.parse_generations(  # OMK_ANSWER_ONLY_STOP\n"
                      "                        outputs=outputs,\n"
                      "                        contexts=contexts,\n"
                      "                    ), all_gen_kwargs[0].get(\"until\")),\n")
    s = s.rstrip("\n") + "\n" + HELPER
    open(path, "w").write(s)
    return "ok-patched"


def patch_openai_completions(path):
    s = open(path).read()
    if MARK in s:
        return "already"
    lo = s.index("class LocalChatCompletion")
    hi = s.index("class OpenAICompletionsAPI")
    a = '            "stop": stop[:4],\n'
    i = s.find(a, lo)
    assert lo < i < hi, "LocalChatCompletion stop anchor not found"
    s = (s[:i] + '            "stop": ([] if __import__("os").environ.get("OMK_ANSWER_ONLY_STOP") == "1"'
         ' else stop[:4]),  # OMK_ANSWER_ONLY_STOP\n' + s[i + len(a):])
    open(path, "w").write(s)
    return "ok-patched"


if __name__ == "__main__":
    d = sys.argv[1]
    for f, fn in (("models/api_models.py", patch_api_models),
                  ("models/openai_completions.py", patch_openai_completions)):
        p = os.path.join(d, f)
        print(f"{p} -> {fn(p)}")
