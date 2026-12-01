#!/usr/bin/env python3
"""Re-render the Ornith router-calibration corpus with the Cyber-Tiel Sharp chat template.

The Ornith corpus rows are pre-rendered with Ornith's own template (no system turn). Cyber-Tiel is
served with the Sharp template (v22.5.0 + Cyber-Tiel identity lead, extracted byte-exact from the
published GGUF), which always opens with a system turn whose lead differs with thinking on/off.
Maps must see the token stream the model is served with, so each row is split back into
(user, assistant body) and re-rendered:

  body starts with "<think>\\n\\n</think>\\n\\n"  -> enable_thinking=False prefix (ends in the same empty
                                                  think block) + the answer after it
  body starts with "<think>\\n"                   -> enable_thinking=True prefix (ends in "<think>\\n")
                                                  + the body after "<think>\\n"

The user text and the assistant body are carried byte-for-byte. Output rows keep the Ornith schema
(bench, text, n_tok) plus src_line / src_sha so every row maps back to its source row.

  python build_sharp_corpus.py --src router_calib_corpus_ornith_full.jsonl --tok <model dir> \\
      --template templates/cybertiel_sharp_v22.5.0_from_gguf.jinja --out <out.jsonl>
"""
import argparse
import hashlib
import json
from collections import Counter

from transformers import AutoTokenizer

USER, ASSIST, END = "<|im_start|>user\n", "<|im_start|>assistant\n", "<|im_end|>\n"
EMPTY, OPEN = "<think>\n\n</think>\n\n", "<think>\n"


def split_row(text: str) -> tuple[str, str]:
    """Return (user content, assistant body) of a single-turn Ornith-rendered row."""
    head, body = text.split(ASSIST, 1)
    if not (head.startswith(USER) and head.endswith(END)) or head.count(USER) != 1:
        raise ValueError("not a single user turn")
    return head[len(USER):-len(END)], body


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--tok", required=True)
    ap.add_argument("--template", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.tok)
    tpl = open(a.template, encoding="utf-8").read()
    census, out = Counter(), []
    for i, line in enumerate(open(a.src, encoding="utf-8")):
        r = json.loads(line)
        user, body = split_row(r["text"])
        think = not body.startswith(EMPTY)
        if think and not body.startswith(OPEN):
            raise ValueError(f"line {i}: assistant body opens with neither {EMPTY!r} nor {OPEN!r}")
        prefix = tok.apply_chat_template([{"role": "user", "content": user}], chat_template=tpl,
                                         tokenize=False, add_generation_prompt=True, enable_thinking=think)
        tail = EMPTY if not think else OPEN
        if not prefix.endswith(ASSIST + tail) or not prefix.startswith("<|im_start|>system\n"):
            raise ValueError(f"line {i}: unexpected Sharp prefix end {prefix[-60:]!r}")
        text = prefix + body[len(tail):]
        # carried byte-for-byte: the user turn and the assistant body
        assert f"{USER}{user}{END}{ASSIST}" in text and text.endswith(body[len(tail):])
        n = len(tok(text, add_special_tokens=False)["input_ids"])
        out.append({"bench": r["bench"], "text": text, "n_tok": n, "src_line": i,
                    "src_sha": hashlib.sha256(r["text"].encode()).hexdigest()[:16]})
        census[(r["bench"], "think" if think else "nothink")] += 1
    with open(a.out, "w", encoding="utf-8") as f:
        for o in out:
            f.write(json.dumps(o, ensure_ascii=False) + "\n")
    tot = sum(o["n_tok"] for o in out)
    print(json.dumps({"SHARP_CORPUS_DONE": len(out), "tokens": tot,
                      "census": {f"{b}/{k}": v for (b, k), v in sorted(census.items())},
                      "template_sha": hashlib.sha256(tpl.encode()).hexdigest()[:16]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
