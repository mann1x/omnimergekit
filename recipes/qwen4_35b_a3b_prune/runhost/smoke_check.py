#!/usr/bin/env python3
"""bm-919 on-policy corpus smoke: look at the first captured responses before the bulk run starts.

  smoke_check.py CAPTURE_DIR [CAPTURE_DIR ...]
Per capture dir (omk_qad.replay generate layout: <id>.json request + <id>.response.json): complete / HTTP status,
finish reasons, completion tokens, share with reasoning, parsed tool calls, empty answers, leaked control markup in the
visible content, exact token ids. Last line "SMOKE PASS ..." or "SMOKE FAIL ..." (exit 0 / 1). FAIL when: a response is incomplete or
not HTTP 200; a response lacks the server's token ids (or their count differs from completion_tokens); visible content carries control markup; an answer has neither content nor tool calls; no response of a
tool-carrying set calls a tool; fewer than half the responses carry reasoning (the model thinks by default).
"""
import json
import re
import statistics
import sys
from pathlib import Path

LEAK = re.compile(r"<\|[A-Za-z0-9_]+\|>|</?think>|</?tool_call>|</?tool_response>|<\|channel\|?>")


def main() -> int:
    """Check every capture dir; print one block per dir and the verdict."""
    bad = []
    for d in map(Path, sys.argv[1:]):
        n = incomplete = empty = leaks = reasoning = calls = noids = 0
        finish, toks, has_tools = {}, [], False
        for rf in sorted(d.rglob("*.response.json")):
            n += 1
            rec = json.loads(rf.read_text())
            req = json.loads(rf.with_name(rf.name.replace(".response.json", ".json")).read_text())
            has_tools |= bool(req["body"].get("tools"))
            if not rec.get("complete") or rec.get("status") != 200:
                incomplete += 1
                print(f"  INCOMPLETE {rf.name}: status {rec.get('status')} {str(rec.get('error') or rec.get('body'))[:300]}")
                continue
            body = json.loads(rec["body"])
            ch = body["choices"][0]
            msg = ch["message"]
            finish[ch.get("finish_reason")] = finish.get(ch.get("finish_reason"), 0) + 1
            toks.append(body.get("usage", {}).get("completion_tokens", 0))
            n_ids = len(ch.get("token_ids") or [])
            if not body.get("prompt_token_ids") or n_ids != body.get("usage", {}).get("completion_tokens"):
                noids += 1
                print(f"  NO_IDS {rf.name}: prompt ids {len(body.get('prompt_token_ids') or [])} generated ids {n_ids} "
                      f"vs completion_tokens {body.get('usage', {}).get('completion_tokens')}")
            content = msg.get("content") or ""
            reasoning += bool(msg.get("reasoning") or msg.get("reasoning_content"))
            calls += bool(msg.get("tool_calls"))
            if not content.strip() and not msg.get("tool_calls"):
                empty += 1
            m = LEAK.search(content)
            if m:
                leaks += 1
                print(f"  LEAK {rf.name}: {m.group(0)!r} in content: {content[max(0, m.start() - 60): m.end() + 60]!r}")
        med = statistics.median(toks) if toks else 0
        print(f"{d.name}: n {n} incomplete {incomplete} finish {finish} completion tokens median {med} max "
              f"{max(toks, default=0)} reasoning {reasoning} tool_calls {calls} empty {empty} leaks {leaks} no_ids {noids}")
        if n == 0:
            bad.append(f"{d.name}: no responses")
        if incomplete:
            bad.append(f"{d.name}: {incomplete} incomplete")
        if noids:
            bad.append(f"{d.name}: {noids} without exact token ids")
        if leaks:
            bad.append(f"{d.name}: {leaks} with control markup in content")
        if empty:
            bad.append(f"{d.name}: {empty} empty answers")
        if has_tools and not calls:
            bad.append(f"{d.name}: tools offered, no tool call parsed")
        if n and reasoning * 2 < n - incomplete:
            bad.append(f"{d.name}: reasoning in only {reasoning}/{n - incomplete}")
    print("SMOKE FAIL " + "; ".join(bad) if bad else "SMOKE PASS")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
