"""CPU tests of qwen4_expert_map: token classes, row formats, the part index, the shard merge."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import qwen4_expert_map as q  # noqa: E402

A = SimpleNamespace(image_token=56, think_open=68, think_close=69, call_open=58, call_close=59, end=46)


def test_classify_one_request():
    """A prompt ending on <think>: thinking, answer, a tool call, the end token; an image placeholder is its own class."""
    prompt, gen = [1, 56, 56, 2, 68], [7, 7, 69, 8, 58, 9, 59, 46]
    ids, spans = q.row_ids({"prompt_ids": prompt, "gen_ids": gen})
    cls = [q.CLASSES[c] for c in q.classify(ids, spans, A)]
    assert cls == ["ctx", "image", "image", "ctx", "ctx",
                   "thinking", "thinking", "thinking", "answer", "tool", "tool", "tool", "end"]


def test_classify_trajectory_and_empty_thinking():
    """Two generated turns in one trajectory; the second starts outside thinking; history between them is context."""
    ids = [1, 68, 69, 5, 46, 2, 3, 6, 46]
    cls = [q.CLASSES[c] for c in q.classify(ids, [[2, 5], [7, 9]], A)]
    assert cls == ["ctx", "ctx", "thinking", "answer", "end", "ctx", "ctx", "answer", "end"]


def test_index_and_merge(tmp_path):
    """The index reads both row formats; a merge sums shards whose keys differ."""
    f = tmp_path / "seqs.a.jsonl"
    f.write_text(json.dumps({"id": "r1", "category": "x", "prompt_ids": [1, 2], "gen_ids": [3]}) + "\n"
                 + json.dumps({"id": "r2", "category": "y", "ids": [1, 2, 3, 4], "spans": [[2, 4]]}) + "\n")
    idx = q.index_parts([f"a={f}"])
    assert [(e["key"], e["n"]) for e in idx] == [("a|x", 3), ("a|y", 4)]
    assert q.row_ids(q.load_row(idx[1]))[1] == [[2, 4]]
    for name, keys, val in (("s0", ["a|x"], 1), ("s1", ["a|x", "a|y"], 2)):
        d = tmp_path / name
        d.mkdir()
        np.savez(d / "map.npz", serial=np.int64(1), tc=np.full((len(keys), 2, 3), val, dtype=np.int64))
        (d / "map.json").write_text(json.dumps({"keys": keys, "per_key": {k: {"seqs": 1, "tokens": 5} for k in keys},
                                                "failed": [], "done": len(keys)}))
    a = SimpleNamespace(merge=[str(tmp_path / "s0"), str(tmp_path / "s1")], out=str(tmp_path / "m"))
    assert q.merge(a) == 0
    z = np.load(tmp_path / "m" / "map.npz")
    meta = json.loads((tmp_path / "m" / "map.json").read_text())
    assert meta["keys"] == ["a|x", "a|y"] and z["tc"][0, 0, 0] == 3 and z["tc"][1, 0, 0] == 2
    assert meta["per_key"]["a|x"] == {"seqs": 2, "tokens": 10}
