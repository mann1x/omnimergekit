"""qwen4_expert_map.py drain / resume on a miniature random Qwen4 (CPU): a drained-then-resumed run, and one resumed
after a save cut between its renames, end with exactly the map of an uninterrupted run (n-gram table patch applied).

Needs a Qwen4 MoE config.json: QWEN4_CONFIG=/path/to/config.json (skipped otherwise).
"""
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
CFG = os.environ.get("QWEN4_CONFIG", "")
pytestmark = pytest.mark.skipif(not Path(CFG).is_file(), reason="set QWEN4_CONFIG to a Qwen4 MoE config.json")


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    import torch
    from transformers import AutoConfig, AutoModelForImageTextToText

    import tiny_model_check as t

    root = tmp_path_factory.mktemp("qmap")
    raw = json.loads(Path(CFG).read_text())
    raw["text_config"].update(t.TOY_TEXT)
    raw["vision_config"].update(t.TOY_VISION)
    cfg = AutoConfig.for_model(raw.pop("model_type"), **raw)
    torch.manual_seed(0)
    model = AutoModelForImageTextToText.from_config(cfg)
    model.save_pretrained(root / "model")
    rnd = random.Random(0)
    rows = [{"id": f"r{i}", "category": ["a", "b"][i % 2], "prompt_ids": [rnd.randrange(10, 900) for _ in range(20)],
             "gen_ids": [rnd.randrange(10, 900) for _ in range(12 + i)]} for i in range(7)]
    (root / "seqs.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return root


def run(root, out, *extra):
    import qwen4_expert_map as q

    (out / "drain").unlink(missing_ok=True)  # map.sh start clears it the same way
    return q.main(["--model", str(root / "model"), "--part", f"p1_eval={root / 'seqs.jsonl'}", "--out", str(out),
                   "--device", "cpu", "--checkpoint-every", "1", "--chunk", "16",
                   "--patch", f"{HERE / 'ngram_table_quant.py'}::tern", *extra])


def arrays(out):
    z = np.load(out / "map.npz")
    return {k: z[k] for k in z.files if k != "serial"}, json.loads((out / "map.json").read_text())


def test_drain_resume_equals_uninterrupted(setup):
    root = setup
    full = root / "full"
    full.mkdir()
    assert run(root, full) == 0
    ref, ref_meta = arrays(full)
    assert ref["nll_n"].sum() == sum(12 + i for i in range(7)) and ref["nll"].sum() > 0  # every generated token scored
    assert ref_meta["patch"]["spec"] == "tern"

    part = root / "drained"
    part.mkdir()
    assert run(root, part, "--drain-after", "3") == 0
    st = json.loads((part / "state.json").read_text())
    assert len(st["done"]) == 3 and not (part / "map.json").exists()
    assert run(root, part) == 0

    cut = root / "cut"
    cut.mkdir()
    assert run(root, cut, "--drain-after", "4") == 0
    # a kill between the two renames of the next save: map.npz one serial ahead, the matching one in map.prev.npz
    os.replace(cut / "map.npz", cut / "map.prev.npz")
    z = dict(np.load(cut / "map.prev.npz"))
    z["serial"] = z["serial"] + 1
    np.savez_compressed(cut / "map.npz", **{k: v * 0 + 7 if k != "serial" else v for k, v in z.items()})
    assert run(root, cut) == 0

    for d in (part, cut):
        got, meta = arrays(d)
        assert got.keys() == ref.keys()
        for k in ref:
            assert np.array_equal(got[k], ref[k]), (d.name, k)
        assert meta["per_key"] == ref_meta["per_key"] and meta["done"] == ref_meta["done"] == 7


def test_ngram_eval_sh_drains_resumes_and_skips(setup, tmp_path):
    """The shell layer: a drained arm logs NG_DRAINED and exits 0, the rerun continues it, a third run skips it."""
    import subprocess

    root = setup
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "seqs.p1_eval.jsonl").write_text((root / "seqs.jsonl").read_text())
    cache = tmp_path / "cache"
    cache.mkdir()
    base = {**os.environ, "PY": sys.executable, "MODEL": str(root / "model"), "CORPUS": str(corpus),
            "PARTS": "p1_eval", "CPUS": f"0-{os.cpu_count() - 1}", "HF_HOME": str(cache),
            "MAP_TMPDIR": str(cache), "XDG_CACHE_HOME": str(cache)}
    xargs = "--device cpu --checkpoint-every 1 --chunk 16"

    def sh(out, extra=""):
        env = {**base, "NGOUT": str(out), "XARGS": f"{xargs} {extra}".strip()}
        r = subprocess.run(["bash", str(HERE / "runhost" / "ngram_eval.sh"), "-1", "t=tern"], env=env,
                           capture_output=True, text=True, timeout=600)
        return r.returncode, r.stdout

    ref_dir, cut_dir = tmp_path / "ref", tmp_path / "cut"
    rc, log = sh(ref_dir)
    assert rc == 0 and "NG_DONE" in log, log
    rc, log = sh(cut_dir, "--drain-after 2")
    assert rc == 0 and "NG_DRAINED in t" in log, log
    rc, log = sh(cut_dir)
    assert rc == 0 and "NG_DONE" in log and "NG_DRAINED" not in log, log
    rc, log = sh(cut_dir)
    assert rc == 0 and "NG_SKIP t already done" in log, log
    ref, ref_meta = arrays(ref_dir / "t" / "shard_0")
    got, meta = arrays(cut_dir / "t" / "shard_0")
    for k in ref:
        assert np.array_equal(got[k], ref[k]), k
    assert meta["done"] == ref_meta["done"] == 7
