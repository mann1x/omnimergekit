"""expert_drop_qwen35b.py --link-unchanged gives the same tensors as the re-sharding path, with untouched shards linked."""
import json
import os
import subprocess
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

TOOL = Path(__file__).with_name("expert_drop_qwen35b.py")


def _load(d: Path) -> dict:
    wm = json.load(open(d / "model.safetensors.index.json"))["weight_map"]; out = {}
    for k, sh in wm.items():
        with safe_open(str(d / sh), framework="pt") as f:
            out[k] = f.get_tensor(k)
    return out


def test_link_unchanged_matches_reshard(tmp_path):
    src = tmp_path / "src"; src.mkdir(); g = torch.Generator().manual_seed(0); n_exp, n_layers = 8, 2
    shards = {"model-00001-of-00003.safetensors": {"model.embed.weight": torch.randn(10, 4, generator=g)},
              "model-00002-of-00003.safetensors": {}, "model-00003-of-00003.safetensors": {}}
    for li in range(n_layers):
        sh = shards[f"model-0000{2 + li}-of-00003.safetensors"]; p = f"model.language_model.layers.{li}.mlp"
        sh[f"{p}.experts.gate_up_proj"] = torch.randn(n_exp, 6, 4, generator=g)
        sh[f"{p}.experts.down_proj"] = torch.randn(n_exp, 4, 3, generator=g)
        sh[f"{p}.gate.weight"] = torch.randn(n_exp, 4, generator=g)
        sh[f"model.language_model.layers.{li}.attn.weight"] = torch.randn(4, 4, generator=g)
    m = "mtp.layers.0.mlp"; last = shards["model-00003-of-00003.safetensors"]
    last[f"{m}.experts.gate_up_proj"] = torch.randn(n_exp, 6, 4, generator=g)
    last[f"{m}.experts.down_proj"] = torch.randn(n_exp, 4, 3, generator=g)
    last[f"{m}.gate.weight"] = torch.randn(n_exp, 4, generator=g)
    wm = {}
    for name, t in shards.items():
        save_file(t, str(src / name)); wm.update({k: name for k in t})
    json.dump({"metadata": {}, "weight_map": wm}, open(src / "model.safetensors.index.json", "w"))
    json.dump({"text_config": {"num_hidden_layers": n_layers, "num_experts": n_exp}}, open(src / "config.json", "w"))
    drop = {"0": [1, 5], "1": [0, 7], "mtp": [2, 3]}; json.dump(drop, open(tmp_path / "drop.json", "w"))
    for mode, extra in (("a", []), ("b", ["--link-unchanged"])):
        r = subprocess.run([sys.executable, str(TOOL), "--source-dir", str(src), "--drop-map", str(tmp_path / "drop.json"),
                            "--output-dir", str(tmp_path / mode), *extra], capture_output=True, text=True)
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    a, b = _load(tmp_path / "a"), _load(tmp_path / "b")
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
    assert b["model.language_model.layers.0.mlp.gate.weight"].shape[0] == n_exp - 2
    keep = [i for i in range(n_exp) if i not in drop["1"]]
    assert torch.equal(b["model.language_model.layers.1.mlp.experts.down_proj"],
                       shards["model-00003-of-00003.safetensors"]["model.language_model.layers.1.mlp.experts.down_proj"][keep])
    assert os.path.islink(tmp_path / "b" / "model-00001-of-00003.safetensors")
    assert not os.path.islink(tmp_path / "b" / "model-00002-of-00003.safetensors")
    assert json.load(open(tmp_path / "b" / "config.json"))["text_config"]["num_experts"] == n_exp - 2
    ta = json.load(open(tmp_path / "a" / "model.safetensors.index.json"))["metadata"]["total_size"]
    tb = json.load(open(tmp_path / "b" / "model.safetensors.index.json"))["metadata"]["total_size"]
    assert ta == tb
