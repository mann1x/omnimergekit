#!/usr/bin/env python3
"""Rebuild published Ollama tags with a NEW model file, every other layer byte-identical.

Owner 2026-12-12 19:50: xOllama now takes the default reasoning effort from the GGUF chat
template, so the Omnimerge v6 / OmnimergeLoop v6 tags (which still carry the GGUFs whose template
defaults to xhigh) must be republished from the medium-template GGUFs already on Hugging Face
(scripts/gguf_template_patch_republish.py, bm-923). Only the model layer may change.

Per distinct OLD model blob of the tags:
  source = the HF file of the same tier when its tensor table (bytes between the KV block and the
           data offset), data offset and file size are identical to the old blob's (proof that it
           is the same build: Ollama re-orders KVs on import, so the blob digest differs from HF);
           otherwise the old blob itself, header-patched here with the same edits.
  The source must carry the NEW template default and not the old one.
Per tag (both namespaces), from that source:
  Modelfile = FROM source [+ FROM projector blob] [+ ADAPTER blob] + RENDERER/PARSER/REQUIRES
              (from the live config) + PARAMETER lines (from the live params JSON) + LICENSE
              layers (from the live license blobs, in order).
  GATE before any push: params/projector/adapter/license digests == the live tag's, config
  renderer/parser/requires == live, no template layer, model digest != live, the new model
  blob's header has the new default. A tag failing any check is not pushed.
Then push, registry read-back (pushed manifest == local), marker per tag (resume-safe).
Disk-bounded: one source at a time; local tags created by this run (absent before it) are
removed after their verified push; downloads are deleted. Pre-existing local tags are replaced
in place (same names), never deleted.

Usage (bs2, xOllama on 127.0.0.1:22434, HF_TOKEN exported):
  ollama_reblob_tags.py --model mannix/omnimerge-v6 --model mannix/omnimergeloop-v6 \
      --hf-repo ManniX-ITA/Qwen3.8-27B-Omnimerge-v6-MTP-GGUF --hf-stem Qwen3.8-27B-Omnimerge-v6 \
      --replace "reasoning_effort|default('xhigh')=>reasoning_effort|default('medium')" \
      --replace "xhigh (default), medium,=>xhigh, medium (default)," \
      --want "reasoning_effort|default('medium')" --unwant "reasoning_effort|default('xhigh')" \
      [--dry-run] [--only TAG,...]
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gguf_template_patch_republish as tp  # noqa: E402  (Hdr, patched_header, verify)

A = "application/vnd.docker.distribution.manifest.v2+json"
REG = "https://registry.ollama.ai/v2"
WORK = os.environ.get("REBLOB_WORK", "/mnt/sdc/ollama_reblob")
STORE = os.environ.get("REBLOB_STORE", "/mnt/sdc/ollama/models")
X = os.environ.get("REBLOB_CLI", "/usr/local/bin/xollama")
FLOOR_GB = float(os.environ.get("REBLOB_FLOOR_GB", "60"))
HEAD = 48 * 1024 * 1024
KNOWN = {"model", "params", "projector", "adapter", "license"}


def log(msg):
    print("[reblob %s] %s" % (time.strftime("%H:%M:%S", time.gmtime()), msg), flush=True)


def http(url, headers=None, rng=None, timeout=300):
    h = dict(headers or {})
    if rng:
        h["Range"] = "bytes=%d-%d" % rng
    return urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=timeout).read()


def manifest(name, tag):
    return json.loads(http("%s/%s/manifests/%s" % (REG, name, tag), {"Accept": A}, timeout=60))


def blob_url(name, digest):
    return "%s/%s/blobs/%s" % (REG, name, digest)


def layers(m, known_only=False):
    out = {}
    for la in m["layers"]:
        k = la["mediaType"].split(".")[-1]
        if known_only and k not in KNOWN:
            continue   # xOllama keeps a local-only manifest-ref entry the registry does not store
        out.setdefault(k, []).append(la["digest"])
    return out


def tags_of(name):
    html = http("https://ollama.com/%s/tags" % name, timeout=60).decode()
    short = name.split("/")[1]
    return sorted(set(re.findall(r'/%s:([A-Za-z0-9._-]+)"' % re.escape(short), html, flags=re.I)))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def curl(url, dst, token=None):
    cmd = ["curl", "-4", "-sS", "-L", "--fail", "--retry", "5", "-C", "-", "-o", dst, url]
    if token:
        cmd[1:1] = ["-H", "Authorization: Bearer " + token]
    subprocess.run(cmd, check=True)


def head_layout(path):
    """(kv_end, data_off, tensor-table bytes) of a GGUF header file (possibly truncated)."""
    h = tp.Hdr(path)
    with open(path, "rb") as f:
        f.seek(h.end)
        tt = f.read(h.data_off - h.end)
    return h.end, h.data_off, hashlib.sha256(tt).hexdigest(), h


def tier_of(tag):
    t = tag
    for p in ("mtp-", "lvision-", "vision-"):
        if t.startswith(p):
            t = t[len(p):]
    return t


def gguf_has(path, want, unwant):
    h = tp.Hdr(path)
    tpl = h.template()
    return (tpl.count(want.encode()) == 1) and (unwant.encode() not in tpl)


def param_lines(params):
    out = []
    for k in sorted(params):
        v = params[k]
        for x in (v if isinstance(v, list) else [v]):
            if isinstance(x, bool):
                s = "true" if x else "false"
            elif isinstance(x, str):
                s = '"""%s"""' % x if ("\n" in x or '"' in x) else x
            else:
                s = repr(x) if isinstance(x, float) else str(x)
            out.append("PARAMETER %s %s" % (k, s))
    return out


def local_manifest(name, tag):
    d = os.path.join(STORE, "manifests", "registry.ollama.ai", name.split("/")[0])
    for n in os.listdir(d):
        if n.lower() == name.split("/")[1].lower():
            p = os.path.join(d, n, tag)
            return json.load(open(p)) if os.path.exists(p) else None
    return None


def store_blob(digest):
    return os.path.join(STORE, "blobs", digest.replace(":", "-"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", required=True)
    ap.add_argument("--hf-repo", required=True)
    ap.add_argument("--hf-stem", required=True)
    ap.add_argument("--replace", action="append", required=True)
    ap.add_argument("--want", required=True)
    ap.add_argument("--unwant", required=True)
    ap.add_argument("--only", default="")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    edits = [tuple(r.split("=>", 1)) for r in a.replace]
    only = set(x for x in a.only.split(",") if x)
    token = os.environ.get("HF_TOKEN")
    os.makedirs(os.path.join(WORK, "done"), exist_ok=True)
    os.makedirs(os.path.join(WORK, "src"), exist_ok=True)
    os.makedirs(os.path.join(WORK, "layers"), exist_ok=True)
    env = dict(os.environ, OLLAMA_HOST=os.environ.get("OLLAMA_HOST", "127.0.0.1:22434"),
               XOLLAMA_HOST=os.environ.get("XOLLAMA_HOST", "127.0.0.1:22434"))

    # 1. inventory
    hf = {x["path"]: x for x in json.loads(http("https://huggingface.co/api/models/%s/tree/main" % a.hf_repo, timeout=60))}
    plan = {}   # old model digest -> {"tags": [(name, tag, manifest, config, params)], ...}
    for name in a.model:
        for tag in tags_of(name):
            if only and tag not in only:
                continue
            m = manifest(name, tag)
            L = layers(m)
            unknown = set(L) - KNOWN
            if unknown or len(L.get("model", [])) != 1:
                log("REFUSE %s:%s layers %s" % (name, tag, sorted(L)))
                return 2
            cfg = json.loads(http(blob_url(name, m["config"]["digest"]), timeout=60))
            params = json.loads(http(blob_url(name, L["params"][0]), timeout=60)) if "params" in L else {}
            plan.setdefault(L["model"][0], {"tags": []})["tags"].append((name, tag, m, cfg, params))
    log("inventory: %d tags, %d distinct model blobs" % (sum(len(v["tags"]) for v in plan.values()), len(plan)))

    # 2. source per old blob
    for old, p in plan.items():
        tiers = sorted(set(tier_of(t[1]) for t in p["tags"]) - {"latest"})
        name = p["tags"][0][0]
        oh = os.path.join(WORK, "src", old[7:19] + ".head")
        if not os.path.exists(oh):
            open(oh, "wb").write(http(blob_url(name, old), rng=(0, HEAD - 1)))
        o_end, o_off, o_tt, _ = head_layout(oh)
        if gguf_has(oh, a.want, a.unwant):
            # already republished (e.g. pushed by an earlier run whose read-back failed): mark, skip
            for (nm, tg, _m, _c, _p) in p["tags"]:
                mk = os.path.join(WORK, "done", "%s_%s.done" % (nm.replace("/", "_"), tg))
                if not os.path.exists(mk):
                    open(mk, "w").write("ok %s (live blob already has the new default)\n" % old)
            p["src"] = ("live", old, None)
            p["size"] = 0
            p["layout"] = None
            log("blob %s already has the new default: %d tags marked done" % (old[7:19], len(p["tags"])))
            continue
        size = [la["size"] for la in p["tags"][0][2]["layers"] if la["digest"] == old][0]
        src = None
        # same weights already planned under another tag set (e.g. OmnimergeLoop = v6 + adapter):
        # identical layout -> reuse that source, so Ollama dedupes the new blob and it uploads once
        for old2, p2 in plan.items():
            if old2 == old or "layout" not in p2 or p2["src"][0] != "blob" or p2["src"][1] != old2:
                continue
            if p2["layout"] == (o_off, o_tt, size) and sorted(set(tier_of(t[1]) for t in p2["tags"]) - {"latest"}) == tiers:
                src = ("blob", old2, None)
                break
        for t in ([] if src else tiers):
            for fn in (a.hf_stem + "-" + t.upper() + ".gguf", a.hf_stem + "-" + t + ".gguf"):
                if fn in hf and hf[fn].get("size") == size:
                    hh = os.path.join(WORK, "src", fn + ".head")
                    if not os.path.exists(hh):
                        open(hh, "wb").write(http("https://huggingface.co/%s/resolve/main/%s" % (a.hf_repo, fn),
                                                  {"Authorization": "Bearer " + token} if token else {}, rng=(0, HEAD - 1)))
                    _e, h_off, h_tt, _h = head_layout(hh)
                    if h_off == o_off and h_tt == o_tt:
                        src = ("hf", fn, hf[fn]["lfs"]["oid"])
                        break
            if src:
                break
        p["src"] = src or ("blob", old, None)
        p["size"] = size
        p["layout"] = (o_off, o_tt, size)
        log("blob %s (%5.1f GB) tiers %s tags %d -> source %s" % (old[7:19], size / 1e9, tiers, len(p["tags"]),
                                                                  p["src"][0] + ":" + p["src"][1][:60]))
    if a.dry_run:
        log("DRY-RUN: nothing created")
        return 0

    # 3. process one source at a time (sources shared by several old blobs are reused)
    by_src = {}
    for old, p in plan.items():
        if p["src"][0] == "live":
            continue
        by_src.setdefault(p["src"][:2], []).append(old)
    fails = 0
    for (kind, ref), olds in by_src.items():
        todo = [(old, t) for old in olds for t in plan[old]["tags"]
                if not os.path.exists(os.path.join(WORK, "done", "%s_%s.done" % (t[0].replace("/", "_"), t[1])))]
        if not todo:
            log("source %s: all tags DONE-CACHED" % ref[:60])
            continue
        size = plan[olds[0]]["size"]
        free = shutil.disk_usage(WORK).free / 1e9
        if free < FLOOR_GB + 2.2 * size / 1e9:
            log("ABORT-DISKFLOOR free %.0f GB < %.0f + 2.2 x %.1f" % (free, FLOOR_GB, size / 1e9))
            return 3
        local = os.path.join(WORK, "src", (os.path.basename(ref) if kind == "hf" else ref[7:19] + ".gguf"))
        try:
            if kind == "hf":
                curl("https://huggingface.co/%s/resolve/main/%s" % (a.hf_repo, ref), local, token)
                got = sha256(local)
                if got != plan[olds[0]]["src"][2]:
                    log("FAIL source sha %s != hub %s" % (got[:12], plan[olds[0]]["src"][2][:12]))
                    fails += 1
                    continue
            else:
                name0 = plan[ref]["tags"][0][0]
                curl(blob_url(name0, ref), local)
                if "sha256:" + sha256(local) != ref:
                    log("FAIL old blob sha mismatch %s" % ref[:19])
                    fails += 1
                    continue
                h = tp.Hdr(local)
                hdr, want_tpl = tp.patched_header(h, edits)
                with open(local, "r+b") as f:
                    f.write(hdr)
                bad = tp.verify(h, local, want_tpl)
                if bad:
                    log("FAIL header patch verify %s: %s" % (ref[:19], bad))
                    fails += 1
                    continue
            if not gguf_has(local, a.want, a.unwant):
                log("FAIL source %s lacks the new default" % local)
                fails += 1
                continue
            log("source %s ready (%.1f GB): %d tags" % (os.path.basename(local), os.path.getsize(local) / 1e9, len(todo)))
            created = []
            for old, (name, tag, m, cfg, params) in todo:
                L = layers(m)
                pre = local_manifest(name, tag) is not None
                mf = ["FROM " + local]
                for kind2 in ("projector", "adapter"):
                    for d in L.get(kind2, []):
                        lp = os.path.join(WORK, "layers", d.replace(":", "-"))
                        if not os.path.exists(lp) or "sha256:" + sha256(lp) != d:
                            curl(blob_url(name, d), lp)
                        mf.append(("FROM " if kind2 == "projector" else "ADAPTER ") + lp)
                for k, kw in (("renderer", "RENDERER"), ("parser", "PARSER"), ("requires", "REQUIRES")):
                    if cfg.get(k):
                        mf.append("%s %s" % (kw, cfg[k]))
                mf += param_lines(params)
                for d in L.get("license", []):
                    txt = http(blob_url(name, d), timeout=60).decode()
                    mf.append('LICENSE """%s"""' % txt)
                mfp = os.path.join(WORK, "Modelfile.%s_%s" % (name.replace("/", "_"), tag))
                open(mfp, "w").write("\n".join(mf) + "\n")
                r = subprocess.run([X, "create", "%s:%s" % (name, tag), "-f", mfp], capture_output=True, text=True, env=env)
                if r.returncode != 0:
                    log("FAIL create %s:%s: %s" % (name, tag, (r.stdout + r.stderr).strip()[-300:]))
                    fails += 1
                    continue
                lm = local_manifest(name, tag)
                if lm is None:
                    log("FAIL %s:%s created but no local manifest found" % (name, tag))
                    fails += 1
                    continue
                LL = layers(lm)
                lcfg = json.load(open(store_blob(lm["config"]["digest"])))
                bad = []
                for k in ("params", "projector", "adapter", "license"):
                    if LL.get(k, []) != L.get(k, []):
                        bad.append("%s %s != live %s" % (k, [x[7:19] for x in LL.get(k, [])], [x[7:19] for x in L.get(k, [])]))
                for k in ("renderer", "parser", "requires"):
                    if lcfg.get(k) != cfg.get(k):
                        bad.append("%s %r != live %r" % (k, lcfg.get(k), cfg.get(k)))
                if "template" in LL:
                    bad.append("template layer present")
                if LL["model"][0] == old:
                    bad.append("model blob unchanged")
                elif not gguf_has(store_blob(LL["model"][0]), a.want, a.unwant):
                    bad.append("new model blob lacks the new default")
                if bad:
                    log("GATE-FAIL %s:%s: %s" % (name, tag, "; ".join(bad)))
                    fails += 1
                    continue
                created.append((name, tag, pre, LL["model"][0]))
                log("  created+gated %s:%s model %s (was %s)" % (name, tag, LL["model"][0][7:19], old[7:19]))
            for name, tag, pre, newd in created:
                r = None
                for i in range(3):
                    r = subprocess.run([X, "push", "%s:%s" % (name, tag)], capture_output=True, text=True, env=env)
                    if r.returncode == 0:
                        break
                    time.sleep(30 * (i + 1))
                live = manifest(name, tag)
                lm = local_manifest(name, tag)
                if r is None or r.returncode != 0 or lm is None or layers(live, True) != layers(lm, True):
                    log("FAIL push/read-back %s:%s rc=%s" % (name, tag, None if r is None else r.returncode))
                    fails += 1
                    continue
                open(os.path.join(WORK, "done", "%s_%s.done" % (name.replace("/", "_"), tag)), "w").write(
                    "ok %s\n" % newd)
                log("  pushed+verified %s:%s" % (name, tag))
            for name, tag, pre, newd in created:
                if not pre and os.path.exists(os.path.join(WORK, "done", "%s_%s.done" % (name.replace("/", "_"), tag))):
                    subprocess.run([X, "rm", "%s:%s" % (name, tag)], capture_output=True, text=True, env=env)
                    open(os.path.join(WORK, "DELETED.log"), "a").write(
                        "%s xollama rm %s:%s (pushed+verified, created by this run, bs2 store copy)\n"
                        % (time.strftime("%FT%TZ", time.gmtime()), name, tag))
        finally:
            if os.path.exists(local):
                os.remove(local)
    log("REBLOB-COMPLETE failures=%d" % fails)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
