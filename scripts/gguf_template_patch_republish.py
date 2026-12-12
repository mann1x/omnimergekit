#!/usr/bin/env python3
"""Patch the chat template of every published GGUF tier of an HF repo IN PLACE (header only) and republish.

WHY
---
Qwen3.8-27B's chat template (inherited by Omnimerge-v6 / OmnimergeLoop-v6) defaults
`reasoning_effort` to xhigh and then adds "Reasoning effort is set to xhigh. Please think
carefully..." to the system turn whenever thinking is on. Owner 2026-12-12 (bm-923): the default
must be medium. Measured on manic_miner: v6 thinks ~1.7x longer per request under the xhigh line.

HOW (no copy, no requant)
-------------------------
A GGUF header is followed by zero padding up to `general.alignment` before the tensor data. When
the edited template grows by no more than that padding, the header is rewritten in place and the
data offset does not move: every tensor byte is untouched. A tier whose padding is too small is
REFUSED (never shifted). Each edit is an exact string replacement that must match exactly once.

Per tier: download (curl -4, single stream: hf_xet freezes on big files on bs2) -> sha256 of the
download MUST equal the hub's LFS sha256 -> header rewrite -> re-parse: data offset, tensor table,
every other KV byte-identical, template == expected -> new sha256 -> upload the tier + its .sha256
sidecar (filename inside the sidecar kept as published) -> same bytes to every --mirror repo whose
tier has the same ORIGINAL sha256 (OmnimergeLoop mirrors v6 byte for byte; Xet dedups the upload)
-> delete local file -> marker. A re-run skips tiers with a marker (idempotent).

  gguf_template_patch_republish.py --repo ManniX-ITA/Qwen3.8-27B-Omnimerge-v6-MTP-GGUF \\
      --mirror ManniX-ITA/Qwen3.8-27B-OmnimergeLoop-v6-MTP-GGUF=Omnimerge-v6:OmnimergeLoop-v6 \\
      --replace "reasoning_effort|default('xhigh')=>reasoning_effort|default('medium')" \\
      --replace "xhigh (default), medium,=>xhigh, medium (default)," [--only Q4_K_M] [--dry-run]
"""
import argparse
import hashlib
import os
import shutil
import struct
import subprocess
import sys
import time

WORK = os.environ.get("TPLPATCH_WORK", "/mnt/sdc/v6_tpl_medium")
FLOOR_GB = float(os.environ.get("TPLPATCH_FLOOR_GB", "120"))
KEY = "tokenizer.chat_template"


def log(msg):
    print("[tplpatch %s] %s" % (time.strftime("%T %Z"), msg), flush=True)


def sha256_file(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


class Hdr:
    """Byte-exact parse of a GGUF v2/v3 header: KV spans, tensor table, data offset."""

    def __init__(self, path):
        with open(path, "rb") as f:
            self.raw = f.read(64 << 20)
        b, o = self.raw, 0
        if b[:4] != b"GGUF":
            raise ValueError("not a GGUF")
        self.version = struct.unpack_from("<I", b, 4)[0]
        if self.version not in (2, 3):
            raise ValueError("GGUF version %d" % self.version)
        nt, nkv = struct.unpack_from("<QQ", b, 8)
        o = 24
        self.kv = {}  # key -> (start_of_kv, start_of_value, end_of_kv, type)
        self.align = 32

        def rstr(o):
            n = struct.unpack_from("<Q", b, o)[0]
            return b[o + 8:o + 8 + n], o + 8 + n

        def skip(t, o):
            fixed = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
            if t in fixed:
                return o + fixed[t]
            if t == 8:
                return rstr(o)[1]
            if t == 9:
                et, n = struct.unpack_from("<IQ", b, o)
                o += 12
                for _ in range(n):
                    o = skip(et, o)
                return o
            raise ValueError("bad kv type %d" % t)

        for _ in range(nkv):
            s = o
            k, o = rstr(o)
            t = struct.unpack_from("<I", b, o)[0]
            v = o + 4
            o = skip(t, v)
            self.kv[k.decode()] = (s, v, o, t)
            if k == b"general.alignment":
                self.align = struct.unpack_from("<I", b, v)[0]
        self.kv_end = o
        for _ in range(nt):
            o = rstr(o)[1]
            nd = struct.unpack_from("<I", b, o)[0]
            o += 4 + 8 * nd + 4 + 8
        self.end = o
        self.data_off = (o + self.align - 1) // self.align * self.align
        self.tensor_table = b[self.kv_end:self.end]
        if self.end > len(b):
            raise ValueError("header larger than read window")

    def kv_bytes(self, key):
        s, _, e, _ = self.kv[key]
        return self.raw[s:e]

    def template(self):
        _, v, e, t = self.kv[KEY]
        assert t == 8
        return self.raw[v + 8:e]


def patched_header(h, edits):
    tpl = h.template().decode("utf-8")
    for old, new in edits:
        n = tpl.count(old)
        if n != 1:
            raise ValueError("edit %r matches %d times (need exactly 1)" % (old, n))
        tpl = tpl.replace(old, new)
    nb = tpl.encode("utf-8")
    _, v, e, _ = h.kv[KEY]
    body = h.raw[:v] + struct.pack("<Q", len(nb)) + nb + h.raw[e:h.end]
    if len(body) > h.data_off:
        raise ValueError("header grows past data offset (%d > %d): refuse to shift tensors"
                         % (len(body), h.data_off))
    return body + b"\0" * (h.data_off - len(body)), nb


def verify(before, after_path, want_tpl):
    a = Hdr(after_path)
    if a.data_off != before.data_off:
        return "data offset moved %d -> %d" % (before.data_off, a.data_off)
    if a.tensor_table != before.tensor_table:
        return "tensor table changed"
    if set(a.kv) != set(before.kv):
        return "kv key set changed"
    for k in before.kv:
        if k != KEY and a.kv_bytes(k) != before.kv_bytes(k):
            return "kv %s changed" % k
    if a.template() != want_tpl:
        return "template != expected"
    if a.raw[a.end:a.data_off].strip(b"\0"):
        return "non-zero padding"
    # Independent reader (llama.cpp's gguf-py) on the whole file: tensor count + every tensor in range.
    from gguf import GGUFReader
    try:
        r = GGUFReader(after_path)
    except ValueError as e:
        if "GGMLQuantizationType" not in str(e):
            raise
        # opencoti-only types (PTQ1_0=143, PQ2_0) are unknown to stock gguf-py; the byte-identity
        # checks above (tensor table, every other KV, data offset) still hold for these tiers.
        log("   gguf-py cannot read this quant type (%s): cross-check skipped" % e)
        return None
    if len(r.tensors) != struct.unpack_from("<Q", before.raw, 8)[0]:
        return "gguf-py tensor count %d" % len(r.tensors)
    fl = r.fields.get(KEY)
    if fl is None or bytes(fl.parts[fl.data[0]]) != want_tpl:
        return "gguf-py template mismatch"
    return None


def download(repo, fn, dst):
    url = "https://huggingface.co/%s/resolve/main/%s" % (repo, fn)
    tok = os.environ["HF_TOKEN"]
    cmd = ["curl", "-4", "-sS", "-L", "--fail", "--retry", "5", "--retry-delay", "10",
           "-C", "-", "-H", "Authorization: Bearer " + tok, "-o", dst, url]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=7200)
    if r.returncode != 0:
        raise RuntimeError("curl rc=%d %s" % (r.returncode, r.stderr.strip()[-200:]))


def lfs_map(api, repo):
    return {s.rfilename: (s.lfs.sha256 if s.lfs else None)
            for s in api.model_info(repo, files_metadata=True).siblings}


MAX_NEW_MB = float(os.environ.get("TPLPATCH_MAX_NEW_MB", "256"))
# Owner 2026-12-12: Xet dedup can miss part of a big tier (F16 54.7 GB re-sent 3.7 GB); a miss up
# to this fraction of the file is accepted, anything above still stops the batch.
MAX_NEW_FRAC = float(os.environ.get("TPLPATCH_MAX_NEW_FRAC", "0.10"))
UNITS = {"B": 1, "KB": 1e3, "MB": 1e6, "GB": 1e9, "TB": 1e12, "kB": 1e3}


def new_data_bytes(out):
    """Largest 'New Data Upload: <done>' figure hf_xet reported (bytes), or None if absent."""
    import re
    vals = []
    for line in re.split(r"[\r\n]", out):
        if "New Data Upload" in line:
            vals += [float(n) * UNITS.get(u, 1) for n, u in re.findall(r"([0-9.]+)\s*([kKMGT]?B)\s*/", line)]
    return max(vals) if vals else None


def tx_bytes():
    """Bytes sent on every non-loopback interface: what an upload actually put on the wire
    (hf CLI prints no Xet dedup report without a TTY). Other senders only inflate it."""
    tot = 0
    for line in open("/proc/net/dev").read().splitlines()[2:]:
        name, rest = line.split(":", 1)
        if name.strip() != "lo" and not name.strip().startswith(("docker", "veth", "br-")):
            tot += int(rest.split()[8])
    return tot


def _proc_tree(root):
    """PIDs of root and its descendants (from /proc)."""
    kids = {}
    for d in os.listdir("/proc"):
        if d.isdigit():
            try:
                ppid = int(open("/proc/%s/stat" % d).read().rsplit(")", 1)[1].split()[1])
            except (OSError, IndexError, ValueError):
                continue
            kids.setdefault(ppid, []).append(int(d))
    out, todo = set(), [root]
    while todo:
        q = todo.pop()
        if q not in out:
            out.add(q)
            todo.extend(kids.get(q, []))
    return out


def _sock_sent(pids, seen):
    """Fold bytes_sent of every TCP socket owned by pids into seen {socket: max bytes}."""
    try:
        txt = subprocess.run(["ss", "-tnpiH"], capture_output=True, text=True, timeout=20).stdout
    except (OSError, subprocess.TimeoutExpired):
        return
    key = None
    for line in txt.splitlines():
        if "pid=" in line:
            owned = any(("pid=%d," % q) in line for q in pids)
            parts = line.split()
            key = (parts[3], parts[4]) if owned and len(parts) > 4 else None
        elif key is not None and "bytes_sent:" in line:
            v = int(line.split("bytes_sent:", 1)[1].split()[0])
            seen[key] = max(seen.get(key, 0), v)
            key = None


def run_counting(cmd, env, timeout):
    """Run cmd; return (CompletedProcess-like, bytes its own TCP sockets sent). The NIC
    counter alone counted a concurrent 7.25 GB ollama push as this upload (2026-12-12 Q4_K_S)."""
    seen = {}
    pr = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
    import threading
    buf = []
    th = threading.Thread(target=lambda: buf.append(pr.stdout.read()), daemon=True)
    th.start()
    t_end = time.monotonic() + timeout
    while pr.poll() is None:
        _sock_sent(_proc_tree(pr.pid), seen)
        if time.monotonic() > t_end:
            pr.kill()
            break
        time.sleep(0.5)
    pr.wait()
    th.join(30)
    return pr.returncode, "".join(buf), (sum(seen.values()) if seen else None)


def upload(repo, local, fn, side_text, msg, tries=3):
    """Owner 2026-12-12: an upload may carry ONLY the metadata change. Goes through the hf CLI so
    hf_xet's dedup report ('New Data Upload') is captured; above TPLPATCH_MAX_NEW_MB, or with no
    report at all, the batch stops so nobody re-pushes a ladder by accident."""
    stage = os.path.join(WORK, "stage", repo.replace("/", "_"))
    shutil.rmtree(stage, ignore_errors=True)
    os.makedirs(os.path.dirname(os.path.join(stage, fn)), exist_ok=True)
    os.link(local, os.path.join(stage, fn))
    open(os.path.join(stage, fn + ".sha256"), "w").write(side_text)
    hf = os.path.join(os.path.dirname(sys.executable), "hf")
    env = dict(os.environ, HF_HUB_DISABLE_PROGRESS_BARS="0", TQDM_MININTERVAL="5")
    try:
        for i in range(1, tries + 1):
            t0 = tx_bytes()
            rc, out, own = run_counting([hf, "upload", repo, stage, ".", "--commit-message", msg],
                                        env, 7200)
            sent = tx_bytes() - t0
            if rc == 0:
                rep = new_data_bytes(out)
                # Decide on the upload's OWN sockets; the host NIC total only when no socket was seen.
                basis = own if own is not None else sent
                log("   %s:%s uploaded: own sockets sent %s, NIC sent %.1f MB (whole host), xet report %s "
                    "(file %.2f GB)" % (repo, fn, "n/a" if own is None else "%.1f MB" % (own / 1e6),
                                        sent / 1e6, "none" if rep is None else "%.1f MB" % (rep / 1e6),
                                        os.path.getsize(local) / 1e9))
                return max(basis, rep or 0)
            log("   upload %s attempt %d rc=%d: %s" % (repo, i, rc, out.strip()[-300:]))
            if i < tries:
                time.sleep(60 * i)
        raise RuntimeError("upload failed after %d attempts" % tries)
    finally:
        shutil.rmtree(stage, ignore_errors=True)


def check_new(nb, where, size):
    if nb is None:
        return "ABORT-UPLOADSIZE-UNREPORTED(%s): stop and check by hand" % where
    cap = max(MAX_NEW_MB * 1e6, MAX_NEW_FRAC * size)
    if nb > cap:
        return "ABORT-UPLOADSIZE(%s sent %.0f MB > %.0f MB)" % (where, nb / 1e6, cap / 1e6)
    return None


def sidecar(api, repo, fn, digest):
    """Keep the filename the published sidecar names (Loop's sidecars name the v6 file)."""
    from huggingface_hub import hf_hub_download
    name = os.path.basename(fn)
    try:
        old = open(hf_hub_download(repo, fn + ".sha256", local_dir=os.path.join(WORK, "side", repo.replace("/", "_")))).read().split()
        if len(old) >= 2:
            name = old[1]
    except Exception:
        pass
    return "%s  %s\n" % (digest, name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--mirror", action="append", default=[],
                    help="REPO=FROM:TO -- also publish to REPO, tier name with FROM replaced by TO")
    ap.add_argument("--replace", action="append", required=True, help="OLD=>NEW, exactly one match")
    ap.add_argument("--only", default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--message", default="chat template: default reasoning_effort medium (was xhigh)")
    a = ap.parse_args()
    edits = [tuple(r.split("=>", 1)) for r in a.replace]
    os.environ["HF_TOKEN"]  # fail loud if absent

    from huggingface_hub import HfApi
    api = HfApi()
    os.makedirs(os.path.join(WORK, "done"), exist_ok=True)
    src_lfs = lfs_map(api, a.repo)
    mirrors = []
    for m in a.mirror:
        repo, rn = m.split("=", 1)
        frm, to = rn.split(":", 1)
        mirrors.append((repo, frm, to, lfs_map(api, repo)))
    tiers = sorted(f for f in src_lfs if f.endswith(".gguf"))
    if a.only:
        want = set(a.only.split(","))
        tiers = [t for t in tiers if t in want or any(t.endswith("-%s.gguf" % w) for w in want)]
    log("repo=%s tiers=%d mirrors=%s edits=%s dry=%s" % (a.repo, len(tiers), [m[0] for m in mirrors], edits, a.dry_run))

    summary, t0 = {}, time.time()
    for i, fn in enumerate(tiers, 1):
        st = process(api, a, fn, src_lfs[fn], mirrors, edits)
        k = st.split("(")[0].split(":")[0]
        summary[k] = summary.get(k, 0) + 1
        log("[%2d/%d] %-50s -> %s" % (i, len(tiers), fn, st))
        if st.startswith("ABORT"):
            return 2
    log("=== SUMMARY %dm === %s" % ((time.time() - t0) // 60, summary))
    bad = sum(v for k, v in summary.items() if k.startswith("FAIL"))
    log("TPLPATCH-COMPLETE failures=%d" % bad)
    return 1 if bad else 0


def mirror_only(api, a, fn, orig_sha, new_sha, mirrors, marker):
    """Source already patched on the hub (an upload-size stop came between source and mirror):
    fetch the PATCHED source tier, check it is exactly the bytes we published, push the mirrors."""
    if a.dry_run:
        return "DRY-MIRROR-ONLY"
    local = os.path.join(WORK, "dl", os.path.basename(fn))
    os.makedirs(os.path.dirname(local), exist_ok=True)
    try:
        download(a.repo, fn, local)
        got = sha256_file(local)
        if got != new_sha:
            return "FAILDL-sha(patched source %s != recorded %s)" % (got[:12], new_sha[:12])
        sizes = []
        for repo, frm, to, lfs in mirrors:
            mfn = fn.replace(frm, to)
            if mfn not in lfs or lfs[mfn] == new_sha:
                continue
            if lfs[mfn] != orig_sha:
                log("   mirror %s:%s sha differs from source (%s): NOT mirrored" % (repo, mfn, (lfs[mfn] or "none")[:12]))
                continue
            nb = upload(repo, local, mfn, sidecar(api, repo, mfn, new_sha), a.message + " (%s)" % mfn)
            sizes.append("%s=%.1fMB" % (repo.split("/")[1], nb / 1e6))
            stop = check_new(nb, repo, os.path.getsize(local))
            if stop:
                return stop
        open(marker, "w").write("ok %s -> %s mirror-only %s\n" % (orig_sha, new_sha, sizes))
        return "OK-MIRROR(%s)" % " ".join(sizes)
    finally:
        if os.path.exists(local):
            os.remove(local)


def process(api, a, fn, hub_sha, mirrors, edits):
    marker = os.path.join(WORK, "done", fn.replace("/", "_") + ".done")
    if os.path.exists(marker):
        m = open(marker).read().split()
        if m and m[0] == "ok-src-only" and mirrors:
            return mirror_only(api, a, fn, m[1], m[3], mirrors, marker)
        return "DONE-CACHED"
    free = shutil.disk_usage(WORK).free / 1e9
    if free < FLOOR_GB:
        return "ABORT-DISKFLOOR(free %.0f GB < %.0f)" % (free, FLOOR_GB)
    local = os.path.join(WORK, "dl", os.path.basename(fn))
    os.makedirs(os.path.dirname(local), exist_ok=True)
    try:
        try:
            download(a.repo, fn, local)
        except Exception as e:
            return "FAILDL: %s" % e
        got = sha256_file(local)
        if got != hub_sha:
            return "FAILDL-sha(%s != hub %s)" % (got[:12], (hub_sha or "none")[:12])
        try:
            h = Hdr(local)
        except Exception as e:
            return "FAILPARSE: %s" % e
        if KEY not in h.kv:
            open(marker, "w").write("no-template %s\n" % got)
            return "SKIP-NO-TEMPLATE"
        try:
            hdr, want_tpl = patched_header(h, edits)
        except ValueError as e:
            if all(new in h.template().decode() for _, new in edits) and not any(
                    old in h.template().decode() for old, _ in edits):
                open(marker, "w").write("already %s\n" % got)
                return "ALREADY-OK"
            return "FAILEDIT: %s" % e
        if a.dry_run:
            return "DRY(header end %d -> %d, data offset %d)" % (h.end, h.end + len(want_tpl) - len(h.template()), h.data_off)
        with open(local, "r+b") as f:
            f.write(hdr)
        try:
            bad = verify(h, local, want_tpl)
        except Exception as e:
            bad = "verify raised %s: %s" % (type(e).__name__, e)
        if bad:
            return "FAILVERIFY: %s" % bad
        new_sha = sha256_file(local)
        nb = upload(a.repo, local, fn, sidecar(api, a.repo, fn, new_sha), a.message + " (%s)" % fn)
        sizes = ["%s=%s" % (a.repo.split("/")[1], "?" if nb is None else "%.1fMB" % (nb / 1e6))]
        stop = check_new(nb, a.repo, os.path.getsize(local))
        if stop:
            open(marker, "w").write("ok-src-only %s -> %s %s\n" % (got, new_sha, sizes))
            return stop
        done = [a.repo.split("/")[1]]
        for repo, frm, to, lfs in mirrors:
            mfn = fn.replace(frm, to)
            if mfn not in lfs:
                continue
            if lfs[mfn] != hub_sha:
                log("   mirror %s:%s sha differs from source (%s): NOT mirrored" % (repo, mfn, (lfs[mfn] or "none")[:12]))
                continue
            nb = upload(repo, local, mfn, sidecar(api, repo, mfn, new_sha), a.message + " (%s)" % mfn)
            sizes.append("%s=%s" % (repo.split("/")[1], "?" if nb is None else "%.1fMB" % (nb / 1e6)))
            stop = check_new(nb, repo, os.path.getsize(local))
            if stop:
                return stop
            done.append(repo.split("/")[1])
        open(marker, "w").write("ok %s -> %s %s\n" % (got, new_sha, sizes))
        return "OK(%s -> %s, new data %s)" % (got[:8], new_sha[:8], " ".join(sizes))
    finally:
        if os.path.exists(local):
            os.remove(local)


if __name__ == "__main__":
    sys.exit(main())
