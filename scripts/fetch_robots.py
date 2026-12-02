#!/usr/bin/env python3
"""Download the open humanoid-robot models listed in configs/robots.json into assets/robots/<id>/, and generate the
approximate stand-ins (robots with no published model) with scripts/gen_approx_humanoid.py.

    python scripts/fetch_robots.py                    # everything (~140 MB)
    python scripts/fetch_robots.py --only unitree_g1 figure02_approx
    python scripts/fetch_robots.py --list             # what would be fetched, and what is already here

Each open model keeps its repository layout under assets/robots/<id>/ (so MJCF mesh paths resolve), plus the
repository's LICENSE and an info.json (source repo, commit, license). Files that already exist are skipped, so the
script can be re-run to resume. Set GITHUB_TOKEN to raise the GitHub API rate limit.
"""
import argparse
import json
import os
import subprocess
import sys
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEST = os.path.join(ROOT, "assets", "robots")
sys.path.insert(0, ROOT)


def _get(url, api=False):
    h = {"User-Agent": "worldsim-robot-fetch"}
    if api and os.environ.get("GITHUB_TOKEN"):
        h["Authorization"] = f"Bearer {os.environ['GITHUB_TOKEN']}"
    with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=180) as r:
        return r.read()


def download(url, dest):
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return 0
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    data = _get(url)
    with open(dest + ".part", "wb") as f:
        f.write(data)
    os.replace(dest + ".part", dest)
    return len(data)


def have(rid, r):
    d = os.path.join(DEST, rid)
    return os.path.exists(os.path.join(d, "info.json")) and os.path.exists(os.path.join(d, r["mjcf"]["physics"]))


def fetch_repo(rid, r):
    """Copy the listed dirs/files of the source repo (and of any `extra` repos) into assets/robots/<id>/."""
    d, n, sources = os.path.join(DEST, rid), 0, []
    for s in [r["source"]] + r["source"].get("extra", []):
        commit = json.loads(_get(f"https://api.github.com/repos/{s['repo']}/commits/{s['ref']}", api=True))["sha"]
        tree = json.loads(_get(f"https://api.github.com/repos/{s['repo']}/git/trees/{commit}?recursive=1", api=True))
        if tree.get("truncated"):
            raise RuntimeError(f"GitHub tree listing of {s['repo']} truncated")
        paths = [t["path"] for t in tree["tree"] if t["type"] == "blob"
                 and any(t["path"].startswith(x.rstrip("/") + "/") for x in s.get("dirs", []))
                 and not any(sk in t["path"] for sk in s.get("skip", []))]
        paths += s.get("files", [])
        for p in paths:
            n += download(f"https://raw.githubusercontent.com/{s['repo']}/{commit}/{p}", os.path.join(d, p))
        sources.append({"repo": f"https://github.com/{s['repo']}", "commit": commit, "license": s["license"],
                        "files": len(paths)})
    with open(os.path.join(d, "info.json"), "w") as f:
        json.dump({"id": rid, "maker": r["maker"], "model": r["model"], "approximation": False,
                   "sources": sources}, f, indent=1)
    return n


def generate(rid, r):
    out = os.path.join(DEST, rid)
    subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "gen_approx_humanoid.py"), rid, "--out", out],
                   check=True)
    return sum(os.path.getsize(os.path.join(out, f)) for f in os.listdir(out))


def main():
    from worldsim.robots.registry import load_registry
    reg = load_registry()
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=sorted(reg), choices=sorted(reg))
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--force", action="store_true", help="regenerate the approximations and Blender exports even if present")
    a = ap.parse_args()
    if a.list:
        for rid in a.only:
            r = reg[rid]
            kind = "approximation" if r["approximation"] else r["source"]["repo"]
            print(f"{'ok ' if have(rid, r) else '-- '}{rid:16s} {kind}")
        return
    os.makedirs(DEST, exist_ok=True)
    total, failed = 0, []
    for rid in a.only:
        r = reg[rid]
        if have(rid, r) and not (a.force and r["approximation"]):
            continue
        try:
            n = generate(rid, r) if r["approximation"] else fetch_repo(rid, r)
            total += n
            print(f"[robots] {rid} ({n / 1e6:.1f} MB)", flush=True)
        except Exception as e:  # keep going; anything missing is reported by worldsim.robots.registry.available()
            failed.append(rid)
            print(f"[robots] {rid} FAILED: {e}", file=sys.stderr, flush=True)
    from worldsim.robots.to_blender import export  # per-link meshes + tree.json for blender/robots.py
    for rid in a.only:
        if rid not in failed and (not os.path.exists(os.path.join(DEST, rid, "blender", "tree.json")) or a.force):
            export(rid)
    print(f"[robots] done: {total / 1e6:.0f} MB into {DEST}" + (f"; failed: {failed}" if failed else ""))


if __name__ == "__main__":
    main()
