"""Verify release metadata and enforce latest-only retention on stable tag pushes."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time
import tomllib
from urllib.request import Request, urlopen


# The cleanup target is always stable. A prerelease with the same numeric core
# precedes it. Build metadata never changes precedence.
NUMBER = r"(?:0|[1-9][0-9]*)"
IDENT = rf"(?:{NUMBER}|[0-9]*[A-Za-z-][0-9A-Za-z-]*)"
VERSION = re.compile(
    rf"({NUMBER})\.({NUMBER})\.({NUMBER})(-{IDENT}(?:\.{IDENT})*)?"
    r"(?:\+[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?"
)


def precedence(version):
    match = VERSION.fullmatch(version)
    if not match:
        return None
    return (*map(int, match.group(1, 2, 3)), match[4] is None)


def older_versions(target, versions):
    """Skip unknown names and equal versions. Reject a stale stable release."""
    key = precedence(target)
    if key is None or not key[-1]:
        raise ValueError("Cleanup requires a stable version")
    older = []
    for version in versions:
        other = precedence(version)
        if other is None:
            continue
        if other > key and other[-1]:
            raise ValueError(f"Newer stable release {version} already exists")
        if other < key:
            older.append(version)
    return older


def manifest_version():
    def version(path):
        return tomllib.loads(Path(path).read_text())["package"]["version"]

    root = version("Cargo.toml")
    if not precedence(root) or root != version("bindings/xll/Cargo.toml"):
        raise ValueError("Kernel and Excel manifests must specify the same valid version")
    return root


def github_releases():
    pages = json.loads(subprocess.check_output([
        "gh", "api", "--paginate", "--slurp", "repos/{owner}/{repo}/releases?per_page=100"
    ]))
    return {r["tag_name"]: r for page in pages for r in page}


def older_releases(version, releases):
    return older_versions(version, (
        tag[1:] for tag, item in releases.items() if tag.startswith("v") and not item["draft"]
    ))


def publish_github(version):
    tag = f"v{version}"
    stable = precedence(version)[-1]
    files = [
        f"dist/reserving-kernels-{version}-wasm32.wasm",
        f"dist/reserving-kernels-{version}-wasm32.wasm.gz",
        f"dist/reserving-kernels-{version}-windows-x64.xll",
        "dist/SHA256SUMS.txt",
    ]
    releases = github_releases()
    older = older_releases(version, releases) if stable else []
    if tag in releases:
        if releases[tag]["draft"] or releases[tag]["prerelease"] == stable:
            raise ValueError(f"Unexpected publication state for {tag}")
        subprocess.run(["gh", "release", "upload", tag, *files, "--clobber"], check=True)
    else:
        flags = [] if stable else ["--prerelease"]
        subprocess.run(["gh", "release", "create", tag, *files, "--verify-tag",
                        "--generate-notes", *flags], check=True)
    if not older:
        return
    current = github_releases()
    # Another tag may have published while the binaries were uploading.
    still_older = older_releases(version, current)
    live = current.get(tag)
    if not live or live["draft"] or live["prerelease"]:
        raise ValueError(f"Cannot confirm live stable release {tag}")
    uploaded = {a["name"]: a for a in live["assets"] if a["state"] == "uploaded"}
    for file in map(Path, files):
        digest = "sha256:" + hashlib.sha256(file.read_bytes()).hexdigest()
        if uploaded.get(file.name, {}).get("digest") != digest:
            raise ValueError(f"Cannot confirm uploaded asset {file}")
    for old in sorted(set(older).intersection(still_older)):
        if current[f"v{old}"]["id"] == releases[f"v{old}"]["id"]:
            subprocess.run(["gh", "release", "delete", f"v{old}", "--yes"], check=True)


def registry_versions():
    request = Request("https://crates.io/api/v1/crates/reserving-kernels", headers={
        "User-Agent": "reserving-kernels-release (https://github.com/SinisterRob/reserving-kernels)"
    })
    with urlopen(request, timeout=30) as response:
        data = json.load(response)
    if data["crate"]["id"] != "reserving-kernels":
        raise ValueError("Unexpected crates.io response")
    return {v["num"]: v["yanked"] for v in data["versions"]}


def publish_crate(version):
    versions = registry_versions()
    older_versions(version, (v for v, yanked in versions.items() if not yanked))
    if version not in versions:
        subprocess.run(["cargo", "publish", "--locked", "--registry", "crates-io"], check=True)
        for delay in (1, 2, 4, 8, 16, 32):
            time.sleep(delay)
            versions = registry_versions()
            if version in versions:
                break
    if versions.get(version) is not False:
        raise ValueError(f"Cannot confirm active crate {version}")
    older = older_versions(version, (v for v, yanked in versions.items() if not yanked))
    for old in sorted(older):
        subprocess.run(["cargo", "yank", "--registry", "crates-io", "--version", old], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("verify", "github", "crates"))
    action = parser.parse_args().action
    version = manifest_version()
    ref = os.environ.get("GITHUB_REF", "")
    tag = f"v{version}"
    if ref.startswith("refs/tags/") and ref != f"refs/tags/{tag}":
        raise ValueError(f"Tag {ref} does not match {tag}")
    if action == "verify":
        print(f"version={version}")
        print(f"tag={tag}")
        return
    if os.environ.get("GITHUB_EVENT_NAME") != "push" or ref != f"refs/tags/{tag}":
        raise ValueError("Publication requires a matching tag push")
    if action == "github":
        publish_github(version)
    elif precedence(version)[-1]:
        publish_crate(version)
    else:
        raise ValueError("Only stable tags can publish to crates.io")


if __name__ == "__main__":
    main()
