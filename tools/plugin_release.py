"""Build a wheel-and-plugin payload for the installed Pulserver environment."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata as metadata
import io
import json
import platform
import re
import shutil
import tarfile
import tempfile
import zipfile
from email.parser import Parser
from pathlib import Path

try:
    import tomllib
except ImportError:
    import tomli as tomllib


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_config(root):
    config = json.loads((root / "plugin-release.json").read_text())
    if not re.fullmatch(r"[a-z][a-z0-9-]*", config["name"]):
        raise ValueError("bundle name must contain lowercase letters, digits or hyphens")
    names = set()
    for plugin in config["plugins"]:
        name = plugin["name"]
        if not re.fullmatch(r"[a-z][a-z0-9_]*", name) or name in names:
            raise ValueError("plugin names must be unique Python identifiers")
        names.add(name)
        if not (plugin.get("sequence") or plugin.get("recon")):
            raise ValueError(f"{name} has no sequence or reconstruction")
        for kind in ("sequence", "recon"):
            if plugin.get(kind):
                source_path(root, plugin[kind])
    if not names:
        raise ValueError("no deployable plugins declared")
    for module in config["imports"]:
        if not re.fullmatch(r"[a-zA-Z_]\w*(\.[a-zA-Z_]\w*)*", module):
            raise ValueError("imports must be module names")
    return config


def source_path(root, name):
    candidate = (root / name).resolve()
    if not candidate.is_relative_to(root.resolve()) or not candidate.is_file():
        raise ValueError(f"not a repository file: {name}")
    return candidate


def build(root, wheel, manual, version, commit, output):
    root = root.resolve()
    config = read_config(root)
    if not re.fullmatch(r"[0-9][a-zA-Z0-9.]*", version):
        raise ValueError("invalid release version")
    project = tomllib.loads((root / "pyproject.toml").read_text())["project"]
    if project.get("version") != version:
        raise ValueError("release tag and pyproject.toml version must match")
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("record the full source commit SHA")
    if wheel.suffix != ".whl" or not wheel.is_file():
        raise ValueError("build the package wheel before the release payload")
    with zipfile.ZipFile(wheel) as archive:
        names = [name for name in archive.namelist() if name.endswith(".dist-info/METADATA")]
        if len(names) != 1:
            raise ValueError("wheel must contain one distribution")
        wheel_metadata = Parser().parsestr(archive.read(names[0]).decode())
    normalized = lambda name: re.sub(r"[-_.]+", "-", name).lower()
    if normalized(wheel_metadata["Name"]) != normalized(project["name"]) or wheel_metadata["Version"] != version:
        raise ValueError("wheel distribution and version must match pyproject.toml")
    if not manual.is_file() or not manual.read_bytes().startswith(b"%PDF-"):
        raise ValueError("a rendered PDF manual is required")
    output.mkdir(parents=True, exist_ok=True)
    stem = f"{config['name']}-{version}"
    with tempfile.TemporaryDirectory() as temporary:
        payload = Path(temporary) / "payload"
        payload.mkdir()
        for source, target in [(wheel, f"wheels/{wheel.name}"),
                               (manual, "manual.pdf"),
                               (root / "docs/manual.md", "manual.md"),
                               (root / "LICENSE", "LICENSE"),
                               (Path(__file__).with_name("install_plugin.py"), "install_plugin.py")]:
            destination = payload / target
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination)
        plugins = []
        for entry in config["plugins"]:
            record = dict(entry)
            for kind in ("sequence", "recon"):
                if entry.get(kind):
                    source = source_path(root, entry[kind])
                    target = f"plugins/{kind}/{entry['name']}.py"
                    (payload / target).parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(source, payload / target)
                    record[kind] = target
            plugins.append(record)
        protocols = root / "build/protocols"
        for entry in config["plugins"]:
            if entry.get("sequence"):
                listing = protocols / f"{entry['name']}.txt"
                if not listing.is_file():
                    raise ValueError("run tools/check_plugins.py before packaging")
                destination = payload / "protocols" / listing.name
                destination.parent.mkdir(exist_ok=True)
                shutil.copyfile(listing, destination)
        requirements = [line.strip() for line in (root / "requirements-release.txt").read_text().splitlines()
                        if line.strip() and not line.startswith("#")]
        examples = root / "build/examples.json"
        if not examples.is_file():
            raise ValueError("run tools/check_plugins.py to resolve example prescriptions")
        (payload / "protocols").mkdir(exist_ok=True)
        shutil.copyfile(examples, payload / "protocols/examples.json")
        manifest = {
            "schema": 1, "name": config["name"], "version": version,
            "commit": commit, "platform": "linux-x86_64",
            "requires_python": ">=3.10", "requirements": requirements,
            "imports": config["imports"], "plugins": plugins,
            "example_protocols": "protocols/examples.json",
            "tested_environment": {"python": platform.python_version()},
            "validation": "Release CI and package tests; scanner acceptance is site-specific.",
            "files": {},
        }
        for name in ("pulserver", "pypulseqpp", "blochsim", "bartorch", "torch", "numpy", project["name"]):
            try:
                manifest["tested_environment"][name] = metadata.version(name)
            except metadata.PackageNotFoundError:
                pass
        for file in sorted(payload.rglob("*")):
            if file.is_file():
                manifest["files"][file.relative_to(payload).as_posix()] = sha256(file)
        encoded = json.dumps(manifest, indent=2) + "\n"
        (payload / "manifest.json").write_text(encoded)
        compressed = io.BytesIO()
        with tarfile.open(fileobj=compressed, mode="w:gz") as archive:
            for file in sorted(payload.rglob("*")):
                if file.is_file():
                    archive.add(file, arcname=file.relative_to(payload).as_posix())
        blob = compressed.getvalue()
        header = Path(__file__).with_name("archive-header.sh").read_text()
        header = header.replace("@PAYLOAD_SHA256@", hashlib.sha256(blob).hexdigest())
        run = output / f"{stem}.run"
        run.write_bytes(header.encode() + blob)
        run.chmod(0o755)
        (output / f"{stem}-manifest.json").write_text(encoded)
        shutil.copyfile(manual, output / f"{stem}-manual.pdf")
        shutil.copyfile(wheel, output / wheel.name)
        assets = [run, output / f"{stem}-manifest.json", output / f"{stem}-manual.pdf", output / wheel.name]
        (output / "SHA256SUMS").write_text("".join(f"{sha256(p)}  {p.name}\n" for p in assets))
    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--wheel", type=Path, required=True)
    parser.add_argument("--manual", type=Path, required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--output", type=Path, default=Path("dist/release"))
    args = parser.parse_args()
    print(build(args.root, args.wheel, args.manual, args.version.removeprefix("v"), args.commit, args.output))


if __name__ == "__main__":
    main()
