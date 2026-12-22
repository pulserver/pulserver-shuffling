"""Install one selected plugin into an existing Pulserver scanner environment."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata as metadata
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path


def verify(payload):
    manifest = json.loads((payload / "manifest.json").read_text())
    if manifest["schema"] != 1:
        raise ValueError("unsupported bundle schema")
    for name, expected in manifest["files"].items():
        file = (payload / name).resolve()
        if not file.is_relative_to(payload.resolve()) or not file.is_file():
            raise ValueError(f"missing payload file: {name}")
        if hashlib.sha256(file.read_bytes()).hexdigest() != expected:
            raise ValueError(f"payload checksum mismatch: {name}")
    return manifest


def install_plan(payload, root, base_dir, index, name, replace=False):
    if index < 50:
        raise ValueError("indices below 50 are reserved for shipped plugins")
    if not base_dir.startswith("/") or ".." in Path(base_dir).parts:
        raise ValueError("base directory must be an absolute path without '..'")
    base = root.resolve() / base_dir.lstrip("/")
    if not base.resolve().is_relative_to(root.resolve()):
        raise ValueError("base directory escapes the selected root")
    manifest = verify(payload)
    plugins = manifest["plugins"]
    selected = [p for p in plugins if p["name"] == name] if name else plugins
    if len(selected) != 1:
        raise ValueError("select one --plugin: " + ", ".join(p["name"] for p in plugins))
    selected = selected[0]
    links = []
    for kind, directory, prefix in (("sequence", "sequences", "sequence"), ("recon", "recon", "recon")):
        if selected.get(kind):
            source = (payload / selected[kind]).resolve()
            if not source.is_relative_to(payload.resolve()) or source.relative_to(payload.resolve()).as_posix() not in manifest["files"]:
                raise ValueError("plugin entry is not a verified payload file")
            target = base / directory / "src" / manifest["name"] / f"{selected['name']}.py"
            link = base / directory / f"{prefix}{index}.py"
            links.append((source, target, link))
    # A sequence-only plugin must not inherit another plugin's reconstruction.
    occupied = [base / "sequences" / f"sequence{index}.py",
                base / "sequences" / f"sequence{index}.seq",
                base / "recon" / f"recon{index}.py"]
    expected = {link: target for _, target, link in links}
    for link in occupied:
        if not (link.exists() or link.is_symlink()):
            continue
        same = link.is_symlink() and link in expected and link.resolve() == expected[link].resolve()
        if not same and not replace:
            raise ValueError(f"index {index} is occupied at {link}; select another index or use --replace")
    psd = None
    if selected.get("sequence"):
        for directory in (root / "opt/gehc/mr_psd_dist/root/usr/psd", root / "srv/nfs/psd/usr/psd"):
            if (directory / "pulserver").exists():
                psd = directory
                break
        if psd is None or not (base / "bin/pulserver").exists() or not (base / "bin/pulserver.psd.ice").exists():
            raise ValueError("install the scanner interpreter and PSD links first")
        for suffix, target in (("", base / "bin/pulserver"), (".psd.ice", base / "bin/pulserver.psd.ice")):
            link = psd / f"pulserver{index}{suffix}"
            if (link.exists() or link.is_symlink()) and not (link.is_symlink() and link.resolve() == target.resolve()) and not replace:
                raise ValueError(f"PSD name is occupied: {link}")
    return manifest, base, selected, links, occupied, psd


def stop_service(base):
    wanted = str((base / "design.sock").resolve())
    pids = []
    for path in Path("/proc").iterdir():
        if not path.name.isdecimal():
            continue
        try:
            if path.stat().st_uid != os.getuid():
                continue
            args = (path / "cmdline").read_bytes().decode().strip("\0").split("\0")
            if not any(args[i:i + 2] == ["design", "serve"] for i in range(len(args) - 1)):
                continue
            position = args.index("--socket")
            if str(Path(args[position + 1]).resolve()) == wanted:
                pids.append(int(path.name))
        except (OSError, ValueError, IndexError, UnicodeError):
            continue
    for pid in pids:
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    for _ in range(50):
        alive = [pid for pid in pids if Path(f"/proc/{pid}").exists()]
        if not alive:
            return
        time.sleep(0.1)
    raise RuntimeError("design service did not stop; stop it before installing")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/"))
    parser.add_argument("--base-dir", default="/export/home/sdc/pulserver")
    parser.add_argument("--index", type=int, required=True)
    parser.add_argument("--plugin")
    parser.add_argument("--replace", action="store_true")
    parser.add_argument("--protocol-template", type=Path)
    args = parser.parse_args(argv)
    payload = Path(__file__).resolve().parent
    manifest, base, selected, links, occupied, psd = install_plan(
        payload, args.root, args.base_dir, args.index, args.plugin, args.replace
    )
    if sys.platform != "linux":
        raise RuntimeError("scanner installation requires Linux")
    from packaging.requirements import Requirement

    for text in manifest["requirements"]:
        requirement = Requirement(text)
        found = metadata.version(requirement.name)
        if found not in requirement.specifier:
            raise ValueError(f"needs {requirement}; installed {found}; install a compatible interpreter release")
    environment = (base / "bin/EnvPulserver").resolve()
    if Path(sys.executable).resolve() != (environment / "bin/python").resolve():
        raise ValueError("run this installer with the installed EnvPulserver interpreter")
    library = base / "recon/lib"
    env = dict(os.environ, PULSERVER_SITE_PACKAGES=str(library), PYTHONDONTWRITEBYTECODE="1")
    python = str(environment / "bin/python")
    stop_service(base)
    wheels = sorted((payload / "wheels").glob("*.whl"))
    command = str(environment / "bin/pulserver")
    subprocess.run([command, "site", "--root", str(library), "install", *map(str, wheels)], env=env, check=True)
    for source, _, _ in links:
        command_args = [command, "site", "--root", str(library), "check", "--plugin", str(source)]
        for module in manifest["imports"]:
            command_args.extend(["--import", module])
        subprocess.run(command_args, env=env, check=True)
    for kind in ("sequence", "recon"):
        if selected.get(kind):
            module, loader = ("pulserver.design", "load_sequence_plugin") if kind == "sequence" else ("pulserver.recon", "load_recon_plugin")
            code = f"from {module} import {loader}; {loader}(__import__('sys').argv[1])"
            subprocess.run([python, "-c", code, str(payload / selected[kind])], env=env, check=True)
    record = base / "plugins" / manifest["name"] / manifest["version"]
    record.mkdir(parents=True, exist_ok=True)
    for name in ("manual.pdf", "manual.md", "manifest.json", "LICENSE"):
        shutil.copyfile(payload / name, record / name)
    examples = payload / manifest["example_protocols"]
    shutil.copyfile(examples, record / "example-protocols.json")
    for source, target, _ in links:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    if args.replace:
        for link in occupied:
            if link.exists() or link.is_symlink():
                link.unlink()
    for _, target, link in links:
        temporary = link.with_suffix(link.suffix + ".new")
        if temporary.exists() or temporary.is_symlink():
            raise ValueError(f"remove stale installation link {temporary}")
        temporary.symlink_to(os.path.relpath(target, link.parent))
        temporary.replace(link)
    if psd is not None:
        for suffix, target in (("", base / "bin/pulserver"), (".psd.ice", base / "bin/pulserver.psd.ice")):
            link = psd / f"pulserver{args.index}{suffix}"
            if link.exists() or link.is_symlink():
                link.unlink()
            link.symlink_to(target)
    print(f"Installed {selected['name']} at index {args.index}; manual: {record / 'manual.pdf'}")
    helper = base / "bin/install_plugin_protocols.py"
    if helper.is_file():
        protocol_command = [python, str(helper), "--examples", str(record / "example-protocols.json"),
                            "--plugin", selected["name"], "--index", str(args.index), "--root", str(args.root)]
        if args.protocol_template:
            protocol_command.extend(["--template", str(args.protocol_template)])
        result = subprocess.run(protocol_command, check=False)
        if result.returncode:
            print("WARNING: plugin installed, but example protocol import failed; see the installed manual.")
    else:
        print("Example prescriptions saved; update the interpreter to import them into the scanner protocol library.")
    if not selected.get("recon"):
        print("No reconstruction entry installed. Configure the reconstruction required by the manual.")
    print("The next prescription starts the design service. Restart any separately managed reconstruction service.")


if __name__ == "__main__":
    main()
