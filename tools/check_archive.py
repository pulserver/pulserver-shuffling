"""Check release payload and exercise non-installing shell operations on Linux."""

import hashlib
import io
import json
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

from pypdf import PdfReader


def check(file):
    header, payload = file.read_bytes().split(b"__PAYLOAD_BELOW__\n", 1)
    digest = hashlib.sha256(payload).hexdigest()
    if digest.encode() not in header:
        raise ValueError("archive payload checksum differs from its header")
    with tarfile.open(fileobj=io.BytesIO(payload), mode="r:gz") as archive:
        manifest = json.load(archive.extractfile("manifest.json"))
        manual = PdfReader(io.BytesIO(archive.extractfile("manual.pdf").read()))
        text = "\n".join(page.extract_text() for page in manual.pages)
        assert 1 <= len(manual.pages) <= 6, "manual must remain a short booklet"
        assert f"{manifest['name']}-{manifest['version']}.run" in text
        assert f"Release {manifest['version']}" in text
        assert "{{" not in text, "unresolved release field in PDF"
        for plugin in manifest["plugins"]:
            assert plugin["name"] in text, f"manual omits {plugin['name']}"
        examples = json.load(archive.extractfile(manifest["example_protocols"]))
        assert {entry["name"] for entry in manifest["plugins"] if entry.get("sequence")} <= {entry["plugin"] for entry in examples["examples"]}
        for name, expected in manifest["files"].items():
            if hashlib.sha256(archive.extractfile(name).read()).hexdigest() != expected:
                raise ValueError(f"archive checksum mismatch: {name}")
    if sys.platform == "linux":
        subprocess.run(["bash", "-n"], input=header, check=True)
        subprocess.run(["bash", str(file), "--help"], check=True)
        with tempfile.TemporaryDirectory() as directory:
            extracted = Path(directory) / "payload"
            subprocess.run(["bash", str(file), "--extract", str(extracted)], check=True)
            assert (extracted / "manual.pdf").is_file()
            assert json.loads((extracted / "manifest.json").read_text()) == manifest
            root = Path(directory) / "scanner"
            base = root / "export/home/sdc/pulserver"
            (base / "bin").mkdir(parents=True)
            (base / "bin/EnvPulserver").symlink_to(sys.prefix, target_is_directory=True)
            (base / "bin/pulserver").touch()
            (base / "bin/pulserver.psd.ice").touch()
            (base / "bin/install_plugin_protocols.py").write_text(
                "import argparse,json\nfrom pathlib import Path\n"
                "p=argparse.ArgumentParser()\n"
                "p.add_argument('--examples');p.add_argument('--plugin');p.add_argument('--index');p.add_argument('--root')\n"
                "a=p.parse_args()\n"
                "assert any(x['plugin']==a.plugin for x in json.loads(Path(a.examples).read_text())['examples'])\n"
                "Path(a.root,'native-protocol-check.json').write_text(json.dumps(vars(a)))\n"
            )
            psd = root / "srv/nfs/psd/usr/psd"
            psd.mkdir(parents=True)
            (psd / "pulserver").touch()
            plugin = manifest["plugins"][0]
            command = ["bash", str(file.resolve()), "--root", str(root), "--index", "50", "--plugin", plugin["name"]]
            subprocess.run(command, check=True)
            assert json.loads((root / "native-protocol-check.json").read_text())["index"] == "50"
            installed_examples = base / "plugins" / manifest["name"] / manifest["version"] / "example-protocols.json"
            assert installed_examples.is_file()
            if plugin.get("sequence"):
                assert (base / "sequences/sequence50.py").is_symlink()
                assert (psd / "pulserver50").is_symlink()
            if plugin.get("recon"):
                assert (base / "recon/recon50.py").is_symlink()
            sentinel = base / "recon/recon50.py"
            if sentinel.is_symlink():
                sentinel.unlink()
            sentinel.parent.mkdir(exist_ok=True)
            sentinel.write_text("occupied by another reconstruction")
            refused = subprocess.run(command, capture_output=True, text=True)
            assert refused.returncode != 0 and "occupied" in refused.stderr
            assert sentinel.read_text() == "occupied by another reconstruction"
            subprocess.run([*command, "--replace"], check=True)
            assert sentinel.is_symlink() if plugin.get("recon") else not sentinel.exists()
    print(f"Validated {file.name}")


if __name__ == "__main__":
    check(Path(sys.argv[1]))
