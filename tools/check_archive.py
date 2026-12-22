"""Check release payload and exercise non-installing shell operations on Linux."""

import hashlib
import io
import json
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path


def check(file):
    header, payload = file.read_bytes().split(b"__PAYLOAD_BELOW__\n", 1)
    digest = hashlib.sha256(payload).hexdigest()
    if digest.encode() not in header:
        raise ValueError("archive payload checksum differs from its header")
    with tarfile.open(fileobj=io.BytesIO(payload), mode="r:gz") as archive:
        manifest = json.load(archive.extractfile("manifest.json"))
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
    print(f"Validated {file.name}")


if __name__ == "__main__":
    check(Path(sys.argv[1]))
