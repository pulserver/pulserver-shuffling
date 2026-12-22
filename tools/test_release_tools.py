"""Packaging invariants that do not require a scanner or numerical packages."""

import importlib.util
import json
import tempfile
from pathlib import Path


def module(name):
    file = Path(__file__).with_name(name + ".py")
    spec = importlib.util.spec_from_file_location(name, file)
    imported = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(imported)
    return imported


installer = module("install_plugin")
builder = module("plugin_release")


def fixture(directory):
    payload = directory / "payload"
    payload.mkdir()
    file = payload / "plugins/sequence/demo.py"
    file.parent.mkdir(parents=True)
    file.write_text("class Example: pass\n")
    manifest = {
        "schema": 1, "name": "demo", "version": "0.0.1", "imports": [],
        "plugins": [{"name": "demo", "sequence": "plugins/sequence/demo.py"}],
        "files": {"plugins/sequence/demo.py": builder.sha256(file)},
    }
    (payload / "manifest.json").write_text(json.dumps(manifest))
    root = directory / "scanner"
    base = root / "export/home/sdc/pulserver"
    (base / "bin").mkdir(parents=True)
    (base / "bin/pulserver").touch()
    (base / "bin/pulserver.psd.ice").touch()
    psd = root / "srv/nfs/psd/usr/psd"
    psd.mkdir(parents=True)
    (psd / "pulserver").touch()
    return payload, root, base


def test_corrupt_payload_is_refused():
    with tempfile.TemporaryDirectory() as temporary:
        payload, _, _ = fixture(Path(temporary))
        (payload / "plugins/sequence/demo.py").write_text("changed")
        try:
            installer.verify(payload)
        except ValueError as error:
            assert "checksum mismatch" in str(error)
        else:
            raise AssertionError("corrupt payload accepted")


def test_reserved_index_is_refused():
    with tempfile.TemporaryDirectory() as temporary:
        payload, root, _ = fixture(Path(temporary))
        try:
            installer.install_plan(payload, root, "/export/home/sdc/pulserver", 49, "demo")
        except ValueError as error:
            assert "reserved" in str(error)
        else:
            raise AssertionError("reserved index accepted")


def test_occupied_reconstruction_is_refused_for_sequence_only_install():
    with tempfile.TemporaryDirectory() as temporary:
        payload, root, base = fixture(Path(temporary))
        (base / "recon").mkdir()
        (base / "recon/recon50.py").write_text("another plugin")
        try:
            installer.install_plan(payload, root, "/export/home/sdc/pulserver", 50, "demo")
        except ValueError as error:
            assert "occupied" in str(error)
        else:
            raise AssertionError("occupied reconstruction accepted")
        assert (base / "recon/recon50.py").read_text() == "another plugin"


def test_clear_index_yields_matching_sequence_and_psd_plan():
    with tempfile.TemporaryDirectory() as temporary:
        payload, root, base = fixture(Path(temporary))
        _, planned_base, selected, links, _, psd = installer.install_plan(
            payload, root, "/export/home/sdc/pulserver", 50, "demo"
        )
        assert planned_base == base
        assert selected["name"] == "demo"
        assert links[0][2] == base / "sequences/sequence50.py"
        assert psd == root / "srv/nfs/psd/usr/psd"
        assert not (base / "sequences").exists()


def test_payload_paths_cannot_escape_repository():
    with tempfile.TemporaryDirectory() as temporary:
        directory = Path(temporary)
        (directory / "repo").mkdir()
        (directory / "outside.py").touch()
        try:
            builder.source_path(directory / "repo", "../outside.py")
        except ValueError:
            pass
        else:
            raise AssertionError("escaping path accepted")


if __name__ == "__main__":
    tests = [value for name, value in list(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
    print(f"{len(tests)} release-tool checks passed")
