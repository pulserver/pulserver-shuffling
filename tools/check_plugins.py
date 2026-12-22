"""Load every declared entry and save its default protocol listing."""

import json
import subprocess
from pathlib import Path

from pulserver.design import load_sequence_plugin
from pulserver.recon import load_recon_plugin

from build_examples import resolve_examples


root = Path.cwd()
config = json.loads((root / "plugin-release.json").read_text())
destination = root / "build/protocols"
destination.mkdir(parents=True, exist_ok=True)
for entry in config["plugins"]:
    if entry.get("sequence"):
        path = root / entry["sequence"]
        load_sequence_plugin(path)
        result = subprocess.run(
            ["pulserver", "design", "list", "--plugins", str(path.parent), "--plugin", path.stem],
            check=True, capture_output=True, text=True,
        )
        (destination / f"{entry['name']}.txt").write_text(result.stdout)
    if entry.get("recon"):
        load_recon_plugin(root / entry["recon"])
print(f"Loaded {len(config['plugins'])} plugin entries")
examples = resolve_examples(root, config, load_sequence_plugin)
(root / "build/examples.json").write_text(json.dumps(examples, indent=2) + "\n", encoding="utf-8")
print(f"Validated {len(examples['examples'])} example prescriptions")
