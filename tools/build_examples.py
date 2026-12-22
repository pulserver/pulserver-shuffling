"""Resolve portable example prescriptions against the plugin's current listing."""

import json
import re
from pathlib import Path


def resolve_examples(root, config, loader):
    entries = {entry["name"]: entry for entry in config["plugins"]}
    examples = []
    for path in sorted((root / "examples/protocols").glob("*.json")):
        source = json.loads(path.read_text(encoding="utf-8"))
        if source.get("schema") != 1 or not re.fullmatch(r"[a-z][a-z0-9_-]*", source["name"]):
            raise ValueError(f"invalid example schema or name in {path}")
        if source["sequence_type"] not in {"spin_echo", "gradient_echo"}:
            raise ValueError(f"invalid example sequence type in {path}")
        if source["plugin"] not in entries:
            raise ValueError(f"unknown example plugin in {path}")
        options = source.get("options", {})
        plugin = loader(root / entries[source["plugin"]]["sequence"], options)
        if set(options) - set(plugin.options):
            raise ValueError(f"unknown example options in {path}")
        listing = {str(key): entry for key, entry in plugin.listing().items()}
        wire = {key: entry.value for key, entry in listing.items()
                if entry.editable and entry.mode.value != "off"}
        for key, value in source.get("parameters", {}).items():
            if key not in wire:
                raise ValueError(f"example parameter {key} is not editable in {path}")
            entry = listing[key]
            if isinstance(value, (float, int)):
                if value not in entry.options and not entry.range_min <= value <= entry.range_max:
                    raise ValueError(f"example parameter {key} is outside its range in {path}")
            else:
                entry.coerce(str(value))
            wire[key] = value
        mode = str(listing["imaging_mode"].value)
        if mode not in {"2d", "3d"}:
            raise ValueError(f"unsupported example imaging mode {mode}")
        examples.append({"schema": 1, "package": config["name"],
                         "name": source["name"], "title": source["title"],
                         "description": source["description"], "plugin": source["plugin"],
                         "sequence_type": source["sequence_type"], "imaging_mode": mode,
                         "options": options, "wire": wire,
                         "units": {key: listing[key].unit for key in wire}})
    covered = {example["plugin"] for example in examples}
    required = {name for name, entry in entries.items() if entry.get("sequence")}
    if covered != required:
        raise ValueError("each sequence plugin needs at least one example prescription")
    return {"schema": 1, "examples": examples}
