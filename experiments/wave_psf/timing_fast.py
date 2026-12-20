"""Explore acquisition-only timings for other oversampling ratios, at fixed hardware limits."""

import json
from pathlib import Path

from timing_sweep import check

if __name__ == "__main__":
    out = Path("results")
    out.mkdir(exist_ok=True)
    records = []
    for nz, width in [(256, 0), (176, 0), (176, 32)]:
        for kind, rz, ns, esp, amp, cycles in [
            ("f", 5, 420, 0.00432, 0.022, 2),
            ("m", 8, 1200, 0.0084, 0.027, 5),
        ]:
            row = check(
                kind,
                nz,
                rz,
                width,
                ns / 256,
                esp,
                250000.0,
                amp,
                cycles,
                "nonselective",
            )
            records.append(row)
            if "error" in row:
                records.append(
                    check(
                        kind,
                        nz,
                        rz,
                        width,
                        ns / 256,
                        None,
                        250000.0,
                        amp,
                        cycles,
                        "nonselective",
                    )
                )
            (out / "timing_fast.json").write_text(json.dumps(records, indent=2))
