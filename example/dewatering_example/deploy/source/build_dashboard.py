#!/usr/bin/env python3
"""Assemble dashboard.html from dashboard_template.html + fonts/ + dashboard_data.json.

dashboard_template.html holds the actual UI (CSS/JS) with three placeholder tokens:
  __PLEX_SANS_B64__, __PLEX_MONO400_B64__, __PLEX_MONO500_B64__, __DASHBOARD_DATA_JSON__
This script base64-encodes the font files and substitutes all four placeholders to
produce the single self-contained dashboard.html that gets published as the Artifact.

Run this after editing dashboard_template.html or after re-running
export_dashboard_data.py (which regenerates dashboard_data.json).
"""

import base64
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    template = (HERE / "dashboard_template.html").read_text(encoding="utf-8")

    sans_b64 = base64.b64encode((HERE / "fonts" / "plex-sans.woff2").read_bytes()).decode("ascii")
    mono400_b64 = base64.b64encode((HERE / "fonts" / "plex-mono-400.woff2").read_bytes()).decode("ascii")
    mono500_b64 = base64.b64encode((HERE / "fonts" / "plex-mono-500.woff2").read_bytes()).decode("ascii")

    data = json.loads((HERE / "dashboard_data.json").read_text(encoding="utf-8"))
    data_json = json.dumps(data, separators=(",", ":"))

    out = template
    out = out.replace("__PLEX_SANS_B64__", sans_b64)
    out = out.replace("__PLEX_MONO400_B64__", mono400_b64)
    out = out.replace("__PLEX_MONO500_B64__", mono500_b64)
    out = out.replace("__DASHBOARD_DATA_JSON__", data_json)

    out_path = HERE / "dashboard.html"
    out_path.write_text(out, encoding="utf-8")
    print(f"Wrote {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()