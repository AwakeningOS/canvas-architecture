"""Render SVG files in this experiment directory to PNG via headless Chrome."""

from __future__ import annotations

import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def render(svg: Path) -> None:
    png = svg.with_suffix(".png")
    html = svg.with_suffix(".html")
    html.write_text(
        f"""<!doctype html>
<html>
<head><meta charset="utf-8"><style>body{{margin:0;background:white;}} svg{{width:1200px;height:1200px;display:block;}}</style></head>
<body>{svg.read_text(encoding="utf-8")}</body>
</html>
""",
        encoding="utf-8",
    )
    subprocess.run(
        [
            "google-chrome",
            "--headless",
            "--no-sandbox",
            "--disable-gpu",
            f"--screenshot={png}",
            "--window-size=1200,1200",
            str(html),
        ],
        check=True,
    )


def main() -> None:
    for svg in ROOT.glob("canvases/**/*.svg"):
        render(svg)
    for svg in ROOT.glob("canvases_v2/**/*.svg"):
        render(svg)
    for svg in ROOT.glob("controls/**/*.svg"):
        render(svg)
    for svg in ROOT.glob("updates/**/*.svg"):
        render(svg)
    for svg in ROOT.glob("interventions/**/*.svg"):
        render(svg)


if __name__ == "__main__":
    main()
