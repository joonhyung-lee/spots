"""Build a standalone HTML figure and capture a looping README animation."""

import base64
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "renders" / "density.gif"


def render(data, mesh):
    html = data.with_name("density.html")
    js = subprocess.check_output(
        ["esbuild", str(HERE / "figure.js"), "--bundle", "--minify"],
        text=True,
    )
    html.write_text(
        '<!doctype html><meta charset="utf-8"><title>White Rack · Placement density</title>'
        "<main>" + (HERE / "flow.svg").read_text() + "</main>"
        "<script>const D="
        + data.read_text()
        + ';const GLB="'
        + base64.b64encode(mesh.read_bytes()).decode()
        + '";'
        + js
        + "</script>"
    )
    with sync_playwright() as pw, TemporaryDirectory() as tmp:
        browser = pw.chromium.launch(
            channel="chrome", args=["--enable-unsafe-swiftshader"]
        )
        page = browser.new_page(
            viewport={"width": 1350, "height": 520}, device_scale_factor=1.5
        )
        page.on("pageerror", lambda error: print(error, flush=True))
        page.goto(html.as_uri())
        page.wait_for_function("!!window.frameAt")
        for index, k in enumerate([60, *range(61)]):
            page.evaluate("k=>window.frameAt(k)", k)
            page.locator("main").screenshot(path=f"{tmp}/{index:03d}.png")
        browser.close()
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-framerate",
                "12",
                "-i",
                f"{tmp}/%03d.png",
                "-vf",
                "scale=1620:-2:flags=lanczos,split[a][b];[a]palettegen[p];[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle",
                "-loop",
                "0",
                "-final_delay",
                "320",
                str(OUT),
            ],
            check=True,
        )


if __name__ == "__main__":
    render(*[Path(s).resolve() for s in sys.argv[1:]])
