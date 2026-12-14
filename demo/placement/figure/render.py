"""Build a standalone HTML figure and capture a looping README animation."""

import argparse
import base64
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "renders" / "density.gif"


def render(data, assets, teaser=False):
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
        + base64.b64encode((assets / "0.glb").read_bytes()).decode()
        + '";const UR5E="data:model/gltf-binary;base64,'
        + base64.b64encode((assets / "ur5e.glb").read_bytes()).decode()
        + '";'
        + js
        + "</script>"
    )
    with sync_playwright() as pw, TemporaryDirectory() as tmp:
        browser = pw.chromium.launch(
            channel="chrome", args=["--enable-unsafe-swiftshader"]
        )
        page = browser.new_page(
            viewport={"width": 2250, "height": 740}, device_scale_factor=1
        )
        page.on("pageerror", lambda error: print(error, flush=True))
        page.goto(html.as_uri())
        page.wait_for_function("!!window.frameAt")
        if teaser:
            page.evaluate("window.makeTeaser()")
            page.locator("body").screenshot(
                path=str(OUT.with_name("SPOTS-teaser.jpg")), quality=98
            )
            return
        top = int(page.locator("main").bounding_box()["y"])
        for index in range(91):
            page.evaluate("i=>window.frameAt(i)", index)
            page.locator("body").screenshot(path=f"{tmp}/{index:03d}.png")
        browser.close()
        # The Quick Starts section already has a title above its animation.
        for path, crop in [
            (OUT, f"crop=iw:ih-{top}:0:{top},"),
            (OUT.with_name("SPOTS-teaser.gif"), ""),
        ]:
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
                    crop
                    + "split[a][b];[a]palettegen[p];[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle",
                    "-loop",
                    "0",
                    "-final_delay",
                    "200",
                    str(path),
                ],
                check=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("assets", type=Path)
    parser.add_argument("--teaser", action="store_true")
    args = parser.parse_args()
    render(args.data.resolve(), args.assets.resolve(), args.teaser)
