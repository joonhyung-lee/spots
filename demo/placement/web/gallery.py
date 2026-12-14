"""Exercise all twelve browser simulations and capture the README previews."""

import base64
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from playwright.sync_api import sync_playwright

OUT = Path(__file__).resolve().parents[1] / "gallery"
FRAMES = [
    *range(11),
    *range(12, 30, 2),
    31,
    34,
    38,
    42,
    47,
    53,
    61,
    70,
    82,
    95,
    110,
    130,
    150,
    175,
    200,
]


def capture(page, index):
    if index:
        page.locator("#gallery button").nth(index).click()
    page.wait_for_function("!document.querySelector('#run').disabled")
    page.check("#arm")
    page.click("#run")
    page.wait_for_function("!document.querySelector('#run').disabled")
    status = page.locator("#gallery button[aria-pressed=true] span").inner_text()
    assert page.locator("#action").inner_text() == "Pause", status
    assert page.locator("#scores button").count() == 8
    assert page.locator("#ticks span").all_text_contents() == [
        "0",
        "0.25",
        "0.50",
        "0.75",
        "1",
    ]
    # Exercise the complete arm timeline before recording the close-up drop.
    for frame, phase in [
        (80, "Grasp"),
        (250, "Carry"),
        (400, "Release"),
        (480, "Retract"),
    ]:
        page.locator("#time").fill(str(frame))
        assert page.locator("#phase").inner_text().startswith(phase)
    page.locator("#scores button").first.click()
    assert page.locator("#scores button:visible").count() == 1
    page.locator("#time").fill("240")
    assert " N" in page.locator("#phase").inner_text()
    page.click("#grip")
    assert page.locator("#grip").inner_text() == "Full view"
    page.click("#grip")
    page.locator("#scores button").first.click()
    page.uncheck("#arm")
    assert page.locator("#time").input_value() == "200"
    with TemporaryDirectory() as tmp:
        for number, frame in enumerate(FRAMES):
            pixel_data = page.evaluate(
                """k => {
                const slider = document.getElementById("time");
                slider.value = k;
                slider.dispatchEvent(new Event("input"));
                return document.querySelector("canvas").toDataURL().split(",")[1];
            }""",
                frame,
            )
            Path(tmp, f"{number:03d}.png").write_bytes(base64.b64decode(pixel_data))
        assert (
            Path(tmp, "000.png").read_bytes()
            != Path(tmp, f"{len(FRAMES) - 1:03d}.png").read_bytes()
        )
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-framerate",
                "14",
                "-i",
                f"{tmp}/%03d.png",
                "-vf",
                "scale=384:312:flags=lanczos,split[a][b];[a]palettegen=max_colors=164[p];[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle",
                "-loop",
                "0",
                "-final_delay",
                "105",
                str(OUT / f"{index}.gif"),
            ],
            check=True,
        )
        if index == 0:
            (OUT / "white-rack.png").write_bytes(
                Path(tmp, f"{len(FRAMES) - 1:03d}.png").read_bytes()
            )
    print(status, flush=True)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            channel="chrome", args=["--enable-unsafe-swiftshader"]
        )
        page = browser.new_page()
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(sys.argv[1])
        page.add_style_tag(content="#stage{width:480px;height:390px;min-height:0}")
        page.wait_for_function("!document.querySelector('#run').disabled")
        assert page.locator("#gallery button").count() == 12
        for i in range(12):
            capture(page, i)
            assert not errors, errors
        browser.close()
