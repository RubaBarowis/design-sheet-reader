"""
Re-create every 'before & after' image used in the report and the slides.

    python make_screenshots.py

Runs the demo on 5 sheets of the unseen test set, renders the SVG pattern
pieces to PNG, and screenshots the running web app (needs: pip install
playwright && playwright install chromium).
"""
import os
import re
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
SHOTS = os.path.join(ROOT, "results", "screenshots")
SHEETS = ["sheet_000", "sheet_002", "sheet_005", "sheet_009", "sheet_028"]


def main():
    os.makedirs(SHOTS, exist_ok=True)
    subprocess.run([sys.executable, "demo.py"] + [f"samples_test/{s}.jpg" for s in SHEETS] +
                   ["--out", "outputs"], cwd=ROOT, check=True)
    for s in SHEETS:
        shutil.copy(os.path.join(ROOT, "outputs", f"{s}_before_after.png"),
                    os.path.join(SHOTS, f"before_after_{s}.png"))
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        print("playwright not installed - skipping SVG render and app screenshots")
        return
    with sync_playwright() as p:
        b = p.chromium.launch()
        pg = b.new_page(viewport={"width": 520, "height": 900})
        for s in SHEETS[:2]:
            svg = open(os.path.join(ROOT, "outputs", f"{s}_pattern.svg")).read()
            svg = re.sub(r'width="[^"]+" height="[^"]+"', 'style="height:860px;width:auto"', svg, count=1)
            pg.set_content(f'<html><body style="margin:10px;background:white">{svg}</body></html>')
            pg.screenshot(path=os.path.join(SHOTS, f"pattern_piece_{s}.png"), full_page=True)
        app = subprocess.Popen([sys.executable, "app.py"], cwd=ROOT)
        try:
            time.sleep(20)
            pg = b.new_page(viewport={"width": 1500, "height": 1000})
            pg.goto("http://127.0.0.1:7860")
            pg.wait_for_timeout(4000)
            pg.set_input_files("input[type=file]", os.path.join(ROOT, "samples_test", "sheet_002.jpg"))
            pg.wait_for_timeout(6000)
            pg.screenshot(path=os.path.join(SHOTS, "app_1_before_upload.png"))
            pg.get_by_role("button", name="Read sheet").click()
            pg.wait_for_timeout(9000)
            pg.screenshot(path=os.path.join(SHOTS, "app_2_after_result.png"), full_page=True)
        finally:
            app.terminate()
        b.close()
    print("screenshots in", SHOTS)


if __name__ == "__main__":
    main()
