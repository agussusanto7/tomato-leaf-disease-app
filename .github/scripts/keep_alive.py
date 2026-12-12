"""Keep the Streamlit Community Cloud app awake.

Opens the app in a headless Chromium (a real browser session, unlike a plain
HTTP ping that only hits the Streamlit Cloud shell), clicks the wake-up button
if the app is hibernating, and waits until the app title is rendered. The title
only appears after ``get_model_bundle()`` has run, so a successful run also
means the model is loaded and cached for the next visitor.
"""

from __future__ import annotations

import os
import re
import sys
import time

from playwright.sync_api import Page, sync_playwright

APP_URL = os.environ.get("APP_URL", "https://tomato-leaf-disease-app.streamlit.app/")
READY_SELECTOR = os.environ.get("READY_SELECTOR", "h1:has-text('Klasifikasi Penyakit Daun Tomat')")
TIMEOUT_S = int(os.environ.get("WAKE_TIMEOUT_SECONDS", "600"))
WAKE_BUTTON = re.compile(r"get this app back up", re.IGNORECASE)
POLL_S = 5
CLICK_COOLDOWN_S = 60
STAY_AFTER_READY_S = 15
SCREENSHOT_PATH = "keep-alive-screenshot.png"


def _app_is_ready(page: Page) -> bool:
    # The app itself is rendered inside an iframe of the Streamlit Cloud shell.
    for frame in page.frames:
        try:
            if frame.locator(READY_SELECTOR).first.is_visible():
                return True
        except Exception:
            continue  # Frames can detach while the app (re)loads; retry on next poll.
    return False


def _click_wake_button(page: Page) -> bool:
    for frame in page.frames:
        try:
            button = frame.get_by_role("button", name=WAKE_BUTTON).first
            if button.is_visible():
                button.click()
                return True
        except Exception:
            continue
    return False


def _wake_and_wait(page: Page) -> bool:
    print(f"Membuka {APP_URL}")
    page.goto(APP_URL, wait_until="domcontentloaded", timeout=120_000)

    start = time.monotonic()
    last_click = None
    while time.monotonic() - start < TIMEOUT_S:
        if _app_is_ready(page):
            elapsed = time.monotonic() - start
            status = "dibangunkan dari tidur" if last_click is not None else "sudah aktif"
            print(f"OK: app {status}, model termuat ({elapsed:.0f} detik).")
            # Keep the session open briefly so it registers as real traffic.
            page.wait_for_timeout(STAY_AFTER_READY_S * 1000)
            return True

        if last_click is None or time.monotonic() - last_click > CLICK_COOLDOWN_S:
            if _click_wake_button(page):
                last_click = time.monotonic()
                print("App sedang tidur -> tombol wake-up diklik, menunggu app booting...")

        page.wait_for_timeout(POLL_S * 1000)

    print(f"GAGAL: app belum siap setelah {TIMEOUT_S} detik.", file=sys.stderr)
    return False


def main() -> int:
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1280, "height": 900})
        try:
            ok = _wake_and_wait(page)
        except Exception as exc:
            print(f"GAGAL: {exc}", file=sys.stderr)
            ok = False
        if not ok:
            try:
                page.screenshot(path=SCREENSHOT_PATH, full_page=True)
                print(f"Screenshot disimpan ke {SCREENSHOT_PATH}")
            except Exception:
                pass
        browser.close()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
