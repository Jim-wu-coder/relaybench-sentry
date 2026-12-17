"""Headless Playwright visual & runtime verification for the static docs/ Web Explorer."""

from __future__ import annotations

import functools
import http.server
import pathlib
import socketserver
import threading
import time

from playwright.sync_api import sync_playwright

PROJ = pathlib.Path(__file__).resolve().parents[1]
DOCS = PROJ / "docs"


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:
        return


def main() -> int:
    handler = functools.partial(_QuietHandler, directory=str(DOCS))
    with socketserver.TCPServer(("127.0.0.1", 0), handler) as httpd:
        port = httpd.server_address[1]
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{port}/index.html"
            console_errors: list[str] = []
            page_errors: list[str] = []
            failed_reqs: list[str] = []

            with sync_playwright() as p:
                browser = p.chromium.launch(headless=True)
                page = browser.new_page(viewport={"width": 1920, "height": 1080})
                page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
                page.on("pageerror", lambda exc: page_errors.append(str(exc)))
                page.on("requestfailed", lambda req: failed_reqs.append(f"{req.url}: {req.failure}"))

                page.goto(url, wait_until="networkidle")
                page.wait_for_selector(".gen-card", timeout=10000)
                page.wait_for_selector("#waterfall .span-row", timeout=10000)

                # Switch through v1, v2, v3 and step through playback
                for gen in ("v1", "v2", "v3"):
                    page.click(f'.gen-btn[data-gen="{gen}"]')
                    page.wait_for_timeout(150)

                page.click('.gen-btn[data-gen="v2"]')
                page.click("#btn-next")
                page.wait_for_timeout(150)
                page.screenshot(path="/tmp/rb-check-explorer.png", full_page=False)

                # Switch to Honest Trial Ledger tab & verify rows rendered
                page.click('.tab-btn[data-tab="ledger"]')
                page.wait_for_selector("#ledger-table tbody tr", timeout=5000)
                row_count = page.locator("#ledger-table tbody tr").count()
                page.wait_for_timeout(150)
                page.screenshot(path="/tmp/rb-check-ledger.png", full_page=False)

                cards = page.locator(".gen-card").count()
                spans = page.locator("#waterfall .span-row").count()
                print(f"WEB_VERIFY_OK cards={cards} ledger_rows={row_count} spans_v2={spans} console_err={len(console_errors)} page_err={len(page_errors)} req_fail={len(failed_reqs)}")
                if console_errors or page_errors or failed_reqs or cards < 3 or row_count < 36:
                    print("ERRORS:", console_errors, page_errors, failed_reqs)
                    browser.close()
                    return 1
                browser.close()
        finally:
            httpd.shutdown()
            time.sleep(0.1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
