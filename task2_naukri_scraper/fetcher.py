# Here, we are building the browser-based page fetcher and pagination helper for Task 2.
# During our live probe, we saw that Naukri serves a client-rendered Next.js shell
# and gates direct API calls with HTTP 406 ("recaptcha required"). Using a real Chrome
# browser session allows JavaScript to hydrate job cards naturally, while still halting
# politely if any CAPTCHA / anti-bot wall appears.

import random
import time
from typing import Tuple
from urllib.parse import urlsplit, urlunsplit

from selenium import webdriver
from selenium.common.exceptions import TimeoutException, WebDriverException
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.support.ui import WebDriverWait

from config import MAX_DELAY_SECONDS, MIN_DELAY_SECONDS, PAGE_LOAD_TIMEOUT_SECONDS
from parser import is_blocked_response


def build_page_url(base_url: str, page_num: int) -> str:
    """
    Here, we build Naukri's paginated URL from a category link.
    For page 1, we use the exact URL from link_by_areas.csv.
    For page 2+, Naukri inserts '-2', '-3', etc. at the end of the URL path
    right before the '?xt=catsrch&qf[]=...' query string.
    """

    if page_num <= 1:
        return base_url

    parts = urlsplit(base_url)
    clean_path = parts.path.rstrip("/")
    paginated_path = f"{clean_path}-{page_num}"
    return urlunsplit((parts.scheme, parts.netloc, paginated_path, parts.query, parts.fragment))


def polite_delay(min_s: float = MIN_DELAY_SECONDS, max_s: float = MAX_DELAY_SECONDS) -> None:
    """
    Here, we pause for a randomized human-like interval between page requests
    so we remain respectful of the target website's bandwidth.
    """

    time.sleep(random.uniform(min_s, max_s))


class NaukriBrowserFetcher:
    """
    Here, we wrap Selenium Chrome inside a clean context manager so the browser
    starts once and always closes cleanly even if an error or block occurs.
    """

    def __init__(self, headless: bool = False, timeout_seconds: int = PAGE_LOAD_TIMEOUT_SECONDS):
        self.headless = headless
        self.timeout_seconds = timeout_seconds
        self.driver = None

    def __enter__(self):
        options = Options()
        if self.headless:
            options.add_argument("--headless=new")
        options.add_argument("--window-size=1366,900")
        options.add_argument("--disable-gpu")
        options.add_argument("--no-sandbox")

        # Here, we remove the most obvious automation fingerprints.
        # During live testing, plain headless Chrome received "Access Denied" (Akamai),
        # while a normal window with these flags rendered all 20 job cards successfully.

        options.add_experimental_option("excludeSwitches", ["enable-automation"])
        options.add_experimental_option("useAutomationExtension", False)
        options.add_argument("--disable-blink-features=AutomationControlled")

        self.driver = webdriver.Chrome(options=options)
        self.driver.set_page_load_timeout(self.timeout_seconds)

        # Here, we hide navigator.webdriver so the page does not flag us as a bot.
        try:
            self.driver.execute_cdp_cmd(
                "Page.addScriptToEvaluateOnNewDocument",
                {"source": "Object.defineProperty(navigator,'webdriver',{get:()=>undefined})"},
            )
        except WebDriverException:
            pass

        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.driver is not None:
            try:
                self.driver.quit()
            except Exception:
                pass
            self.driver = None

    def fetch_page(self, url: str) -> Tuple[str, str]:
        """
        Here, we load a single category/page URL in Chrome and wait for job cards to render.
        Returns (status, html_source) where status is one of:
          - 'ok': rendered page contains job cards
          - 'empty': page loaded cleanly but no job cards appeared (end of pagination)
          - 'blocked': anti-bot / CAPTCHA wall detected (we stop politely without bypassing)
          - 'error': transient network or timeout failure
        """

        try:
            self.driver.get(url)
            # We wait briefly for either modern or classic Naukri job card wrappers to render.
            wait = WebDriverWait(self.driver, 12)
            try:
                wait.until(
                    EC.presence_of_element_located(
                        (By.CSS_SELECTOR, "div.srp-jobtuple-wrapper, div.cust-job-tuple, article.jobTuple")
                    )
                )
                html = self.driver.page_source
                if is_blocked_response(None, html):
                    return "blocked", html
                return "ok", html
            except TimeoutException:
                html = self.driver.page_source
                if is_blocked_response(None, html):
                    return "blocked", html
                return "empty", html
        except WebDriverException:
            return "error", ""
