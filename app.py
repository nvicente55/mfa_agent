"""
Timor-Leste Budget Agent
========================
Qwen (via Groq) decides navigation steps.
Playwright drives the Budget Transparency Portal.
Streamlit shows the trace and extracted table.

Flow:
  1. Select fiscal year
  2. Keep "Budget" group selected
  3. Click MINISTRY → search/select target ministry (dynamic)
  4. Click APPCAT → appropriation category breakdown
  5. Extract numeric table
"""

from __future__ import annotations

import json
import os
import re
from typing import Callable, Optional
from urllib.parse import urljoin

import pandas as pd
import streamlit as st
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from openai import OpenAI
from playwright.sync_api import sync_playwright

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
MODEL = "qwen/qwen3.8-27b"
DEFAULT_SEED = (
    "https://www.budgettransparency.gov.tl/"
    "publicTransparency/transparencyNavigation?isInflow=false&lang=en"
)
DEFAULT_TARGET = "Ministry of Foreign Affairs and Cooperation"
DEFAULT_YEAR = "2026"
DEFAULT_VIEW = "APPCAT"  # appropriation category
MAX_STEPS = 14

client: Optional[OpenAI] = None


def get_llm_client() -> OpenAI:
    global client
    if not GROQ_API_KEY:
        raise RuntimeError(
            "Groq API key is not configured. Set GROQ_API_KEY "
            "(get a key at https://console.groq.com/keys)."
        )
    if client is None:
        client = OpenAI(
            api_key=GROQ_API_KEY,
            base_url="https://api.groq.com/openai/v1",
        )
    return client

st.set_page_config(page_title="Timor-Leste Budget Agent", layout="wide")


# ---------------------------------------------------------------------------
# LLM helper
# ---------------------------------------------------------------------------
def ask_llm(prompt: str, max_tokens: int = 800) -> dict:
    try:
        resp = get_llm_client().chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            max_tokens=max_tokens,
            response_format={"type": "json_object"},
        )
        return json.loads(resp.choices[0].message.content)
    except Exception as exc:
        msg = str(exc).lower()
        if "401" in msg or "invalid_api_key" in msg:
            raise RuntimeError(
                "Groq 401 Unauthorized — check GROQ_API_KEY "
                "(https://console.groq.com/keys)."
            ) from exc
        if "429" in msg or "rate_limit" in msg:
            raise RuntimeError(
                "Groq rate limit (429). Wait or check limits at "
                "https://console.groq.com/."
            ) from exc
        if "404" in msg or ("model" in msg and "not found" in msg):
            raise RuntimeError(
                f"Model '{MODEL}' not available on this Groq account."
            ) from exc
        raise


# ---------------------------------------------------------------------------
# Browser
# ---------------------------------------------------------------------------
class Browser:
    def __init__(self) -> None:
        self._pw = sync_playwright().start()
        self._browser = self._pw.chromium.launch(headless=True)
        self.page = self._browser.new_page()
        self.page.set_default_timeout(20_000)

    def goto(self, url: str, wait: float = 3.5) -> None:
        try:
            self.page.goto(url, wait_until="load", timeout=25_000)
        except Exception:
            pass
        self.page.wait_for_timeout(int(wait * 1000))

    def html(self) -> str:
        return self.page.content()

    def text_excerpt(self, limit: int = 4500) -> str:
        soup = BeautifulSoup(self.html(), "lxml")
        return soup.get_text(" ", strip=True)[:limit]

    def click_text(self, pattern: str) -> bool:
        try:
            self.page.get_by_text(re.compile(pattern, re.I), exact=False).first.click(
                timeout=6_000
            )
            self.page.wait_for_timeout(3_500)
            return True
        except Exception:
            return False

    # -- fiscal year --------------------------------------------------------
    def list_fiscal_years(self) -> list[tuple[str, str]]:
        try:
            sel = self.page.locator("#fiscalYear, select[name='fiscalYearId']").first
            if not sel.count():
                return []
            result = []
            for opt in sel.locator("option").all():
                label = (opt.inner_text() or "").strip()
                value = opt.get_attribute("value")
                if label and value is not None:
                    result.append((label, value))
            return result
        except Exception:
            return []

    def current_fiscal_year(self) -> Optional[str]:
        try:
            sel = self.page.locator("#fiscalYear, select[name='fiscalYearId']").first
            if not sel.count():
                return None
            return sel.locator("option:checked").inner_text().strip()
        except Exception:
            return None

    def select_fiscal_year(self, year_text: Optional[str] = None) -> Optional[str]:
        try:
            sel = self.page.locator("#fiscalYear, select[name='fiscalYearId']").first
            if not sel.count():
                return None
            options = self.list_fiscal_years()
            if not options:
                return None

            year_str = (str(year_text).strip() if year_text else "") or ""
            chosen_label: Optional[str] = None
            chosen_value: Optional[str] = None

            if year_str:
                for label, value in options:
                    if label == year_str:
                        chosen_label, chosen_value = label, value
                        break
                if chosen_value is None:
                    for label, value in options:
                        if year_str in label:
                            chosen_label, chosen_value = label, value
                            break
                if chosen_value is None and year_str.isdigit():
                    for label, value in options:
                        if year_str in re.findall(r"\d{4}", label):
                            chosen_label, chosen_value = label, value
                            break

            if chosen_value is None:
                chosen_label, chosen_value = options[-1]

            if self.current_fiscal_year() == chosen_label:
                return chosen_label

            sel.select_option(value=chosen_value)
            self.page.evaluate(
                """(val) => {
                    const el = document.getElementById('fiscalYear')
                        || document.querySelector("select[name='fiscalYearId']");
                    if (!el) return;
                    el.value = val;
                    el.dispatchEvent(new Event('change', { bubbles: true }));
                    el.dispatchEvent(new Event('input',  { bubbles: true }));
                    if (window.jQuery) {
                        window.jQuery(el).val(val).trigger('change');
                    }
                }""",
                chosen_value,
            )
            self.page.wait_for_timeout(3_000)
            return chosen_label
        except Exception:
            return None

    def ensure_fiscal_year(
        self,
        preferred: Optional[str] = None,
        log: Optional[Callable[[str], None]] = None,
    ) -> Optional[str]:
        years = self.list_fiscal_years()
        if not years:
            if log:
                log("No fiscal-year dropdown found.")
            return None

        labels = [y[0] for y in years]
        if log:
            shown = ", ".join(labels[-8:])
            log(f"Available years: {shown}" + (" …" if len(labels) > 8 else ""))

        try_order: list[str] = []
        if preferred:
            try_order.append(str(preferred).strip())
        for label, _ in reversed(years):
            if label not in try_order:
                try_order.append(label)

        for candidate in try_order[:6]:
            chosen = self.select_fiscal_year(candidate)
            if log:
                log(f"Selected fiscal year: **{chosen or candidate}**")
            self.page.wait_for_timeout(1_500)
            if not self.page_says_no_info(self.html()):
                return chosen
            if log:
                log(f"Year {chosen or candidate} has no data — trying next.")
        return self.current_fiscal_year()

    # -- group / concept buttons --------------------------------------------
    def ensure_budget_group(self) -> bool:
        try:
            radio = self.page.locator("#groupNav368, input[value='368']")
            if radio.count():
                radio.first.check(timeout=3_000)
                self.page.wait_for_timeout(1_500)
                return True
        except Exception:
            pass
        return False

    def click_concept(self, name: str) -> bool:
        """
        Click a navigation concept button: MINISTRY, APPCAT, PROGRAM, etc.
        Matches input[value=...] or id conceptSubmit*.
        """
        name_up = name.strip().upper()
        # Common portal values
        aliases = {
            "MINISTRY": ["MINISTRY"],
            "APPCAT": ["APPCAT", "APP CAT", "APPROPRIATION"],
            "PROGRAM": ["PROGRAM"],
            "FUND SOURCE": ["FUND SOURCE", "FUND"],
            "DISTRICT": ["DISTRICT"],
            "DIRECTORATE": ["DIRECTORATE"],
            "FISCAL PERIOD": ["Fiscal Period", "FISCAL PERIOD"],
        }
        values = aliases.get(name_up, [name_up, name])

        for val in values:
            try:
                loc = self.page.locator(
                    f"input.black_button[value='{val}'], "
                    f"input[value='{val}']"
                )
                if loc.count():
                    loc.first.click(timeout=5_000)
                    self.page.wait_for_timeout(3_500)
                    return True
            except Exception:
                continue
        # regex fallback
        pattern = "|".join(re.escape(v) for v in values)
        return self.click_text(pattern)

    def click_ministry_button(self) -> bool:
        return self.click_concept("MINISTRY")

    def click_appcat_button(self) -> bool:
        return self.click_concept("APPCAT")

    def click_fund_source_button(self) -> bool:
        return self.click_concept("FUND SOURCE")

    def click_detail_view(self, view: str) -> bool:
        """Open a post-ministry detail view: APPCAT, FUND SOURCE, or none."""
        v = (view or "").strip().upper()
        if v in ("APPCAT", "APPROPRIATION", "APP CAT", "CATEGORY", "CATEGORIES"):
            return self.click_appcat_button()
        if v in ("FUND SOURCE", "FUND", "FUNDSOURCE", "SOURCE"):
            return self.click_fund_source_button()
        return False

    # -- dynamic ministry search & select -----------------------------------
    def list_ministry_options(self) -> list[tuple[str, str]]:
        """
        Return [(input_id, label), ...] for all ministry-level button_as_link inputs.
        """
        soup = BeautifulSoup(self.html(), "lxml")
        out: list[tuple[str, str]] = []
        for inp in soup.select(
            "input.button_as_link, input[id^=elementSubmit]"
        ):
            val = (inp.get("value") or "").strip()
            iid = (inp.get("id") or "").strip()
            if val:
                out.append((iid, val))
        return out

    def find_ministry_matches(self, query: str) -> list[tuple[str, str, float]]:
        """
        Score ministry labels against a free-text query.
        Returns [(id, label, score)] sorted best-first.
        """
        q = re.sub(r"\s+", " ", (query or "").strip().lower())
        if not q:
            return []

        tokens = [t for t in re.split(r"[^a-z0-9]+", q) if len(t) > 1]
        # common aliases
        alias_map = {
            "mfa": "foreign affairs",
            "mne": "foreign affairs",
            "foreign": "foreign affairs cooperation",
            "health": "health",
            "education": "education",
            "finance": "finance",
            "defence": "defence defense",
            "defense": "defence defense",
            "agriculture": "agriculture",
            "infrastructure": "infrastructure",
            "justice": "justice",
            "interior": "interior",
            "petroleum": "petroleum mineral",
        }
        expanded = set(tokens)
        for t in tokens:
            if t in alias_map:
                expanded.update(alias_map[t].split())

        scored: list[tuple[str, str, float]] = []
        for iid, label in self.list_ministry_options():
            low = label.lower()
            score = 0.0
            if q in low:
                score += 10.0
            for t in expanded:
                if t in low:
                    score += 2.0
            # prefer exact-ish starts
            if low.startswith(q):
                score += 3.0
            if score > 0:
                scored.append((iid, label, score))

        scored.sort(key=lambda x: (-x[2], x[1]))
        return scored

    def click_ministry_by_query(self, query: str, log: Optional[Callable[[str], None]] = None) -> Optional[str]:
        """
        Find and click the best matching ministry for `query`.
        Returns the clicked label, or None.
        """
        matches = self.find_ministry_matches(query)
        if not matches:
            if log:
                log(f"No ministry matched query: **{query}**")
            # last resort: try clicking text directly
            if self.click_text(re.escape(query) if query else r"Foreign Affairs"):
                return query
            return None

        best_id, best_label, best_score = matches[0]
        if log:
            top = ", ".join(f"{lab} ({sc:.0f})" for _, lab, sc in matches[:5])
            log(f"Ministry matches: {top}")
            log(f"Selecting: **{best_label}**")

        # Prefer clicking by id, then by value attribute
        try:
            if best_id:
                loc = self.page.locator(f"#{best_id}")
                if loc.count():
                    loc.first.click(timeout=5_000)
                    self.page.wait_for_timeout(3_500)
                    return best_label
        except Exception:
            pass

        try:
            loc = self.page.locator(
                f"input.button_as_link[value=\"{best_label}\"], "
                f"input[value=\"{best_label}\"]"
            )
            if loc.count():
                loc.first.click(timeout=5_000)
                self.page.wait_for_timeout(3_500)
                return best_label
        except Exception:
            pass

        if self.click_text(re.escape(best_label)):
            return best_label
        return None

    def click_mfa(self) -> bool:
        return self.click_ministry_by_query(
            "Ministry of Foreign Affairs and Cooperation"
        ) is not None

    # -- page state ---------------------------------------------------------
    def page_says_no_info(self, html: Optional[str] = None) -> bool:
        low = (html or self.html()).lower()
        return any(
            phrase in low
            for phrase in (
                "information is not available",
                "informação não disponível",
                "informacao nao disponivel",
            )
        )

    def current_column_title(self) -> str:
        """Read the columnTitle hidden field (MINISTRY, APPCAT, …)."""
        try:
            val = self.page.locator("#columnTitle").get_attribute("value")
            return (val or "").strip()
        except Exception:
            return ""

    def ministry_buttons(self) -> list[str]:
        return [f"{iid}|{lab}" for iid, lab in self.list_ministry_options()]

    def close(self) -> None:
        try:
            self._browser.close()
        finally:
            self._pw.stop()


# ---------------------------------------------------------------------------
# Table extraction
# ---------------------------------------------------------------------------
def parse_tables(html: str) -> list[pd.DataFrame]:
    from io import StringIO

    soup = BeautifulSoup(html, "lxml")

    bucket: dict[int, dict[str, str]] = {}
    for inp in soup.select("input[name^='exportationData']"):
        name = inp.get("name") or ""
        m = re.match(r"exportationData\[(\d+)\]\.(\w+)", name)
        if not m:
            continue
        idx, field = int(m.group(1)), m.group(2)
        bucket.setdefault(idx, {})[field] = inp.get("value") or ""

    if bucket:
        records = [bucket[i] for i in sorted(bucket)]
        df = pd.DataFrame(records)
        preferred = [
            "description",
            "original",
            "transfersIn",
            "transfersOut",
            "commitments",
            "obligations",
            "actual",
            "freeBalance",
            "execution",
        ]
        cols = [c for c in preferred if c in df.columns] + [
            c for c in df.columns if c not in preferred
        ]
        df = df[cols]
        for c in (
            "original",
            "transfersIn",
            "transfersOut",
            "commitments",
            "obligations",
            "actual",
            "freeBalance",
            "execution",
        ):
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors="coerce")
        if "execution" in df.columns:
            df["execution_pct"] = (df["execution"] * 100).round(1)
        return [df]

    try:
        frames = pd.read_html(StringIO(html))
        if frames:
            return frames
    except Exception:
        pass

    rows = soup.select("[role='row']")
    data = []
    for row in rows:
        cells = [c.get_text(" ", strip=True) for c in row.select("[role='cell']")]
        if cells:
            data.append(cells)
    if not data:
        return []
    headers = [h.get_text(strip=True) for h in soup.select("[role='columnheader']")]
    df = pd.DataFrame(data)
    if len(headers) == len(df.columns):
        df.columns = headers
    return [df]


def pick_budget_table(tables: list[pd.DataFrame]) -> Optional[pd.DataFrame]:
    if not tables:
        return None
    best_idx, best_score = 0, -1
    for i, t in enumerate(tables):
        score = t.select_dtypes(include="number").shape[1]
        if score == 0:
            for col in t.columns:
                sample = t[col].astype(str).str.replace(r"[\$,]", "", regex=True)
                if sample.str.match(r"^-?\d+(\.\d+)?$").any():
                    score += 1
        if score > best_score:
            best_score, best_idx = score, i
    if best_score <= 0:
        return None
    return tables[best_idx]


def has_numeric_budget(df: Optional[pd.DataFrame]) -> bool:
    if df is None or df.empty:
        return False
    # already-numeric columns from exportationData
    num_cols = df.select_dtypes(include="number").shape[1]
    if num_cols >= 2:
        return True
    for col in df.columns:
        cleaned = df[col].astype(str).str.replace(r"[\$,\s]", "", regex=True)
        if cleaned.str.match(r"^-?\d+(\.\d+)?$").sum() >= 2:
            return True
    return False


def looks_like_detail_view(
    df: pd.DataFrame,
    page_text: str,
    column_title: str,
    expected: str,
) -> bool:
    """Heuristic: detail view (APPCAT / FUND SOURCE) vs long ministry list."""
    title = (column_title or "").upper()
    exp = (expected or "").strip().upper()
    low = page_text.lower()

    if exp in ("APPCAT", "APPROPRIATION", "CATEGORY", "CATEGORIES"):
        if "APPCAT" in title or "APP" in title:
            return True
        if "appcat" in low or "appropriation" in low:
            return True
    if exp in ("FUND SOURCE", "FUND", "FUNDSOURCE", "SOURCE"):
        if "FUND" in title or "SOURCE" in title:
            return True
        if "fund source" in low or "fundsource" in low:
            return True

    # ministry list usually has many rows with "Ministry of …"
    if "description" in df.columns:
        labels = df["description"].astype(str)
        ministry_like = labels.str.contains(
            r"Ministry|Secretariat|Commission", case=False, na=False
        ).sum()
        if ministry_like >= 8 and len(df) >= 15:
            return False  # still on ministry list
    return True


# ---------------------------------------------------------------------------
# Agent loop
# ---------------------------------------------------------------------------
def run_agent(
    seed_url: str,
    target: str = DEFAULT_TARGET,
    preferred_year: Optional[str] = DEFAULT_YEAR,
    detail_view: str = DEFAULT_VIEW,
    log: Optional[Callable[[str], None]] = None,
    max_steps: int = MAX_STEPS,
) -> tuple[Optional[pd.DataFrame], str]:
    def _log(msg: str) -> None:
        if log:
            log(msg)

    detail = (detail_view or "APPCAT").strip().upper()
    # Normalize aliases
    if detail in ("APPROPRIATION", "APP CAT", "CATEGORY", "CATEGORIES"):
        detail = "APPCAT"
    elif detail in ("FUND", "FUNDSOURCE", "SOURCE"):
        detail = "FUND SOURCE"
    want_detail = detail in ("APPCAT", "FUND SOURCE")

    browser = Browser()
    ministry_selected = False
    detail_opened = False

    try:
        if "budgettransparency.gov.tl" in seed_url and "transparencyNavigation" not in seed_url:
            seed_url = DEFAULT_SEED

        browser.goto(seed_url, wait=4)

        # ---- Bootstrap ----------------------------------------------------
        _log("**Bootstrap** · selecting fiscal year")
        year = browser.ensure_fiscal_year(preferred_year, log=_log)
        if year:
            _log(f"**Bootstrap** · fiscal year locked to **{year}**")
        else:
            _log("**Bootstrap** · could not lock fiscal year; using page default")

        browser.ensure_budget_group()
        _log("**Bootstrap** · opening MINISTRY list")
        browser.click_ministry_button()

        # ---- Decision loop ------------------------------------------------
        for step in range(1, max_steps + 1):
            html = browser.html()
            text = browser.text_excerpt()
            no_info = browser.page_says_no_info(html)
            ministries = browser.ministry_buttons()
            available_years = [y[0] for y in browser.list_fiscal_years()]
            current_year = browser.current_fiscal_year()
            column_title = browser.current_column_title()
            matches = browser.find_ministry_matches(target)

            tables = parse_tables(html)
            df = pick_budget_table(tables)

            # Extract when we have numbers AND (detail view if requested, else ministry)
            if df is not None and has_numeric_budget(df) and not no_info:
                if want_detail:
                    if detail_opened or looks_like_detail_view(df, text, column_title, detail):
                        if looks_like_detail_view(df, text, column_title, detail) or detail_opened:
                            df = df.copy()
                            df["source_url"] = browser.page.url
                            df["ministry_query"] = target
                            df["view"] = column_title or detail
                            _log(
                                f"**Step {step}** · {detail} table found → extract ({len(df)} rows)"
                            )
                            return df, browser.page.url
                else:
                    page_low = text.lower()
                    if ministry_selected or any(
                        k in page_low for k in target.lower().split()[:2]
                    ) or step > 4:
                        df = df.copy()
                        df["source_url"] = browser.page.url
                        df["ministry_query"] = target
                        df["view"] = column_title or "MINISTRY"
                        _log(f"**Step {step}** · numeric table found → extract")
                        return df, browser.page.url

            # Deterministic path before asking LLM
            if not ministry_selected and matches:
                _log(f"**Step {step}** · selecting ministry for query **{target}**")
                chosen = browser.click_ministry_by_query(target, log=_log)
                if chosen:
                    ministry_selected = True
                    _log(f"Ministry selected: **{chosen}**")
                    if want_detail:
                        _log(f"Opening **{detail}**")
                        if browser.click_detail_view(detail):
                            detail_opened = True
                    continue

            if ministry_selected and want_detail and not detail_opened:
                _log(f"**Step {step}** · opening **{detail}**")
                if browser.click_detail_view(detail):
                    detail_opened = True
                continue

            # Ask the model
            detail_goal = {
                "APPCAT": "Then open APPCAT and extract the appropriation category budget table.",
                "FUND SOURCE": "Then open FUND SOURCE and extract the fund source budget table.",
            }.get(detail, "Extract the ministry budget table.")

            decision = ask_llm(
                f"""
You are a browser agent for the Timor-Leste Budget Transparency Portal
(https://www.budgettransparency.gov.tl).

Current URL: {browser.page.url}
Page text excerpt: {text[:2500]}
"Information is not available": {no_info}
Current fiscal year: {current_year or "unknown"}
Available fiscal years: {", ".join(available_years[-10:]) if available_years else "unknown"}
Preferred year: {preferred_year or "latest"}
Column title (current view): {column_title or "unknown"}
Target ministry query: {target}
Ministry already selected: {ministry_selected}
Detail view requested: {detail}
Detail view already opened: {detail_opened}

Top ministry matches for query:
{chr(10).join(f"- {lab} (score {sc:.0f}, id={iid})" for iid, lab, sc in matches[:8]) or "(none)"}

All ministry buttons (id|label) sample:
{chr(10).join(ministries[:40]) or "(none yet)"}

Goal:
1) Select the ministry that best matches "{target}".
2) {detail_goal}

Actions:
- select_year
- click_ministry  (open the MINISTRY list)
- click_ministry_match  (click the best match for the target query)
- click_detail  (open {detail} after ministry is selected)
- click_regex
- extract
- stop

Reply JSON only:
{{"action":"select_year"|"click_ministry"|"click_ministry_match"|"click_detail"|"click_regex"|"extract"|"stop",
  "regex":"<text regex or null>",
  "year":"<e.g. 2026 or null>",
  "why":"short reason"}}
"""
            )

            action = decision.get("action", "stop")
            _log(f"**Step {step}** · {decision.get('why', '')} · `{action}`")

            if action == "select_year":
                y = decision.get("year") or preferred_year
                chosen = browser.ensure_fiscal_year(y, log=_log)
                if chosen:
                    _log(f"Fiscal year now **{chosen}**")
                browser.ensure_budget_group()
                ministry_selected = False
                detail_opened = False
                continue

            if action == "click_ministry":
                browser.click_ministry_button()
                ministry_selected = False
                detail_opened = False
                continue

            if action == "click_ministry_match":
                chosen = browser.click_ministry_by_query(target, log=_log)
                if chosen:
                    ministry_selected = True
                    if want_detail:
                        if browser.click_detail_view(detail):
                            detail_opened = True
                continue

            if action == "click_detail":
                if browser.click_detail_view(detail):
                    detail_opened = True
                continue

            if action == "extract":
                tables = parse_tables(html)
                df = pick_budget_table(tables)
                if df is not None and has_numeric_budget(df) and not no_info:
                    if (
                        not want_detail
                        or detail_opened
                        or looks_like_detail_view(df, text, column_title, detail)
                    ):
                        df = df.copy()
                        df["source_url"] = browser.page.url
                        df["ministry_query"] = target
                        df["view"] = column_title or (detail if want_detail else "MINISTRY")
                        return df, browser.page.url
                browser.ensure_fiscal_year(preferred_year, log=_log)
                browser.ensure_budget_group()
                browser.click_ministry_button()
                browser.click_ministry_by_query(target, log=_log)
                ministry_selected = True
                if want_detail:
                    if browser.click_detail_view(detail):
                        detail_opened = True
                continue

            if action == "click_regex" and decision.get("regex"):
                browser.click_text(decision["regex"])
                continue

            # Export shortcut
            soup = BeautifulSoup(html, "lxml")
            export_hrefs = [
                a["href"]
                for a in soup.find_all("a", href=True)
                if any(k in a["href"].lower() for k in ("export", "xml", "xls"))
            ]
            if export_hrefs:
                browser.goto(urljoin(browser.page.url, export_hrefs[0]), wait=2)
                tables = parse_tables(browser.html())
                df = pick_budget_table(tables)
                if df is not None and has_numeric_budget(df):
                    df = df.copy()
                    df["source_url"] = browser.page.url
                    df["ministry_query"] = target
                    return df, browser.page.url

            if action == "stop":
                break

            # Fallback sequence
            if no_info or step <= 2:
                browser.ensure_fiscal_year(preferred_year, log=_log)
                browser.ensure_budget_group()
                browser.click_ministry_button()
                ministry_selected = False
                detail_opened = False
            elif not ministry_selected:
                browser.click_ministry_by_query(target, log=_log)
                ministry_selected = True
            elif want_detail and not detail_opened:
                browser.click_detail_view(detail)
                detail_opened = True
            else:
                browser.click_text(r"APPCAT|FUND SOURCE|Foreign|Estrangeiros|MINISTRY|Budget")

        return None, browser.page.url
    finally:
        browser.close()


# ---------------------------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------------------------
st.title("🇹🇱 Timor-Leste Budget Agent")
st.caption(
    "Dynamic ministry search · APPCAT / FUND SOURCE detail views · Qwen + Playwright"
)

with st.sidebar:
    st.header("Settings")
    seed_url = st.text_input("Portal seed URL", DEFAULT_SEED)
    target = st.text_input(
        "Ministry to find (search)",
        DEFAULT_TARGET,
        help="Free text: e.g. 'Foreign Affairs', 'Health', 'MFA', 'Finance'",
    )
    year = st.text_input("Preferred fiscal year", DEFAULT_YEAR)
    detail_view = st.selectbox(
        "Detail view after ministry",
        options=["APPCAT", "FUND SOURCE", "MINISTRY"],
        index=0,
        help=(
            "APPCAT = appropriation categories · "
            "FUND SOURCE = fund source breakdown · "
            "MINISTRY = stop at ministry summary"
        ),
    )
    run = st.button("Run agent", type="primary")
    if not GROQ_API_KEY:
        st.error(
            "Set GROQ_API_KEY in .env "
            "(get a key at https://console.groq.com/keys)"
        )

st.subheader("Agent trace")
trace_box = st.empty()

if run and GROQ_API_KEY:
    lines: list[str] = []

    def write(msg: str) -> None:
        lines.append(msg)
        trace_box.markdown("\n\n".join(lines))

    try:
        with st.spinner("Qwen is driving Playwright…"):
            result_df, final_url = run_agent(
                seed_url=seed_url,
                target=target,
                preferred_year=year or None,
                detail_view=detail_view,
                log=write,
                max_steps=MAX_STEPS,
            )
    except RuntimeError as err:
        st.error(str(err))
        st.stop()

    if result_df is not None:
        st.success(f"Extracted from {final_url}")
        st.caption(
            f"Query: **{target}** · View: **{result_df['view'].iloc[0] if 'view' in result_df.columns else detail_view}**"
        )
        st.dataframe(result_df, use_container_width=True)
        csv_bytes = result_df.to_csv(index=False).encode("utf-8")
        safe_name = re.sub(r"[^\w\-]+", "_", target)[:40]
        st.download_button(
            "Download CSV",
            csv_bytes,
            f"{safe_name}_{detail_view.lower()}_budget.csv",
            "text/csv",
        )
    else:
        st.warning(
            "No table captured. Select a fiscal year, open MINISTRY, "
            "pick the matching ministry, then APPCAT for appropriation categories. "
            "Check the trace or try another year / ministry name."
        )
