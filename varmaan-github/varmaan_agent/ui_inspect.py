"""Headless UI/UX inspector (Playwright Chromium with honest static HTML/CSS fallback)."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

_VIEWPORT_META_RE = re.compile(r'<meta[^>]+name=["\']viewport["\']', re.I)
_LOREM_RE = re.compile(r"\blorem\s+ipsum\b", re.I)
_OLD_TW_RE = re.compile(r"tailwindcss@2(?:\.\d+)*", re.I)
_SLOP_GRAD_RE = re.compile(r"(from-indigo-\d+.*?(?:via-purple-\d+|to-purple-\d+|to-pink-\d+)|#6366f1.*#a855f7|#8b5cf6.*#ec4899)", re.I | re.S)
_IMG_TAG_RE = re.compile(r"<img\b[^>]*>", re.I)
_BUTTON_EMPTY_RE = re.compile(r"<button\b([^>]*)>\s*(?:<svg\b.*?</svg>)?\s*</button>", re.I | re.S)
_STYLE_FONT_RE = re.compile(r"font-family\s*:\s*([^;}{]+)", re.I)
_TRANSITION_RE = re.compile(r"\b(?:transition|@keyframes|animation|animate-|hover:|motion\.)", re.I)
_DEAD_IMG_HOST_RE = re.compile(r"https?://(?:source\.unsplash\.com|via\.placeholder\.com|placehold\.it)\b", re.I)
_INVALID_FONT_TOKENS = {
    "var",
    "inherit",
    "initial",
    "unset",
    "revert",
    "auto",
    "sans-serif",
    "serif",
    "monospace",
    "system-ui",
    "ui-sans-serif",
    "ui-serif",
    "ui-monospace",
    "-apple-system",
    "blinkmacsystemfont",
    "cursive",
    "fantasy",
}


def _check_html_completeness(html_text: str) -> tuple[bool, bool, bool, bool]:
    """Return (has_body_open, has_body_close, has_html_close, is_truncated)."""
    lower = (html_text or "").lower()
    has_body_open = bool(re.search(r"<body\b", lower))
    has_body_close = "</body>" in lower
    has_html_close = "</html>" in lower
    is_truncated = (not has_body_open) or (not has_body_close) or (not has_html_close)
    return has_body_open, has_body_close, has_html_close, is_truncated


def _clean_font_name(raw_font: str) -> str:
    first = (raw_font or "").strip().split(",")[0].strip(" '\"")
    if not first or first.lower().startswith("var(") or first.lower() in _INVALID_FONT_TOKENS:
        return ""
    return first


@dataclass
class UIInspectionReport:
    mode: str  # "playwright" or "static_fallback"
    target: str
    passed: bool
    score: int  # 0..100
    issues: list[str] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    screenshots: list[str] = field(default_factory=list)

    def to_observation(self) -> str:
        lines = [
            f"UI_INSPECT mode={self.mode} score={self.score}/100 passed={self.passed} target={self.target}",
        ]
        if self.metrics:
            lines.append("METRICS: " + json.dumps(self.metrics, ensure_ascii=False))
        if self.screenshots:
            lines.append("SCREENSHOTS: " + ", ".join(self.screenshots))
        if self.issues:
            lines.append("ISSUES:")
            for item in self.issues[:20]:
                lines.append(f"- {item}")
        else:
            lines.append("ISSUES: none detected")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _static_audit_html(html_text: str, target_label: str) -> UIInspectionReport:
    """Fast deterministic HTML/CSS audit when Playwright Chromium is not installed."""
    issues: list[str] = []
    score = 100
    lower = html_text.lower()

    has_body_open, has_body_close, has_html_close, is_truncated = _check_html_completeness(html_text)
    if not has_body_open:
        issues.append("HTML is truncated before <body>; page renders blank.")
        score = 0
    elif not has_body_close or not has_html_close:
        issues.append("HTML is truncated (missing closing </body> or </html>).")
        score -= 45

    if "<!doctype html" not in lower:
        issues.append("Missing <!doctype html> declaration.")
        score -= 6
    if not _VIEWPORT_META_RE.search(html_text):
        issues.append("Missing <meta name='viewport' content='width=device-width, initial-scale=1.0'> for mobile responsiveness.")
        score -= 12
    h1_count = len(re.findall(r"<h1\b", lower))
    if h1_count == 0:
        issues.append("Missing semantic <h1> heading.")
        score -= 8
    elif h1_count > 1:
        issues.append(f"Multiple <h1> elements ({h1_count}); keep one primary <h1> per page.")
        score -= 4
    landmarks = [tag for tag in ("header", "main", "nav", "footer") if f"<{tag}" in lower]
    if "main" not in landmarks:
        issues.append("Missing semantic <main> landmark.")
        score -= 6
    if _LOREM_RE.search(html_text):
        issues.append("Contains placeholder 'Lorem ipsum' copy; replace with realistic domain content.")
        score -= 15
    if _OLD_TW_RE.search(html_text):
        issues.append("Uses legacy Tailwind v2 CDN; upgrade to Tailwind v4 or modern CSS custom properties.")
        score -= 12
    if _SLOP_GRAD_RE.search(html_text):
        issues.append("Detected cliché indigo-purple-pink gradient soup; commit to a focused single-accent palette.")
        score -= 8

    imgs = _IMG_TAG_RE.findall(html_text)
    missing_alt = sum(1 for tag in imgs if not re.search(r'\balt\s*=\s*["\'][^"\']*["\']', tag, re.I))
    if missing_alt:
        issues.append(f"{missing_alt} <img> tag(s) missing alt attribute.")
        score -= min(12, missing_alt * 4)
    dead_img_hosts = len(_DEAD_IMG_HOST_RE.findall(" ".join(imgs)))
    if dead_img_hosts:
        issues.append(f"{dead_img_hosts} image(s) reference dead/deprecated host (e.g. source.unsplash.com); use inline SVG or CSS gradients.")
        score -= min(16, dead_img_hosts * 8)

    unlabeled_btns = 0
    for m in _BUTTON_EMPTY_RE.finditer(html_text):
        attrs = m.group(1)
        if not re.search(r"\b(aria-label|title)\s*=", attrs, re.I):
            unlabeled_btns += 1
    if unlabeled_btns:
        issues.append(f"{unlabeled_btns} icon-only <button> element(s) missing aria-label.")
        score -= min(10, unlabeled_btns * 5)

    has_media_or_resp = bool(re.search(r"@media|\b(?:sm:|md:|lg:|xl:|clamp\(|grid-template-columns\s*:\s*repeat\(auto-)", html_text))
    if not has_media_or_resp:
        issues.append("No responsive breakpoints (@media / sm:/md:/lg: / clamp / auto-fit grid) found.")
        score -= 10

    has_motion = bool(_TRANSITION_RE.search(html_text))
    if not has_motion:
        issues.append("No hover/transition/motion styling found; add subtle micro-interactions.")
        score -= 5

    fonts_found = sorted({c for f in _STYLE_FONT_RE.findall(html_text) if (c := _clean_font_name(f))})
    has_focus = "focus-visible" in lower or ":focus" in lower
    if not has_focus:
        issues.append("No visible :focus / :focus-visible styling detected.")
        score -= 4

    has_tokens = ("@theme" in html_text) or ("--" in html_text and ":root" in lower)
    if not has_tokens:
        issues.append("No CSS custom properties (:root tokens) or Tailwind v4 @theme tokens detected.")
        score -= 5

    score = 0 if not has_body_open else max(0, min(100, score))
    metrics = {
        "has_body": has_body_open,
        "has_closing_html": has_html_close,
        "truncated": is_truncated,
        "h1_count": h1_count,
        "landmarks": landmarks,
        "img_count": len(imgs),
        "missing_alt": missing_alt,
        "dead_img_hosts": dead_img_hosts,
        "unlabeled_buttons": unlabeled_btns,
        "responsive_rules": has_media_or_resp,
        "has_motion": has_motion,
        "has_design_tokens": has_tokens,
        "fonts_detected": fonts_found[:6],
        "playwright_available": False,
    }
    return UIInspectionReport(
        mode="static_fallback",
        target=target_label,
        passed=(
            score >= 80
            and not is_truncated
            and not any("Lorem ipsum" in i or "viewport" in i for i in issues)
        ),
        score=score,
        issues=issues,
        metrics=metrics,
    )


_PW_DOM_AUDIT_JS = r"""
() => {
  const parseRgb = (s) => {
    const m = String(s || '').match(/rgba?\((\d+),\s*(\d+),\s*(\d+)(?:,\s*([0-9.]+))?\)/);
    if (!m) return null;
    return [Number(m[1]), Number(m[2]), Number(m[3]), m[4] === undefined ? 1 : Number(m[4])];
  };
  const lum = (rgb) => {
    const c = rgb.slice(0, 3).map((v) => {
      const s = v / 255;
      return s <= 0.03928 ? s / 12.92 : Math.pow((s + 0.055) / 1.055, 2.4);
    });
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
  };
  const ratio = (a, b) => {
    const l1 = lum(a), l2 = lum(b);
    return (Math.max(l1, l2) + 0.05) / (Math.min(l1, l2) + 0.05);
  };
  const effBg = (el) => {
    let cur = el;
    while (cur && cur.nodeType === 1) {
      const bg = parseRgb(getComputedStyle(cur).backgroundColor);
      if (bg && bg[3] > 0.85) return bg;
      cur = cur.parentElement;
    }
    return [255, 255, 255, 1];
  };

  const overflowX = document.documentElement.scrollWidth > window.innerWidth + 1;
  const h1Count = document.querySelectorAll('h1').length;
  const hasMain = Boolean(document.querySelector('main'));
  const imgs = Array.from(document.querySelectorAll('img'));
  const brokenImgs = imgs.filter((i) => !i.complete || i.naturalWidth === 0).length;
  const deadImgHosts = imgs.filter((i) => /https?:\/\/(?:source\.unsplash\.com|via\.placeholder\.com|placehold\.it)\b/i.test(i.getAttribute('src') || '')).length;
  const missingAlt = imgs.filter((i) => !i.hasAttribute('alt')).length;
  const unlabeledBtns = Array.from(document.querySelectorAll('button')).filter((b) => {
    const txt = (b.innerText || '').trim();
    const aria = (b.getAttribute('aria-label') || b.getAttribute('title') || '').trim();
    return !txt && !aria;
  }).length;

  const invalidFonts = new Set(['var','inherit','initial','unset','revert','auto','sans-serif','serif','monospace','system-ui','ui-sans-serif','ui-serif','ui-monospace','-apple-system','blinkmacsystemfont','cursive','fantasy']);
  const fonts = new Set();
  let lowContrast = 0;
  let checkedText = 0;
  let transitions = 0;
  for (const el of Array.from(document.querySelectorAll('h1,h2,h3,p,a,button,li,span,label')).slice(0, 220)) {
    const st = getComputedStyle(el);
    if (st.display === 'none' || st.visibility === 'hidden' || Number(st.opacity) === 0) continue;
    const hasDur = st.transitionDuration && st.transitionDuration.split(',').some((d) => parseFloat(d) > 0);
    if (hasDur) transitions++;
    const rect = el.getBoundingClientRect();
    if (rect.width < 2 || rect.height < 2) continue;
    const raw = (el.textContent || '').trim();
    if (!raw || el.children.length > 0) continue;
    const f0 = st.fontFamily.split(',')[0].replace(/['"]/g, '').trim();
    if (f0 && !f0.toLowerCase().startsWith('var(') && !invalidFonts.has(f0.toLowerCase())) {
      fonts.add(f0);
    }
    const fg = parseRgb(st.color);
    const bg = effBg(el);
    if (fg && bg) {
      checkedText++;
      const cr = ratio(fg, bg);
      const fs = parseFloat(st.fontSize) || 16;
      const minCr = fs >= 24 ? 3.0 : 4.5;
      if (cr < minCr) lowContrast++;
    }
  }
  const bodyText = (document.body && document.body.innerText) ? document.body.innerText.trim() : '';
  const hasLorem = /\blorem\s+ipsum\b/i.test(bodyText);
  return {
    overflowX,
    scrollWidth: document.documentElement.scrollWidth,
    innerWidth: window.innerWidth,
    h1Count,
    hasMain,
    visibleChars: bodyText.length,
    imgCount: imgs.length,
    brokenImgs,
    deadImgHosts,
    missingAlt,
    unlabeledBtns,
    fonts: Array.from(fonts).slice(0, 6),
    checkedText,
    lowContrast,
    transitions,
    hasLorem,
  };
}
"""


def inspect_ui_target(
    target: str | Path,
    screenshot_dir: str | Path | None = None,
    stem: str = "ui",
) -> UIInspectionReport:
    """Inspect a local HTML file or HTTP(S) URL with Playwright Chromium (or honest static fallback)."""
    raw = str(target).strip()
    is_url = raw.startswith(("http://", "https://"))
    file_path: Path | None = None
    url = raw
    if not is_url:
        file_path = Path(raw).resolve()
        if not file_path.is_file():
            return UIInspectionReport(
                mode="static_fallback",
                target=raw,
                passed=False,
                score=0,
                issues=[f"HTML target not found: {raw}"],
            )
        url = file_path.as_uri()

    try:
        from playwright.sync_api import sync_playwright  # type: ignore

        pw_ok = True
    except ImportError:
        pw_ok = False

    file_html_text = ""
    has_body_open, has_body_close, has_html_close, is_truncated = True, True, True, False
    if file_path is not None:
        file_html_text = file_path.read_text(encoding="utf-8", errors="replace")
        has_body_open, has_body_close, has_html_close, is_truncated = _check_html_completeness(file_html_text)

    if not pw_ok:
        if file_path is not None:
            return _static_audit_html(file_html_text, str(file_path))
        return UIInspectionReport(
            mode="static_fallback",
            target=raw,
            passed=False,
            score=0,
            issues=["Playwright is not installed; pass a local HTML file path for static audit or install playwright + chromium."],
            metrics={"playwright_available": False},
        )

    issues: list[str] = []
    score = 100
    screenshots: list[str] = []
    console_errors: list[str] = []
    page_errors: list[str] = []
    failed_requests: list[str] = []
    desktop_metrics: dict[str, Any] = {}
    mobile_metrics: dict[str, Any] = {}

    ss_dir = Path(screenshot_dir) if screenshot_dir else None
    if ss_dir is not None:
        ss_dir.mkdir(parents=True, exist_ok=True)

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            try:
                for vp_name, vp_size in (("desktop", {"width": 1440, "height": 900}), ("mobile", {"width": 390, "height": 844})):
                    ctx = browser.new_context(viewport=vp_size)
                    page = ctx.new_page()
                    if vp_name == "desktop":
                        page.on("console", lambda m: console_errors.append(m.text[:160]) if m.type == "error" else None)
                        page.on("pageerror", lambda err: page_errors.append(str(err)[:160]))
                        page.on("requestfailed", lambda req: failed_requests.append(f"{req.url[:90]} ({req.failure})"))
                    page.goto(url, wait_until="load", timeout=15000)
                    page.wait_for_timeout(350)
                    m = page.evaluate(_PW_DOM_AUDIT_JS)
                    if vp_name == "desktop":
                        desktop_metrics = m
                    else:
                        mobile_metrics = m
                    if ss_dir is not None:
                        out_png = ss_dir / f"{stem}_{vp_name}.png"
                        page.screenshot(path=str(out_png), full_page=(vp_name == "desktop"))
                        screenshots.append(str(out_png))
                    ctx.close()
            finally:
                browser.close()
    except Exception as exc:
        if file_path is not None:
            fallback = _static_audit_html(file_path.read_text(encoding="utf-8", errors="replace"), str(file_path))
            fallback.metrics["playwright_error"] = str(exc).splitlines()[0][:160]
            return fallback
        return UIInspectionReport(
            mode="static_fallback",
            target=raw,
            passed=False,
            score=0,
            issues=[f"Playwright failed to launch Chromium ({str(exc).splitlines()[0][:140]}). Run `playwright install chromium`."],
            metrics={"playwright_available": False},
        )

    if console_errors:
        issues.append(f"{len(console_errors)} console error(s): {console_errors[0]}")
        score -= min(25, len(console_errors) * 10)
    if page_errors:
        issues.append(f"{len(page_errors)} uncaught JS exception(s): {page_errors[0]}")
        score -= min(25, len(page_errors) * 12)
    if desktop_metrics.get("overflowX"):
        issues.append(f"Desktop horizontal overflow ({desktop_metrics['scrollWidth']}px > {desktop_metrics['innerWidth']}px).")
        score -= 15
    if mobile_metrics.get("overflowX"):
        issues.append(f"Mobile 390px horizontal overflow ({mobile_metrics['scrollWidth']}px > {mobile_metrics['innerWidth']}px).")
        score -= 18
    if desktop_metrics.get("brokenImgs", 0) > 0:
        issues.append(f"{desktop_metrics['brokenImgs']} broken image(s) (naturalWidth == 0).")
        score -= min(16, desktop_metrics["brokenImgs"] * 8)
    if desktop_metrics.get("deadImgHosts", 0) > 0:
        issues.append(f"{desktop_metrics['deadImgHosts']} image(s) reference dead/deprecated host (e.g. source.unsplash.com); use inline SVG or CSS gradients.")
        score -= min(12, desktop_metrics["deadImgHosts"] * 6)
    if desktop_metrics.get("missingAlt", 0) > 0:
        issues.append(f"{desktop_metrics['missingAlt']} image(s) missing alt text.")
        score -= min(10, desktop_metrics["missingAlt"] * 4)
    if desktop_metrics.get("unlabeledBtns", 0) > 0:
        issues.append(f"{desktop_metrics['unlabeledBtns']} unlabeled icon button(s).")
        score -= min(10, desktop_metrics["unlabeledBtns"] * 5)
    if desktop_metrics.get("lowContrast", 0) > 0:
        issues.append(f"{desktop_metrics['lowContrast']} text node(s) failed WCAG AA contrast check.")
        score -= min(18, desktop_metrics["lowContrast"] * 3)
    if desktop_metrics.get("h1Count", 0) == 0:
        issues.append("Missing semantic <h1> heading.")
        score -= 8
    if not desktop_metrics.get("hasMain"):
        issues.append("Missing semantic <main> landmark.")
        score -= 6
    if desktop_metrics.get("hasLorem"):
        issues.append("Contains placeholder 'Lorem ipsum' copy.")
        score -= 15
    if desktop_metrics.get("transitions", 0) == 0:
        issues.append("No active CSS transitions detected; add purposeful hover/interaction polish.")
        score -= 4

    visible_chars = int(desktop_metrics.get("visibleChars", 0))
    empty_body = (file_path is not None and not has_body_open) or visible_chars < 40
    if empty_body:
        issues.insert(0, f"Blank or near-empty rendered page (visible_chars={visible_chars}, has_body={has_body_open}).")
        score = 0
    elif file_path is not None and is_truncated:
        issues.insert(0, "HTML is truncated (missing closing </body> or </html>).")
        score = min(40, score - 40)

    score = max(0, min(100, score))
    metrics = {
        "desktop": desktop_metrics,
        "mobile_overflow_x": bool(mobile_metrics.get("overflowX")),
        "console_errors": len(console_errors),
        "page_errors": len(page_errors),
        "failed_requests": len(failed_requests),
        "playwright_available": True,
        "has_body": has_body_open,
        "has_closing_html": has_html_close,
        "truncated": bool(file_path is not None and is_truncated),
        "visible_chars": visible_chars,
    }
    return UIInspectionReport(
        mode="playwright",
        target=raw,
        passed=(
            score >= 82
            and not console_errors
            and not page_errors
            and not mobile_metrics.get("overflowX")
            and not empty_body
            and not (file_path is not None and is_truncated)
        ),
        score=score,
        issues=issues,
        metrics=metrics,
        screenshots=screenshots,
    )
