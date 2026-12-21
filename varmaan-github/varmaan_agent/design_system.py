"""Conditional Tailwind v4 / UI-UX design-system grounding (injected only for frontend/UI tasks)."""

from __future__ import annotations

import re

_UI_KEYWORDS_RE = re.compile(
    r"\b("
    r"html|css|tailwind|tailwindcss|react|tsx|jsx|vite|nextjs|next\.js|svelte|vue|"
    r"website|webpage|web app|webapp|landing page|homepage|portfolio|dashboard|"
    r"ui|ux|frontend|front-end|navbar|sidebar|hero section|pricing|modal|form ui|"
    r"responsive|animation|framer-motion|shadcn|design system|dark mode|light mode|"
    r"canvas|chart ui|card layout|footer|layout|typography|button|navigation"
    r")\b",
    re.I,
)

UI_DESIGN_ARCHETYPES: tuple[dict[str, str], ...] = (
    {
        "name": "Crisp Dark Product SaaS",
        "best_for": "developer tools, AI products, CLI/API landing pages",
        "palette": "canvas #09090b, surface #111114, border rgba(255,255,255,0.08), text #f4f4f5, muted #a1a1aa, single accent (e.g. #10b981 or #f97316)",
        "fonts": "Space Grotesk or Geist/Plus Jakarta Sans + JetBrains Mono for metrics/code",
        "layout": "tight headline with product screenshot/interactive demo directly below, modular bento feature grid, generous vertical rhythm (py-20/24)",
    },
    {
        "name": "Bright Fintech / Layered Light",
        "best_for": "payments, analytics SaaS, B2B platforms, documentation hubs",
        "palette": "canvas #fafaf9, surface #ffffff, subtle border #e7e5e4, ink #18181b, muted #57534e, crisp cobalt/teal accent (#0284c7 or #0f766e)",
        "fonts": "Plus Jakarta Sans or DM Sans + IBM Plex Mono",
        "layout": "clean split hero, layered elevated cards with crisp hairlines, interactive toggles/pricing, subtle soft-tint depth (no heavy neon)",
    },
    {
        "name": "Warm Editorial Studio",
        "best_for": "portfolios, agencies, blogs, restaurants, books, fashion/lifestyle brands",
        "palette": "warm paper #f7f4ee, surface #fffdf9, ink #1c1917, muted #57534e, terracotta/olive/espresso accent (#9a3412 or #3f6212)",
        "fonts": "Newsreader/Playfair Display/Instrument Serif for display + Inter/Source Sans 3 for body",
        "layout": "asymmetrical magazine grid, large editorial display type, rule-line dividers, generous whitespace, calm print-like hierarchy",
    },
    {
        "name": "Production App Shell / Dashboard",
        "best_for": "admin panels, CRM, trackers, job boards, internal tools",
        "palette": "neutral slate/zinc surfaces with clear elevation steps, semantic status colors only for states (emerald ok, amber warn, rose error)",
        "fonts": "DM Sans or Public Sans + tabular-nums (`font-variant-numeric: tabular-nums`) on all KPIs/tables",
        "layout": "collapsible sidebar (desktop) + drawer/tab bar (mobile), top action header, compact KPI strip, real sortable/filterable table or interactive view",
    },
    {
        "name": "High-Contrast Swiss / Brutalist Utility",
        "best_for": "creative showcases, music/events, streetwear, brutalist tools",
        "palette": "pure #ffffff or #0a0a0a with stark 1px/2px solid borders, zero blurry shadows, one punchy signal color (#ef4444, #eab308, or #2563eb)",
        "fonts": "Syne or Archivo/Space Grotesk display + Space Mono metadata",
        "layout": "exposed grid lines, oversized uppercase display type, crisp rectangular blocks, bold hover inversions",
    },
)

DESIGN_SYSTEM_PROMPT_BLOCK = """<UI_UX_CRAFT>
Pick ONE distinct visual archetype that genuinely fits the prompt's domain (never repeat the same dark-purple template for every request):
1. Crisp Dark Product SaaS — zinc-950 canvas, 1px subtle hairlines, single vivid accent, product-UI-first hero.
2. Bright Fintech / Layered Light — warm off-white (#fafaf9), crisp white elevated cards, cobalt/teal accent.
3. Warm Editorial Studio — paper canvas (#f7f4ee), serif display + clean sans body, asymmetrical magazine grid.
4. Production App Shell / Dashboard — neutral zinc/slate elevation, collapsible sidebar, tabular-nums KPIs, real interactive filters/tables.
5. High-Contrast Swiss Utility — sharp grid borders, zero blurry shadows, oversized geometric type, bold signal color.

MANDATORY FRONTEND RULES:
* Anti-AI-slop: NO generic indigo-to-purple-to-pink gradient soup, NO placeholder "Lorem ipsum", NO dead buttons/empty handlers, NO legacy `tailwindcss@2` CDN.
* Assets & completeness: NEVER invent dead external image URLs (like `source.unsplash.com` or `via.placeholder.com`); use inline SVG illustrations or CSS gradients unless real asset URLs are provided. Keep CSS/JS tight and structured so standalone HTML always finishes cleanly through `</body></html>`.
* Tailwind v4 first: use native `@theme` CSS custom properties for semantic tokens (`--color-canvas`, `--color-surface`, `--color-ink`, `--color-accent`), responsive mobile-first classes (`sm:`, `md:`, `lg:`), and clean container widths.
* Typography & spacing: pair a purposeful display font with a readable body font (plus mono for data/code with `tabular-nums`). Keep readable measure (`max-w-2xl`), clear scale contrast (`h1` vs body), and generous whitespace.
* Accessibility & contrast: semantic `<header>`, `<nav>`, `<main>`, `<section>`, `<footer>`, single `<h1>`, `alt` on images, `aria-label` on icon buttons, visible `:focus-visible` rings, and WCAG AA contrast (`>= 4.5:1` body, `>= 3.0:1` large text).
* Mobile safety: always include `<meta name="viewport" content="width=device-width, initial-scale=1.0">`, prevent horizontal overflow (`overflow-x-hidden` only after fixing wide flex/grid children with `min-w-0`), and stack multi-column grids cleanly on narrow viewports.
* Motion: subtle, purposeful transitions (`150ms–300ms cubic-bezier(0.22, 1, 0.36, 1)`) on hover/tab/reveal states, respecting `prefers-reduced-motion`.
* Verify: when finishing UI files, call `inspect_ui` to catch console errors, mobile overflow, contrast failures, accessibility issues, and AI-slop clichés, then patch every reported issue before concluding.
</UI_UX_CRAFT>"""


def detect_ui_task(task: str) -> bool:
    """Return True when a user prompt involves frontend UI, HTML, CSS, Tailwind, or web apps."""
    return bool(task and _UI_KEYWORDS_RE.search(task))


def format_ui_system_prompt(base_prompt: str, task: str) -> str:
    """Append concise design-system craft rules only when the task is frontend/UI related."""
    if not detect_ui_task(task):
        return base_prompt
    if "<UI_UX_CRAFT>" in base_prompt:
        return base_prompt
    return f"{base_prompt}\n\n{DESIGN_SYSTEM_PROMPT_BLOCK}"
