"""Shared category scoring and visual chart generation (PNG, SVG, and Markdown)."""

from __future__ import annotations

import html
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

_SCRIPT_TAG_RE = re.compile(r"<script[^>]*>(.*?)</script>", re.S | re.I)


def score_frontend_html(html_text: str) -> dict[str, Any]:
    """Objectively grade generated HTML5 Canvas frontend output on 5 checks."""
    low = html_text.lower()
    scripts = _SCRIPT_TAG_RE.findall(html_text)
    js_body = "\n".join(scripts).strip()

    js_syntax_ok = False
    if js_body:
        node_bin = shutil.which("node")
        if node_bin:
            with tempfile.TemporaryDirectory() as tmp:
                js_path = Path(tmp) / "check.js"
                js_path.write_text(js_body, encoding="utf-8")
                proc = subprocess.run([node_bin, "--check", str(js_path)], capture_output=True, text=True, timeout=10)
                js_syntax_ok = proc.returncode == 0
        else:
            js_syntax_ok = "function" in js_body or "=>" in js_body

    checks = {
        "valid_html": ("<html" in low and "</html>" in low),
        "has_canvas": ("<canvas" in low and "getcontext" in low),
        "has_animation": ("requestanimationframe" in low),
        "has_interactivity": ("mousemove" in low or "pointermove" in low or "addeventlistener" in low),
        "js_syntax_ok": js_syntax_ok,
    }
    passed = sum(1 for ok in checks.values() if ok)
    total = len(checks)
    return {
        "passed": passed,
        "total": total,
        "pass_rate_pct": round(100.0 * passed / total, 1),
        "checks": checks,
    }


def aggregate_task_categories(
    base_rows: list[dict[str, Any]],
    varmaan_rows: list[dict[str, Any]] | None = None,
    extra_categories: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Aggregate per-task results into ordered category comparison rows."""
    order: list[str] = []
    buckets: dict[str, dict[str, Any]] = {}

    def _ensure(cat: str) -> dict[str, Any]:
        if cat not in buckets:
            order.append(cat)
            buckets[cat] = {"category": cat, "base_passed": 0, "base_total": 0, "varmaan_passed": 0, "varmaan_total": 0}
        return buckets[cat]

    for row in base_rows:
        b = _ensure(str(row.get("category") or "General"))
        b["base_total"] += 1
        if row.get("passed"):
            b["base_passed"] += 1

    if varmaan_rows is not None:
        for row in varmaan_rows:
            b = _ensure(str(row.get("category") or "General"))
            b["varmaan_total"] += 1
            if row.get("passed"):
                b["varmaan_passed"] += 1

    rows_out: list[dict[str, Any]] = []
    for cat in order:
        b = buckets[cat]
        base_pct = round(100.0 * b["base_passed"] / max(1, b["base_total"]), 1)
        var_pct = round(100.0 * b["varmaan_passed"] / max(1, b["varmaan_total"]), 1) if b["varmaan_total"] else 0.0
        rows_out.append(
            {
                "category": cat,
                "base_passed": b["base_passed"],
                "base_total": b["base_total"],
                "base_pct": base_pct,
                "varmaan_passed": b["varmaan_passed"],
                "varmaan_total": b["varmaan_total"],
                "varmaan_pct": var_pct,
            }
        )

    if extra_categories:
        rows_out.extend(extra_categories)
    return rows_out


def render_ascii_category_chart(rows: list[dict[str, Any]], base_label: str, varmaan_label: str) -> str:
    """Render a compact Unicode bar chart comparing Base vs Varmaan by category."""
    lines = [f"Category Comparison: {base_label} vs {varmaan_label}", ""]
    for row in rows:
        cat = str(row["category"])
        b_pct = float(row.get("base_pct", 0.0))
        v_pct = float(row.get("varmaan_pct", 0.0))
        b_blocks = "#" * max(0, min(20, int(round(b_pct / 5.0)))) + "-" * max(0, 20 - int(round(b_pct / 5.0)))
        v_blocks = "#" * max(0, min(20, int(round(v_pct / 5.0)))) + "-" * max(0, 20 - int(round(v_pct / 5.0)))
        lines.append(f"{cat}")
        lines.append(f"  Base   : [{b_blocks}] {b_pct:5.1f}% ({row.get('base_passed', 0)}/{row.get('base_total', 0)})")
        lines.append(f"  Varmaan: [{v_blocks}] {v_pct:5.1f}% ({row.get('varmaan_passed', 0)}/{row.get('varmaan_total', 0)})")
    return "\n".join(lines)


def write_category_svg(
    rows: list[dict[str, Any]],
    out_path: Path,
    title: str,
    base_label: str,
    varmaan_label: str,
) -> Path:
    """Write a crisp zero-dependency SVG grouped horizontal bar chart."""
    row_h = 68
    top_pad = 78
    bottom_pad = 36
    left_pad = 220
    bar_w = 460
    width = left_pad + bar_w + 130
    height = top_pad + max(1, len(rows)) * row_h + bottom_pad

    svg_parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#0f172a"/>',
        f'<text x="24" y="34" fill="#f8fafc" font-family="Segoe UI, Arial, sans-serif" font-size="20" font-weight="bold">{html.escape(title)}</text>',
        '<rect x="24" y="48" width="14" height="14" rx="3" fill="#64748b"/>',
        f'<text x="44" y="60" fill="#cbd5e1" font-family="Segoe UI, Arial, sans-serif" font-size="13">{html.escape(base_label)}</text>',
        '<rect x="330" y="48" width="14" height="14" rx="3" fill="#22c55e"/>',
        f'<text x="350" y="60" fill="#cbd5e1" font-family="Segoe UI, Arial, sans-serif" font-size="13">{html.escape(varmaan_label)}</text>',
    ]

    for pct in (0, 25, 50, 75, 100):
        gx = left_pad + (bar_w * pct / 100.0)
        svg_parts.append(f'<line x1="{gx:.1f}" y1="{top_pad - 6}" x2="{gx:.1f}" y2="{height - bottom_pad}" stroke="#1e293b" stroke-width="1"/>')
        svg_parts.append(
            f'<text x="{gx:.1f}" y="{height - 12}" text-anchor="middle" fill="#94a3b8" font-family="Segoe UI, Arial, sans-serif" font-size="11">{pct}%</text>'
        )

    for idx, row in enumerate(rows):
        y0 = top_pad + idx * row_h
        cat = html.escape(str(row["category"]))
        b_pct = max(0.0, min(100.0, float(row.get("base_pct", 0.0))))
        v_pct = max(0.0, min(100.0, float(row.get("varmaan_pct", 0.0))))
        bw = max(2.0 if b_pct > 0 else 0.0, bar_w * b_pct / 100.0)
        vw = max(2.0 if v_pct > 0 else 0.0, bar_w * v_pct / 100.0)

        svg_parts.append(f'<text x="{left_pad - 12}" y="{y0 + 30}" text-anchor="end" fill="#e2e8f0" font-family="Segoe UI, Arial, sans-serif" font-size="13" font-weight="600">{cat}</text>')
        svg_parts.append(f'<rect x="{left_pad}" y="{y0 + 8}" width="{bar_w}" height="16" rx="4" fill="#1e293b"/>')
        svg_parts.append(f'<rect x="{left_pad}" y="{y0 + 8}" width="{bw:.1f}" height="16" rx="4" fill="#64748b"/>')
        svg_parts.append(
            f'<text x="{left_pad + bw + 8:.1f}" y="{y0 + 21}" fill="#cbd5e1" font-family="Segoe UI, Arial, sans-serif" font-size="12">{b_pct:.1f}% ({row.get("base_passed", 0)}/{row.get("base_total", 0)})</text>'
        )
        svg_parts.append(f'<rect x="{left_pad}" y="{y0 + 30}" width="{bar_w}" height="16" rx="4" fill="#1e293b"/>')
        svg_parts.append(f'<rect x="{left_pad}" y="{y0 + 30}" width="{vw:.1f}" height="16" rx="4" fill="#22c55e"/>')
        svg_parts.append(
            f'<text x="{left_pad + vw + 8:.1f}" y="{y0 + 43}" fill="#86efac" font-family="Segoe UI, Arial, sans-serif" font-size="12" font-weight="600">{v_pct:.1f}% ({row.get("varmaan_passed", 0)}/{row.get("varmaan_total", 0)})</text>'
        )

    svg_parts.append("</svg>")
    out_path.write_text("\n".join(svg_parts) + "\n", encoding="utf-8")
    return out_path


def write_category_charts(
    rows: list[dict[str, Any]],
    out_dir: Path,
    stem: str,
    title: str,
    base_label: str,
    varmaan_label: str,
) -> dict[str, str | None]:
    """Generate SVG (always) and PNG (when matplotlib is installed) category charts."""
    out_dir.mkdir(parents=True, exist_ok=True)
    svg_path = write_category_svg(rows, out_dir / f"{stem}.svg", title, base_label, varmaan_label)
    png_path: Path | None = None

    try:
        import matplotlib  # type: ignore

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # type: ignore

        cats = [str(r["category"]) for r in rows][::-1]
        base_vals = [float(r.get("base_pct", 0.0)) for r in rows][::-1]
        var_vals = [float(r.get("varmaan_pct", 0.0)) for r in rows][::-1]

        fig_h = max(4.2, 1.35 * len(cats) + 1.6)
        fig, ax = plt.subplots(figsize=(10.5, fig_h), dpi=160)
        fig.patch.set_facecolor("#0f172a")
        ax.set_facecolor("#0f172a")

        y_pos = list(range(len(cats)))
        h = 0.34
        bars_b = ax.barh([y + h / 2 for y in y_pos], base_vals, height=h, color="#64748b", label=base_label)
        bars_v = ax.barh([y - h / 2 for y in y_pos], var_vals, height=h, color="#22c55e", label=varmaan_label)

        ax.set_yticks(y_pos)
        ax.set_yticklabels(cats, color="#e2e8f0", fontsize=10, fontweight="bold")
        ax.set_xlim(0, 114)
        ax.set_xlabel("Pass Rate (%)", color="#cbd5e1", fontsize=10)
        ax.set_title(title, color="#f8fafc", fontsize=13, fontweight="bold", pad=14)
        ax.tick_params(axis="x", colors="#94a3b8")
        ax.grid(axis="x", color="#1e293b", linestyle="--", linewidth=0.8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#334155")
        ax.spines["bottom"].set_color("#334155")

        for bar, val in zip(bars_b, base_vals):
            ax.text(val + 1.5, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", color="#cbd5e1", fontsize=9)
        for bar, val in zip(bars_v, var_vals):
            ax.text(val + 1.5, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", color="#86efac", fontsize=9, fontweight="bold")

        leg = ax.legend(loc="lower right", facecolor="#1e293b", edgecolor="#334155", fontsize=9)
        for txt in leg.get_texts():
            txt.set_color("#f8fafc")

        plt.tight_layout()
        png_path = out_dir / f"{stem}.png"
        plt.savefig(png_path, facecolor=fig.get_facecolor(), dpi=160)
        plt.close(fig)
    except Exception:
        png_path = None

    return {"svg": str(svg_path), "png": str(png_path) if png_path else None}
