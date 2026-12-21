"""Unit tests for v20 UI/UX tooling: design grounding, ui_inspect, and WebDev Arena extractor."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from dataset.extract_webdev_data import (  # noqa: E402
    _is_quality_ui_code,
    _parse_website_files,
    _prompt_hash,
    _rank_ui_files,
    _trim_losing_css,
    build_v20_ui_datasets,
)
from varmaan_agent.agent import SYSTEM_PROMPT, VarmaanAgent  # noqa: E402
from varmaan_agent.design_system import UI_DESIGN_ARCHETYPES, detect_ui_task, format_ui_system_prompt  # noqa: E402
from varmaan_agent.tools import TOOL_DEFINITIONS, WorkspaceTools  # noqa: E402
from varmaan_agent.ui_inspect import _static_audit_html, inspect_ui_target  # noqa: E402


class TestVarmaanV20UI(unittest.TestCase):
    def test_design_system_triggers_only_on_ui_tasks(self) -> None:
        self.assertGreaterEqual(len(UI_DESIGN_ARCHETYPES), 5)
        self.assertTrue(detect_ui_task("Build a modern Tailwind v4 SaaS landing page with responsive navbar"))
        self.assertTrue(detect_ui_task("Fix dark mode dashboard layout and button contrast in index.html"))
        self.assertFalse(detect_ui_task("Fix merge_intervals in intervals.py"))
        self.assertFalse(detect_ui_task("Implement parameterized sqlite3 query in db/users.py"))

        # Backend task prompt must remain untouched (no UI prompt bloat)
        self.assertEqual(format_ui_system_prompt(SYSTEM_PROMPT, "Fix LRU cache eviction"), SYSTEM_PROMPT)
        ui_prompt = format_ui_system_prompt(SYSTEM_PROMPT, "Create a sleek pricing page in HTML + CSS")
        self.assertIn("<UI_UX_CRAFT>", ui_prompt)
        self.assertIn("Anti-AI-slop", ui_prompt)

    def test_static_ui_inspect_catches_slop_and_passes_clean_html(self) -> None:
        bad_html = (
            "<html><head><link href='https://cdn.jsdelivr.net/npm/tailwindcss@2.2.19/dist/tailwind.min.css' rel='stylesheet'></head>"
            "<body class='from-indigo-500 via-purple-500 to-pink-500'>"
            "<p>Lorem ipsum dolor sit amet</p><img src='a.png'><button><svg></svg></button></body></html>"
        )
        bad_rep = _static_audit_html(bad_html, "bad.html")
        self.assertFalse(bad_rep.passed)
        self.assertLess(bad_rep.score, 60)
        joined = "\n".join(bad_rep.issues)
        self.assertIn("viewport", joined)
        self.assertIn("Lorem ipsum", joined)
        self.assertIn("Tailwind v2", joined)
        self.assertIn("gradient soup", joined)
        self.assertIn("alt", joined)
        self.assertIn("aria-label", joined)

        good_html = (
            "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
            "<meta name='viewport' content='width=device-width, initial-scale=1.0'>"
            "<style>:root{--canvas:#09090b;--ink:#f4f4f5;}body{font-family:'Space Grotesk',sans-serif;background:var(--canvas);color:var(--ink);}"
            ".btn{transition:transform 200ms ease;}.btn:focus-visible{outline:2px solid #10b981;}"
            "@media (min-width:768px){main{display:grid;grid-template-columns:1fr 1fr;}}</style></head>"
            "<body><header><nav aria-label='Main'><a href='#'>Home</a></nav></header>"
            "<main><h1>Varmaan Benchmark</h1><img src='chart.png' alt='Benchmark chart'><button class='btn'>Run</button></main>"
            "<footer><p>Apache 2.0</p></footer></body></html>"
        )
        good_rep = _static_audit_html(good_html, "good.html")
        self.assertTrue(good_rep.passed)
        self.assertGreaterEqual(good_rep.score, 95)

        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            (ws / "good.html").write_text(good_html, encoding="utf-8")
            wt = WorkspaceTools(ws)
            obs = wt.dispatch("inspect_ui", {"path": "good.html"})
            self.assertIn("UI_INSPECT", obs)
            self.assertIn("passed=True", obs)
            # Path traversal must stay blocked
            err = wt.dispatch("inspect_ui", {"path": "../secret.html"})
            self.assertIn("Blocked path outside workspace", err)
            # Missing target handled cleanly
            self.assertFalse(inspect_ui_target(ws / "missing.html").passed)

    def test_agent_exposes_ui_tools_only_on_ui_tasks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            seen_tools: list[list[str]] = []
            seen_sys: list[str] = []

            def spy_chat(msgs, tools=None):
                seen_sys.append(str(msgs[0].get("content") or ""))
                seen_tools.append([t["function"]["name"] for t in (tools or [])])
                return {"role": "assistant", "content": "Done."}

            VarmaanAgent(ws, spy_chat, max_steps=2).run("Fix binary search off-by-one bug")
            VarmaanAgent(ws, spy_chat, max_steps=2).run("Design a responsive landing page in HTML and Tailwind")

            self.assertEqual(seen_tools[0], [t["function"]["name"] for t in TOOL_DEFINITIONS])
            self.assertNotIn("inspect_ui", seen_tools[0])
            self.assertNotIn("<UI_UX_CRAFT>", seen_sys[0])
            self.assertIn("inspect_ui", seen_tools[1])
            self.assertIn("<UI_UX_CRAFT>", seen_sys[1])

    def test_extract_webdev_data_mock_quality_dpo_replay_and_holdout(self) -> None:
        parsed = _parse_website_files(json.dumps({"files": [{"path": "./src/App.tsx", "content": "export default function App(){return (<div className='p-4'>Hello World Dashboard</div>);}"}]}))
        self.assertIn("src/App.tsx", parsed)
        self.assertFalse(_is_quality_ui_code("package.json", '{"name":"x"}' * 40))
        self.assertFalse(_is_quality_ui_code("index.html", "<html><body><p>Lorem ipsum</p></body></html>" * 20))
        self.assertFalse(_is_quality_ui_code("index.html", "<html><link href='tailwindcss@2.2.19'><body><div class='p-4'>x</div></body></html>" * 10))
        # Component files must rank ahead of bare CSS, and arrow-function JSX must be accepted
        ranked = _rank_ui_files({
            "src/index.css": ":root { --c: #fff; }\n" * 20,
            "src/components/Hero.tsx": "export const Hero = () => (\n  <section className='p-8 md:p-16 transition'><h1 className='text-4xl font-bold'>Build Fast</h1><p>Modern responsive hero component with real accessible controls.</p></section>\n);\n" * 2,
        })
        self.assertEqual(ranked[0][0], "src/components/Hero.tsx")
        trimmed = _trim_losing_css(".a { color: red; }\n.b { color: blue; }\n.c { color: green; }", max_chars=28)
        self.assertTrue(trimmed.endswith("}"))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            replay = root / "varmaan_train.jsonl"
            replay.write_text(
                "\n".join(json.dumps({"task_id": f"r_{i}", "messages": [{"role": "user", "content": "x"}, {"role": "assistant", "content": "y"}]}) for i in range(20)) + "\n",
                encoding="utf-8",
            )
            summary = build_v20_ui_datasets(
                out_dir=root / "out",
                arena_limit=8,
                shadcn_limit=4,
                eval_holdout=3,
                replay_jsonl=replay,
                replay_ratio=0.35,
                mock=True,
            )
            self.assertEqual(summary["held_out_eval_prompts"], 3)
            self.assertEqual(summary["shadcn_sft"], 4)
            self.assertGreater(summary["replay_sft"], 0)
            self.assertGreater(summary["dpo_pairs"], 0)

            eval_rows = [json.loads(ln) for ln in Path(summary["eval_prompts_path"]).read_text(encoding="utf-8").splitlines() if ln.strip()]
            sft_rows = [json.loads(ln) for ln in Path(summary["sft_path"]).read_text(encoding="utf-8").splitlines() if ln.strip()]
            dpo_rows = [json.loads(ln) for ln in Path(summary["dpo_path"]).read_text(encoding="utf-8").splitlines() if ln.strip()]

            eval_hashes = {_prompt_hash(r["prompt"]) for r in eval_rows}
            for r in sft_rows:
                u = next((m["content"] for m in r["messages"] if m["role"] == "user"), "")
                base_u = u.split("\n\nWrite a clean,", 1)[0]
                self.assertNotIn(_prompt_hash(base_u), eval_hashes)
            for r in dpo_rows:
                u = next((m["content"] for m in r["prompt"] if m["role"] == "user"), "")
                base_u = u.split("\n\nWrite a clean,", 1)[0]
                self.assertNotIn(_prompt_hash(base_u), eval_hashes)
                self.assertNotEqual(r["chosen"][0]["content"], r["rejected"][0]["content"])

    def test_ui_arena_extractor_diversity_blind_gallery_and_dryrun(self) -> None:
        from training.eval_ui_arena import (
            _extract_html_document,
            build_blind_gallery_html,
            compute_diversity_metrics,
            main as ui_eval_main,
        )

        wrapped = _extract_html_document("Here you go:\n```html\n<html><body><h1>Hi</h1></body></html>\n```")
        self.assertTrue(wrapped.lower().startswith("<!doctype html"))
        trunc = _extract_html_document("Sure! Here is your page:\n```html\n<!doctype html><html><body><h1>Cut")
        self.assertTrue(trunc.lower().startswith("<!doctype html"))
        self.assertNotIn("```", trunc)
        self.assertNotIn("Sure!", trunc)
        div = compute_diversity_metrics([
            {"html": "<style>body{background:#09090b;font-family:'Space Grotesk',sans-serif;}</style>", "score": 92, "passed": True},
            {"html": "<style>body{background:#f7f4ee;font-family:'Newsreader',serif;}</style>", "score": 88, "passed": True},
        ])
        self.assertEqual(div["unique_primary_colors"], 2)
        self.assertEqual(div["unique_fonts"], 2)
        self.assertEqual(div["pass_rate_pct"], 100.0)

        gallery = build_blind_gallery_html(
            [{
                "task_id": "t1",
                "category": "editorial",
                "prompt": "Build an artisan bakery site",
                "base_file": "pages/base_t1.html",
                "varmaan_file": "pages/varmaan_t1.html",
                "base_score": 76,
                "varmaan_score": 94,
                "base_issues": ["Missing focus ring"],
                "varmaan_issues": [],
                "base_truncated": True,
                "varmaan_truncated": False,
            }],
            div,
            div,
        )
        self.assertIn("Option A", gallery)
        self.assertIn("Reveal Results", gallery)
        self.assertIn("Mobile 390px", gallery)
        self.assertIn("Unique Palettes", gallery)
        self.assertIn("Complete HTML (V / B)", gallery)
        self.assertIn("[TRUNCATED]", gallery)
        self.assertEqual(ui_eval_main(["--dry-run", "--count", "6"]), 0)

    def test_truncation_dead_hosts_fence_priority_and_font_filters(self) -> None:
        from training.eval_ui_arena import _extract_html_document, compute_diversity_metrics

        blank_cut = "<!doctype html><html><head><style>body{color:#fff"
        blank_rep = _static_audit_html(blank_cut, "cut.html")
        self.assertFalse(blank_rep.passed)
        self.assertEqual(blank_rep.score, 0)
        self.assertTrue(blank_rep.metrics["truncated"])

        body_cut = (
            "<!doctype html><html><head><meta name='viewport' content='width=device-width, initial-scale=1.0'>"
            "<style>:root{--accent:#0f766e;}body{font-family:var(--font-sans);}</style></head>"
            "<body><main><h1>Almost done</h1><img src='https://source.unsplash.com/random/400x300' alt='Hero'>"
        )
        cut_rep = _static_audit_html(body_cut, "body_cut.html")
        self.assertFalse(cut_rep.passed)
        self.assertTrue(cut_rep.metrics["truncated"])
        self.assertEqual(cut_rep.metrics["dead_img_hosts"], 1)
        self.assertNotIn("var", [f.lower() for f in cut_rep.metrics["fonts_detected"]])
        self.assertIn("source.unsplash.com", "\n".join(cut_rep.issues))

        # Prefer explicit ```html fence even when a non-html fence appears earlier
        prose_first = "First install deps:\n```bash\nnpm install\n```\nNow the page:\n```html\n<!doctype html><html><body><h1>Real</h1></body></html>\n```"
        extracted = _extract_html_document(prose_first)
        self.assertIn("<h1>Real</h1>", extracted)
        self.assertNotIn("npm install", extracted)

        # Exclude CSS keyword "var" and prefer --accent hex over #ffffff
        div = compute_diversity_metrics([
            {
                "html": "<!doctype html><html><head><style>:root{--bg:#ffffff;--accent:#e11d48;}body{font-family:var(--f);}</style></head><body><h1>A</h1></body></html>",
                "score": 90,
                "passed": True,
            },
            {
                "html": "<!doctype html><html><head><style>:root{--bg:#000000;--accent:#0ea5e9;}body{font-family:'Space Grotesk',sans-serif;}</style></head><body><h1>B</h1>",
                "score": 0,
                "passed": False,
            },
        ])
        self.assertEqual(div["complete_count"], 1)
        self.assertEqual(div["truncated_count"], 1)
        self.assertEqual(div["valid_body_count"], 2)
        self.assertEqual(div["avg_complete_score"], 90.0)
        self.assertEqual(div["unique_primary_colors"], 2)
        self.assertNotIn("var", div["fonts_list"])
        self.assertEqual(div["fonts_list"], ["space grotesk"])


if __name__ == "__main__":
    unittest.main()
