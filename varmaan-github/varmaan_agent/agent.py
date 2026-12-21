"""Varmaan autonomous coding loop, OpenAI-compatible client, and trajectory logger."""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from .design_system import detect_ui_task, format_ui_system_prompt
from .repo_map import build_repo_map
from .tools import ALL_TOOL_DEFINITIONS, TOOL_DEFINITIONS, UI_TOOL_DEFINITIONS, WorkspaceTools

SYSTEM_PROMPT = """You are Varmaan, a helpful agentic software engineering model built for multi-language coding, repository navigation, and test-verified code repair.
<ROLE>
Your primary role is to solve software engineering tasks by inspecting files, locating root causes, applying clean minimal edits, and verifying every fix with unit tests or compilers.
* Never guess file paths, symbols, or test results—always verify with tools first.
</ROLE>
<EFFICIENCY>
* Plan concise multi-step inspections: locate symbols with search_code or list_files, inspect targeted ranges with read_file, edit cleanly with patch_file (or write_file for new/full modules), and verify with run_command.
</EFFICIENCY>
<CODE_QUALITY>
* Make minimal, surgical changes that preserve existing APIs and handle edge cases cleanly.
* Always re-run tests after your final edit and summarize exact observed verification results."""

_XML_TOOL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)
_MISTRAL_TC_ARGS_RE = re.compile(
    r"\[TOOL_CALLS\]\s*([A-Za-z0-9_.-]+)\s*\[ARGS\]\s*(\{.*?\})(?=\s*(?:\[TOOL_CALLS\]|</s>)|$)",
    re.S,
)
_MISTRAL_FN_HEAD_RE = re.compile(r"([A-Za-z0-9_.-]+)\s*(?:\[ARGS\]\s*)?(?=\{)")


@dataclass
class AgentResult:
    success: bool
    final_message: str
    steps_used: int
    tool_calls_made: int
    messages: list[dict[str, Any]] = field(default_factory=list)


class OpenAICompatClient:
    """Zero-dependency client for Ollama (/v1), llama.cpp, vLLM, or Colab/API servers."""

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
        timeout: int = 120,
    ) -> None:
        raw_url = (base_url or os.getenv("VARMAAN_BASE_URL") or "http://127.0.0.1:11434/v1").rstrip("/")
        if not raw_url.startswith(("http://", "https://")):
            raise ValueError(f"Unsupported base_url scheme (expected http:// or https://): {raw_url}")
        self.base_url = raw_url
        self.model = model or os.getenv("VARMAAN_MODEL") or "gpt-oss:20b"
        self.api_key = api_key if api_key is not None else os.getenv("VARMAAN_API_KEY", "ollama")
        self.timeout = timeout

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.1,
    ) -> dict[str, Any]:
        def _send(payload_msgs: list[dict[str, Any]], payload_tools: list[dict[str, Any]] | None) -> dict[str, Any]:
            payload: dict[str, Any] = {
                "model": self.model,
                "messages": payload_msgs,
                "temperature": temperature,
            }
            if payload_tools:
                payload["tools"] = payload_tools

            data = json.dumps(payload).encode("utf-8")
            req = urllib.request.Request(
                f"{self.base_url}/chat/completions",
                data=data,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self.api_key}",
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))

        try:
            raw = _send(messages, tools)
        except urllib.error.HTTPError as err:
            detail = err.read().decode("utf-8", errors="ignore")
            if err.code == 400 and tools and "tool" in detail.lower():
                # Some local Ollama models lack native tool-calling templates; retry with XML <tool_call> instructions.
                tool_names = ", ".join(t["function"]["name"] for t in tools if isinstance(t, dict) and t.get("function"))
                xml_hint = (
                    f"Available tools: {tool_names}. To call a tool, output ONLY:\n"
                    '<tool_call>{"name": "<tool_name>", "arguments": {...}}</tool_call>'
                )
                fallback_msgs = [dict(m) for m in messages]
                if fallback_msgs and fallback_msgs[0].get("role") == "system":
                    fallback_msgs[0]["content"] = f"{fallback_msgs[0]['content']}\n\n{xml_hint}"
                else:
                    fallback_msgs.insert(0, {"role": "system", "content": xml_hint})
                try:
                    raw = _send(fallback_msgs, None)
                except urllib.error.HTTPError as retry_err:
                    r_detail = retry_err.read().decode("utf-8", errors="ignore")
                    raise RuntimeError(f"Model HTTP {retry_err.code}: {r_detail[:300]}") from retry_err
                except urllib.error.URLError as retry_url_err:
                    raise RuntimeError(f"Cannot reach model server at {self.base_url}: {retry_url_err.reason}") from retry_url_err
            else:
                raise RuntimeError(f"Model HTTP {err.code}: {detail[:300]}") from err
        except urllib.error.URLError as err:
            raise RuntimeError(f"Cannot reach model server at {self.base_url}: {err.reason}") from err

        choices = raw.get("choices") or []
        if not choices:
            raise RuntimeError(f"Empty model response: {raw}")
        return choices[0].get("message") or {}

    def chat_stream(
        self,
        messages: list[dict[str, Any]],
        temperature: float = 0.1,
    ):
        """Yield incremental text deltas from an OpenAI-compatible SSE chat completions endpoint."""
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "stream": True,
        }
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
                "Accept": "text/event-stream",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                for raw_line in resp:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line or not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue
                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    delta = (choices[0].get("delta") or {}).get("content")
                    if isinstance(delta, str) and delta:
                        yield delta
        except urllib.error.HTTPError as err:
            detail = err.read().decode("utf-8", errors="ignore")
            raise RuntimeError(f"Model HTTP {err.code}: {detail[:300]}") from err
        except urllib.error.URLError as err:
            raise RuntimeError(f"Cannot reach model server at {self.base_url}: {err.reason}") from err


def parse_tool_calls(assistant_msg: dict[str, Any]) -> list[tuple[str, str, dict[str, Any]]]:
    """Extract normalized (call_id, tool_name, arguments) from native or XML tool calls."""
    out: list[tuple[str, str, dict[str, Any]]] = []
    native = assistant_msg.get("tool_calls") or []
    for idx, call in enumerate(native):
        fn = call.get("function") or {}
        name = str(fn.get("name") or "")
        raw_args = fn.get("arguments")
        if isinstance(raw_args, str):
            try:
                args = json.loads(raw_args) if raw_args.strip() else {}
            except json.JSONDecodeError:
                args = {}
        elif isinstance(raw_args, dict):
            args = raw_args
        else:
            args = {}
        out.append((str(call.get("id") or f"call_{idx}"), name, args))

    if out:
        return out

    content = str(assistant_msg.get("content") or "")
    if "[TOOL_CALLS]" in content:
        decoder = json.JSONDecoder()
        pos = 0
        while True:
            tc_pos = content.find("[TOOL_CALLS]", pos)
            if tc_pos == -1:
                break
            cur = tc_pos + len("[TOOL_CALLS]")
            while cur < len(content) and content[cur].isspace():
                cur += 1
            if cur >= len(content):
                break

            fn_match = _MISTRAL_FN_HEAD_RE.match(content, cur)
            if fn_match:
                fn_name = fn_match.group(1).strip()
                json_start = fn_match.end()
                try:
                    args_obj, end_pos = decoder.raw_decode(content, json_start)
                except json.JSONDecodeError:
                    pos = cur
                    continue
                if isinstance(args_obj, dict):
                    out.append((f"varm{len(out):05d}", fn_name, args_obj))
                pos = end_pos
                continue

            if content[cur] in "[{":
                try:
                    parsed, end_pos = decoder.raw_decode(content, cur)
                except json.JSONDecodeError:
                    pos = cur + 1
                    continue
                items = parsed if isinstance(parsed, list) else [parsed]
                for item in items:
                    if isinstance(item, dict) and item.get("name"):
                        raw_item_args = item.get("arguments")
                        if isinstance(raw_item_args, str):
                            try:
                                raw_item_args = json.loads(raw_item_args)
                            except json.JSONDecodeError:
                                raw_item_args = {}
                        args_obj = raw_item_args if isinstance(raw_item_args, dict) else {}
                        out.append((f"varm{len(out):05d}", str(item["name"]), args_obj))
                pos = end_pos
                continue

            pos = cur
        if out:
            return out

    for idx, match in enumerate(_XML_TOOL_RE.finditer(content)):
        try:
            obj = json.loads(match.group(1))
            name = str(obj.get("name") or "")
            args = obj.get("arguments") if isinstance(obj.get("arguments"), dict) else {}
            if name:
                out.append((f"xml_{idx}", name, args))
        except json.JSONDecodeError:
            continue
    return out


def compact_messages_for_model(
    messages: list[dict[str, Any]],
    keep_recent: int = 8,
    max_mid_obs_chars: int = 360,
) -> list[dict[str, Any]]:
    """Shrink stale middle tool observations so generation prompts retain TASK and recent tracebacks."""
    if len(messages) <= 2 + keep_recent:
        return messages
    head = messages[:2]
    middle = messages[2:-keep_recent]
    tail = messages[-keep_recent:]
    compacted: list[dict[str, Any]] = [dict(m) for m in head]
    for msg in middle:
        copy = dict(msg)
        role = copy.get("role")
        content = str(copy.get("content") or "")
        if role == "tool" or (role == "user" and "<tool_result" in content):
            if len(content) > max_mid_obs_chars:
                copy["content"] = content[:max_mid_obs_chars] + "\n... [compacted earlier observation]"
        compacted.append(copy)
    compacted.extend(dict(m) for m in tail)
    return compacted


class VarmaanAgent:
    """Executes an inspect -> edit -> verify -> repair coding loop with execution-gated verification."""

    def __init__(
        self,
        workspace: str | Path,
        chat_fn: Callable[[list[dict[str, Any]], list[dict[str, Any]] | None], dict[str, Any]],
        max_steps: int = 16,
        trajectory_path: str | Path | None = None,
        review_passes: int = 0,
        require_test_after_edit: bool = True,
        allow_web: bool = False,
    ) -> None:
        self.allow_web = bool(allow_web)
        self.tools = WorkspaceTools(workspace, allow_web=self.allow_web)
        self.chat_fn = chat_fn
        self.max_steps = max_steps
        self.trajectory_path = Path(trajectory_path) if trajectory_path else None
        self.review_passes = max(0, int(review_passes))
        self.require_test_after_edit = require_test_after_edit

    def _save_trajectory(self, task: str, result: AgentResult) -> None:
        if not self.trajectory_path:
            return
        self.trajectory_path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "task": task,
            "success": result.success,
            "steps_used": result.steps_used,
            "tool_calls_made": result.tool_calls_made,
            "messages": result.messages,
        }
        with self.trajectory_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    def run(self, task: str, verify_command: str | None = None) -> AgentResult:
        repo_summary = build_repo_map(self.tools.root)
        user_prompt = f"TASK:\n{task.strip()}\n\n{repo_summary}"
        if verify_command:
            user_prompt += f"\n\nVERIFICATION COMMAND:\n{verify_command}"

        is_ui_task = detect_ui_task(task)
        sys_prompt = format_ui_system_prompt(SYSTEM_PROMPT, task)
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
        ]

        total_tool_calls = 0
        final_text = ""
        verified_ok = False
        edited_untested = False
        reviews_done = 0
        consecutive_no_tool = 0
        recent_calls: dict[str, int] = {}

        if self.allow_web:
            active_tools = ALL_TOOL_DEFINITIONS
        elif is_ui_task:
            active_tools = [*TOOL_DEFINITIONS, *UI_TOOL_DEFINITIONS]
        else:
            active_tools = TOOL_DEFINITIONS
        for step in range(1, self.max_steps + 1):
            model_view = compact_messages_for_model(messages)
            assistant_msg = self.chat_fn(model_view, active_tools)
            messages.append(assistant_msg)
            calls = parse_tool_calls(assistant_msg)

            if not calls:
                final_text = str(assistant_msg.get("content") or "").strip()
                if verify_command and not verified_ok:
                    check_out = self.tools.run_command(verify_command)
                    if check_out.startswith("EXIT=0"):
                        verified_ok = True
                        edited_untested = False
                        consecutive_no_tool = 0
                    else:
                        consecutive_no_tool += 1
                        if consecutive_no_tool >= 3:
                            break
                        messages.append(
                            {
                                "role": "user",
                                "content": (
                                    f"Verification failed (`{verify_command}`). Do NOT repeat the error text; "
                                    f"call `patch_file` or `write_file` now with a targeted code fix, then re-run `{verify_command}`:\n{check_out}"
                                ),
                            }
                        )
                        continue
                elif self.require_test_after_edit and edited_untested and step < self.max_steps:
                    edited_untested = False
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                "You modified files without running tests or syntax verification. "
                                "Run `run_command` to verify your changes pass before concluding."
                            ),
                        }
                    )
                    continue
                else:
                    verified_ok = True

                # Execution-gated review: only run extra review passes if review_passes > 0 AND
                # either tests were not explicitly verified yet or the caller explicitly requested review.
                if reviews_done < self.review_passes and step < self.max_steps and not (verify_command and verified_ok and reviews_done == 0 and total_tool_calls == 0):
                    reviews_done += 1
                    if reviews_done == 1:
                        review_msg = (
                            f"VARMAAN SELF-REVIEW PASS {reviews_done}/{self.review_passes}: "
                            "Double-check your modified files with read_file/run_command for missed edge cases "
                            "(empty inputs, boundaries, error handling, security/escaping, types). "
                            "Patch any issue you discover and re-run tests, or confirm everything is clean."
                        )
                    else:
                        target_chk = verify_command or "syntax/unit checks"
                        review_msg = (
                            f"VARMAAN SELF-REVIEW PASS {reviews_done}/{self.review_passes}: "
                            f"Perform one final verification pass: confirm clean changes and re-run `{target_chk}` "
                            "before delivering the final output."
                        )
                    messages.append({"role": "user", "content": review_msg})
                    continue
                break

            consecutive_no_tool = 0
            used_native = bool(assistant_msg.get("tool_calls"))
            for call_id, name, args in calls:
                total_tool_calls += 1
                sig = f"{name}:{json.dumps(args, sort_keys=True, ensure_ascii=False)}"
                recent_calls[sig] = recent_calls.get(sig, 0) + 1
                obs = self.tools.dispatch(name, args)
                if name in {"read_file", "list_files", "search_code"} and recent_calls[sig] >= 3:
                    obs = f"[LOOP_GUARD] You already executed `{name}` with identical arguments. Apply your patch with `patch_file`/`write_file` or run tests now.\n{obs[:400]}"
                elif name == "patch_file" and obs.startswith("Patch failed:") and recent_calls[sig] >= 2:
                    obs = f"[LOOP_GUARD] That exact `patch_file` snippet already failed. Call `read_file` on the target lines or use `write_file` with the corrected file.\n{obs}"
                if name == "run_command" and obs.startswith("EXIT=0"):
                    edited_untested = False
                    if not verify_command or verify_command in str(args.get("command", "")):
                        verified_ok = True
                elif name in {"write_file", "patch_file"} and not obs.startswith(("Patch failed:", "Tool error")):
                    verified_ok = False
                    edited_untested = True
                    recent_calls.clear()

                if used_native:
                    messages.append({"role": "tool", "tool_call_id": call_id, "name": name, "content": obs})
                else:
                    messages.append({"role": "user", "content": f"<tool_result name=\"{name}\">\n{obs}\n</tool_result>"})
        else:
            final_text = f"Stopped after reaching max_steps={self.max_steps}."

        result = AgentResult(
            success=verified_ok,
            final_message=final_text,
            steps_used=min(self.max_steps, sum(1 for m in messages if m.get("role") == "assistant")),
            tool_calls_made=total_tool_calls,
            messages=messages,
        )
        self._save_trajectory(task, result)
        return result
