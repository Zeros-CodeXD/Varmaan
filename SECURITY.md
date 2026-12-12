# Security Policy

## Reporting a Vulnerability
If you discover a security vulnerability (SSRF, sandbox escape, path traversal, quota bypass, or XSS in Studio UI), do not open a public issue with exploit steps.

Report privately through GitHub Security Advisories (`Security -> Advisories -> New draft security advisory`) with:
- Affected file and commit/version
- Minimal reproduction request or script
- Expected vs. observed behavior

## Built-in Security Controls
- **Workspace Sandbox (`varmaan_agent/tools.py`):** Blocks path traversal outside repository root, null bytes, and `.git/` writes; executes commands inside secret-stripped environment (`dataset/sandbox.py`).
- **SSRF & Redirect Guard (`varmaan_agent/web_tools.py`):** Blocks private/loopback/link-local/reserved IPs, non-canonical numeric IP encodings (`0177.0.0.1`, integer/hex forms), trailing-dot bypasses, metadata hosts, credentials in URLs, and re-validates every HTTP `3xx` redirect hop.
- **Varmaan Studio Hardening (`varmaan_agent/studio_server.py`):** Enforces per-session HMAC-signed `HttpOnly; SameSite=Strict` cookies, `X-Varmaan-CSRF` header + `Origin` checks, rolling 24-hour quota keyed by session + IP, CSP headers, and non-privileged `--public` bind mode.
