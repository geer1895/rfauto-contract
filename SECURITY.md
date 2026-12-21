# Security Policy

## Threat Model & Built-In Guarantees

`rfauto-contract` is designed as a **local-first, read-only static verifier**:

- **Zero network calls & zero telemetry**: the CLI, library, MCP tools, HTML reporter, and local Web Workbench make zero outbound network requests and load zero external CDN assets.
- **Read-only artifact handling**: Touchstone files and YAML contracts are never modified in place (and never silently "passivity-enforced").
- **Local Web Workbench hardening**: binds to `127.0.0.1` by default, enforces `Content-Security-Policy: default-src 'self'`, `X-Content-Type-Options: nosniff`, `Cache-Control: no-store`, a `16 MB` upload limit (`HTTP 413`), and strict path-traversal rejection on both `/static/` and dataset resolution.
- **Input validation**: all YAML contracts use strict schema validation and all JSON APIs serialize with `allow_nan=False`.
- **Safe cache & contract locking**: content-addressed caching writes atomically under `.rfauto_contract_cache/`, and `rfauto-contract lock` provides SHA-256 tamper detection for frozen benchmark contracts.

## Reporting a Vulnerability

Please **do not** disclose security vulnerabilities (such as path traversal, YAML deserialization flaws, or XSS in generated HTML reports) in a public issue before a fix is available.

Report issues privately through the repository's security advisory channel (or contact the maintainers once the public repository URL is published) with:

1. A concise description of the issue and affected version;
2. Minimal reproduction steps or proof-of-concept input;
3. Potential impact (e.g., arbitrary local file read, crash, or script injection).

Maintainers aim to acknowledge valid reports promptly and release patched versions with regression tests.
