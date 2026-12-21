<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/rfauto-ecosystem-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/rfauto-ecosystem-light.svg" />
    <img alt="RFAuto Ecosystem Architecture" src="assets/rfauto-ecosystem-light.svg" width="100%" />
  </picture>
</p>

<h1 align="center">rfauto-kb (<code>design-kb</code>)</h1>

<p align="center">
  <img alt="License: Apache-2.0" src="https://img.shields.io/badge/License-Apache--2.0-0D9488?style=flat-square" />
  <img alt="Python 3.11+" src="https://img.shields.io/badge/Python-3.11%2B-334155?style=flat-square" />
  <img alt="RFAuto Ecosystem" src="https://img.shields.io/badge/RFAuto-Memory%20Plane-0D9488?style=flat-square" />
  <img alt="100% Standalone" src="https://img.shields.io/badge/100%25-Standalone-0D9488?style=flat-square" />
</p>

## What Is This in 30 Seconds?

Think of **`rfauto-kb`** as **a private, offline library of your past RF designs**: it indexes historical runs into searchable structures and warm-start priors over `MCP / JSON`, keeping engineering data local by default.

> **No suite lock-in.** Part of the **RFAuto** open-source ecosystem — **100% standalone** with zero runtime coupling to `rfauto`. Use it directly via the `dkb` CLI or MCP server (with optional cloud NDA-redaction gateway).

### Where `rfauto-kb` Fits in the RFAuto Family

| Repository | Layer | What It Does | Standalone? |
| :--- | :--- | :--- | :--- |
| `rfauto` | Orchestration | Runs AI agents, optimization loops, and solver schedules | Optional host |
| **`rfauto-kb`** (`design-kb`) | **Memory** | **👉 This Repo** — Stores reusable past RF designs and priors offline | **Yes (`MCP / JSON`)** |
| `rfauto-contract` (`rf-contract`) | Verification | Checks physics limits, `.sNp` health, and spec rules | Yes (zero solver, zero LLM) |
| `rfauto-helm` | Compute | Fast open-source frequency-domain EM sweep engine | Yes (zero LLM) |

### Which Package Should I Install?
- Want **offline RF project memory and design-space priors** → install `rfauto-kb` *(this repo)*.
- Want **end-to-end automated design loops and solver orchestration** → install `rfauto`.
- Want **solver-agnostic S-parameter checks and physics bounds** → install `rfauto-contract`.
- Want **open-source frequency-domain EM sweep acceleration** → install `rfauto-helm`.

> 🤖 **Using an AI coding agent?** Point it to `AGENTS.md` (and `skills/<pkg>/SKILL.md`) for commands, exit codes, and guardrails.
