<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/rfauto-ecosystem-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/rfauto-ecosystem-light.svg" />
    <img alt="RFAuto Ecosystem Architecture" src="assets/rfauto-ecosystem-light.svg" width="100%" />
  </picture>
</p>

<h1 align="center">rfauto-helm</h1>

<p align="center">
  <img alt="License: Apache-2.0" src="https://img.shields.io/badge/License-Apache--2.0-EA580C?style=flat-square" />
  <img alt="Python + Rust" src="https://img.shields.io/badge/Python%20%2B%20Rust-PyO3%20%2F%20rayon-334155?style=flat-square" />
  <img alt="RFAuto Ecosystem" src="https://img.shields.io/badge/RFAuto-Compute%20Plane-EA580C?style=flat-square" />
  <img alt="100% Standalone" src="https://img.shields.io/badge/100%25-Standalone-EA580C?style=flat-square" />
</p>

## What Is This in 30 Seconds?

Think of **`rfauto-helm`** as **a fast, license-free frequency-domain EM sweep engine**: Apache-2.0 clean-room Maxwell/Helmholtz solver built in Python + Rust (`PyO3`/`rayon`) with optional GPU acceleration, designed for broadband high-Q sweeps and concurrent optimization.

> **No suite lock-in.** Part of the **RFAuto** open-source ecosystem — **100% standalone** pure-math engine with zero dependency on `rfauto`, zero LLM dependency, and zero GPL/AGPL copyleft terms.

### Where `rfauto-helm` Fits in the RFAuto Family

| Repository | Layer | What It Does | Standalone? |
| :--- | :--- | :--- | :--- |
| `rfauto` | Orchestration | Runs AI agents, optimization loops, and solver schedules | Optional host |
| `rfauto-kb` (`design-kb`) | Memory | Stores reusable past RF designs and priors offline | Yes (`MCP / JSON`) |
| `rfauto-contract` (`rf-contract`) | Verification | Checks physics limits, `.sNp` health, and spec rules | Yes (zero solver, zero LLM) |
| **`rfauto-helm`** | **Compute** | **👉 This Repo** — Fast open-source frequency-domain EM sweep engine | **Yes (zero LLM, zero GPL)** |

### Which Package Should I Install?
- Want **open-source frequency-domain EM sweep acceleration** → install `rfauto-helm` *(this repo)*.
- Want **end-to-end automated design loops and solver orchestration** → install `rfauto`.
- Want **offline RF project memory and design-space priors** → install `rfauto-kb`.
- Want **solver-agnostic S-parameter checks and physics bounds** → install `rfauto-contract`.

> 🤖 **Using an AI coding agent?** Point it to `AGENTS.md` (and `skills/<pkg>/SKILL.md`) for commands, exit codes, and guardrails.
