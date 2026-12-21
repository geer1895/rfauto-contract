<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/rfauto-ecosystem-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/rfauto-ecosystem-light.svg" />
    <img alt="RFAuto Ecosystem Architecture" src="assets/rfauto-ecosystem-light.svg" width="100%" />
  </picture>
</p>

<h1 align="center">rfauto</h1>

<p align="center">
  <img alt="License: Apache-2.0" src="https://img.shields.io/badge/License-Apache--2.0-4F46E5?style=flat-square" />
  <img alt="Python 3.11+" src="https://img.shields.io/badge/Python-3.11%2B-334155?style=flat-square" />
  <img alt="RFAuto Ecosystem" src="https://img.shields.io/badge/RFAuto-Orchestration%20Plane-4F46E5?style=flat-square" />
</p>

## What Is This in 30 Seconds?

Think of **`rfauto`** as **the coordinator for automated RF/microwave design**: it plans tasks, runs AI agents, launches EM/circuit solvers (HFSS, ADS, or open-source engines), and iterates toward your target spec.

> Part of the **RFAuto** open-source ecosystem — the core **Orchestration & Agent Plane**. Optionally pair it with `rfauto-kb`, `rfauto-helm`, and `rfauto-contract` over neutral protocols (`MCP / JSON` and Touchstone `.sNp`).

### Where `rfauto` Fits in the RFAuto Family

| Repository | Layer | What It Does | Standalone? |
| :--- | :--- | :--- | :--- |
| **`rfauto`** | **Orchestration** | **👉 This Repo** — Runs AI agents, optimization loops, and solver schedules | Core entry point |
| `rfauto-kb` (`design-kb`) | Memory | Stores reusable past RF designs and priors offline | Yes (`MCP / JSON`) |
| `rfauto-contract` (`rf-contract`) | Verification | Checks physics limits, `.sNp` health, and spec rules | Yes (zero solver, zero LLM) |
| `rfauto-helm` | Compute | Fast open-source frequency-domain EM sweep engine | Yes (zero LLM) |

### Which Package Should I Install?
- Want **end-to-end automated design loops and solver orchestration** → install `rfauto` *(this repo)*.
- Want **offline RF project memory and design-space priors** → install `rfauto-kb`.
- Want **solver-agnostic S-parameter checks and physics bounds** → install `rfauto-contract`.
- Want **open-source frequency-domain EM sweep acceleration** → install `rfauto-helm`.

> 🤖 **Using an AI coding agent?** Point it to `AGENTS.md` (and `skills/<pkg>/SKILL.md`) for commands, exit codes, and guardrails.
