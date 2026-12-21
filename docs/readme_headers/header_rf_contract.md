<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/rfauto-ecosystem-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/rfauto-ecosystem-light.svg" />
    <img alt="RFAuto Ecosystem Architecture" src="assets/rfauto-ecosystem-light.svg" width="100%" />
  </picture>
</p>

<h1 align="center">rfauto-contract (<code>rf-contract</code>)</h1>

<p align="center">
  <img alt="License: Apache-2.0" src="https://img.shields.io/badge/License-Apache--2.0-059669?style=flat-square" />
  <img alt="Python 3.11+" src="https://img.shields.io/badge/Python-3.11%2B-334155?style=flat-square" />
  <img alt="RFAuto Ecosystem" src="https://img.shields.io/badge/RFAuto-Verification%20Plane-059669?style=flat-square" />
  <img alt="100% Standalone" src="https://img.shields.io/badge/100%25-Standalone-059669?style=flat-square" />
</p>

## What Is This in 30 Seconds?

Think of **`rfauto-contract`** as **`pytest` plus a physical health checkup for RF/microwave files** (Touchstone `.sNp` / `.ts`): it checks whether target specs obey physics before you simulate, audits `.sNp` files read-only afterwards, and explains mismatches when two solvers disagree.

> **No suite lock-in.** Part of the **RFAuto** open-source ecosystem — **100% standalone** with zero dependency on `rfauto`, any EM solver, or any LLM SDK.

### Where `rfauto-contract` Fits in the RFAuto Family

| Repository | Layer | What It Does | Standalone? |
| :--- | :--- | :--- | :--- |
| `rfauto` | Orchestration | Runs AI agents, optimization loops, and solver schedules | Optional host |
| `rfauto-kb` (`design-kb`) | Memory | Stores reusable past RF designs and priors offline | Yes (`MCP / JSON`) |
| **`rfauto-contract`** (`rf-contract`) | **Verification** | **👉 This Repo** — Checks physics limits, `.sNp` health, and spec rules | **Yes (zero solver, zero LLM)** |
| `rfauto-helm` | Compute | Fast open-source frequency-domain EM sweep engine | Yes (zero LLM) |

### Which Package Should I Install?
- Want **solver-agnostic S-parameter checks, CI gates, and physics bounds** → install `rfauto-contract` *(this repo)*.
- Want **end-to-end automated design loops and solver orchestration** → install `rfauto`.
- Want **offline RF project memory and design-space priors** → install `rfauto-kb`.
- Want **open-source frequency-domain EM sweep acceleration** → install `rfauto-helm`.

> 🤖 **Using an AI coding agent?** Point it to `AGENTS.md` (and `skills/rfauto-contract/SKILL.md`) for commands, exit codes, and guardrails.
