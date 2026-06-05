# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is **claw-code**: a clean-room rewrite of an AI agent harness, with a primary Rust workspace (`rust/`) and a Python scaffolding layer (`src/`). The Rust port is the active implementation; the Python tree is a porting/manifest surface.

## Commands

### Rust (work from `rust/` directory)

```bash
cargo build                          # debug build
cargo build --release                # release build
cargo test --workspace               # run all tests
cargo test -p <crate-name>           # run tests for one crate
cargo fmt --all --check              # check formatting
cargo clippy --workspace --all-targets -- -D warnings  # lint
cargo check --workspace              # type-check without building
```

Run all verification before a PR:
```bash
cargo fmt --all --check && cargo clippy --workspace --all-targets -- -D warnings && cargo check --workspace && cargo test --workspace
```

### Python

```bash
python3 -m src.main summary          # render porting summary
python3 -m src.main manifest         # print workspace manifest
python3 -m src.main subsystems --limit 16
python3 -m unittest discover -s tests -v  # run Python tests
```

## Architecture

### Rust Workspace (`rust/crates/`)

- **`api`** — API client with provider abstraction (`ClawApiClient`, `OpenAiCompatClient`), SSE streaming parser, OAuth token handling. Providers are in `src/providers/`.
- **`runtime`** — The core harness: session state, conversation loop, tool execution, MCP orchestration, compaction logic, permissions, prompt construction, config loading, bash execution, file ops, OAuth, remote/upstream proxy. Central crate that most others depend on.
- **`claw-cli`** — Interactive REPL binary: argument parsing (`args.rs`), line editor (`input.rs`), markdown rendering (`render.rs`), slash commands (`/help`, `/status`, `/compact`), project bootstrap/init flows.
- **`tools`** — Tool manifest definitions and execution framework.
- **`commands`** — Slash command metadata, skills discovery, config inspection.
- **`plugins`** — Plugin model and hook pipeline. Bundled plugins live in `bundled/`; installed state is under `.claw/plugins/installed/`.
- **`lsp`** — LSP client integration: server lifecycle management, diagnostics enrichment, symbol location.
- **`server`** — HTTP/SSE server (axum-based).
- **`compat-harness`** — Compatibility shim for upstream editor integration.

### Key Runtime Concepts

- **Compaction** (`runtime/src/compact.rs`): Automatic session compression when token budget is exceeded.
- **MCP** (`runtime/src/mcp*.rs`): Model Context Protocol — orchestrates external tool servers over stdio/HTTP/WebSocket.
- **Permissions** (`runtime/src/permissions.rs`): Policy-based tool execution gating (`PermissionMode`, `PermissionOutcome`).
- **Config** (`runtime/src/config.rs`): Layered config loading from `.claw.json` / `.claw/settings.local.json`; MCP server configs live here.
- **Hooks** (`runtime/src/hooks.rs`, `plugins/src/hooks.rs`): Pre/post hook pipeline executed around tool calls.

### Python Layer (`src/`)

Provides a manifest/summary surface for the porting effort — not a runtime replacement. Files mirror subsystem structure (`commands.py`, `Tool.py`, `QueryEngine.py`, etc.) and expose a CLI via `src/main.py`.

## Config Files

- `.claw.json` — shared project-level defaults
- `.claw/settings.local.json` — machine-local overrides (not committed)

## Linting Rules

The workspace enforces `unsafe_code = "forbid"` and clippy `pedantic` warnings globally. `module_name_repetitions` and missing doc lints are allowed.
