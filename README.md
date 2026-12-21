# tgfucina

[![CI](https://github.com/Fabiett/tgfucina/actions/workflows/ci.yml/badge.svg)](https://github.com/Fabiett/tgfucina/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-d4a359.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/Rust-1.87%2B-orange.svg)](https://www.rust-lang.org/)

A lightweight, hardened **Rust** Telegram **MTProto userbot scripting toolkit** with an embedded **QuickJS (`rquickjs`)** sandbox, LLM prompt-to-script synthesis, strict per-group/forum-topic scoping, and a **Tailscale-only** web control studio.

Runs cleanly on private VPSs with **zero public inbound ports** (outbound MTProto via `grammers-client` + Tailscale-only Axum dashboard on host port `8091`).

---

## Architecture

```mermaid
flowchart LR
    TG["Telegram MTProto DCs"] <-->|Outbound MTProto\ngrammers-client| Core["tgfucina Rust Binary\n(grammers + axum + rquickjs)"]
    Core -->|Server Key HTTPS\nHTTP_FORCE_IPV4| LLM["LLM Provider\n(Gemini · OpenAI · Anthropic · OpenRouter)"]
    Core <--> AppDB[("SQLite (WAL)\n/data/tgfucina.db")]
    Core <--> Sess[("MTProto Session\n/data/tgfucina.session\nmode 0600")]

    TS["Phone / Laptop\n(Tailscale Mesh)"] -->|HTTPS\ntgfucina.ops.example.com| Traefik["Traefik v3\n(Tailscale-Only)"]
    Traefik -->|http://tailscale_ip:8091| Core

    Core -.->|Structured JSON stdout| Journald["systemd-journald"] -.-> Logs["Vector / VictoriaLogs"]
```

---

## Features

- **MTProto Userbot (`grammers-client`)**:
  - Operates on any Telegram group, supergroup, channel, or **Forum Topic** your account belongs to — including reading historical messages and reactions (`messages.getReplies` for topic-scoped history).
  - Supports both interactive CLI login (`tgfucina login`) and **headless Tailscale Web UI login** (Phone → Code → optional 2FA Password) with atomic `0600` session persistence.
- **Prompt-to-Script Synthesis & Self-Repair**:
  - Describe what you want in plain language targeting a specific `chat_id` or `chat_id:thread_id` (via Web Studio or Saved Messages `.new`).
  - Synthesizes ES2020 JavaScript via Gemini, OpenAI, Anthropic, OpenRouter, or custom OpenAI-compatible endpoints, validates syntax & entrypoints in a throwaway QuickJS runtime, and automatically self-repairs syntax errors.
- **Preview → Dry Run → Explicit Approve Workflow**:
  - Every generated, revised, or manually edited script starts in **`draft`** status.
  - **Dry Run** executes real history reads while intercepting and simulating all Telegram writes (`sendMessage`, `editMessage`, `deleteMessage`, `react`), KV mutations, and `llm.complete()` calls.
  - Scripts only run live after explicit owner approval (`.approve <id>` or Web UI).
- **Hardened Per-Run QuickJS Sandbox**:
  - Fresh `AsyncRuntime` + `AsyncContext` per execution with strict RAM cap (`16 MB` default), `512 KB` stack limit, wall-clock/interrupt timeout (`5s` hook / `30s` job), and concurrency semaphore.
  - **Rust-enforced scope lock**: JavaScript cannot pass arbitrary `chat_id`s — every `tg.*` call is locked to the script's approved `(chat_id, thread_id)`.
  - **Least-privilege capabilities**: `read_history`, `send_message`, `react`, `delete_message` (high-privilege warning), `kv_storage` (isolated per-script SQLite KV with quotas), and optional `llm_call` (**explicit AI cost warning**, daily per-script cap, and explicit audit logging on every call).
  - **Account Safety**: Global MTProto write rate limiter, `FLOOD_WAIT` abort, and a 5-failure **circuit breaker** that auto-pauses misbehaving scripts and alerts Saved Messages.

---

## Saved Messages Commands

Send dot-commands in your own **Saved Messages**:

| Command | Description |
| :--- | :--- |
| `.help` | Command reference |
| `.chats [filter]` | Sync & list Telegram dialogs with `chat_id` |
| `.topics <chat_id>` | List Forum Topics (`chat_id:thread_id`) for a supergroup |
| `.new <chat_id>[:thread_id] <prompt>` | Generate a new draft script via LLM |
| `.revise <id> <instruction>` | Revise an existing script (resets to `draft`) |
| `.show <id>` | Preview code, scope, capabilities & warnings |
| `.dryrun <id>` | Execute safely with simulated writes |
| `.approve <id>` | Approve & activate script |
| `.run <id>` | Execute an approved script immediately |
| `.pause <id>` / `.resume <id>` / `.delete <id>` | Lifecycle controls |
| `.scripts` | List all scripts and statuses |
| `.logs <id>` | Show recent runs, durations, errors & explicit LLM usage |
| `.status` / `.errors` / `.restart` | Operational health, error log & graceful restart |

---

## Sandboxed JavaScript API

Scripts define top-level async entrypoints (`run(ctx)`, `onMessage(ctx)`, and/or `onSchedule(ctx)`):

- `tg.getMessages({ limit?, offsetId?, minId?, sinceHours?, sinceUnix? })` *(requires `read_history`)*
- `tg.searchMessages(query, limit?)` *(requires `read_history`)*
- `tg.sendMessage(htmlText, { parseMode?, replyTo?, silent? })` *(requires `send_message`)*
- `tg.editMessage(msgId, htmlText, { parseMode? })` *(requires `send_message`)*
- `tg.deleteMessage(msgId)` *(requires `delete_message`)*
- `tg.react(msgId, emoji)` *(requires `react`)*
- `kv.get(key)` / `kv.set(key, val)` / `kv.delete(key)` / `kv.list(prefix?)` / `kv.incr(key, delta?)` *(requires `kv_storage`)*
- `llm.complete(prompt, { systemPrompt?, maxTokens?, temperature?, jsonMode? })` *(requires `llm_call`; daily capped & explicitly logged)*
- `log.info(...)` / `log.warn(...)` / `log.error(...)` / `escapeHtml(str)`

---

## Local Development

```bash
cp .env.example .env
# Fill TG_API_ID, TG_API_HASH (from https://my.telegram.org) and LLM_API_KEY
mkdir -p data
cargo run
```

Open `http://127.0.0.1:8080/` to complete headless MTProto login and use the Prompt Studio, or run `cargo run -- login` to authenticate in the terminal.

Run the verification suite:

```bash
RUSTFLAGS="-D warnings" cargo check --all-targets
cargo clippy --all-targets -- -D warnings
cargo test
```

---

## Private VPS Deployment (Podman Quadlets + Tailscale Traefik)

1. Pull `ghcr.io/fabiett/tgfucina:latest` or build locally:
   ```bash
   podman build -f Containerfile -t localhost/tgfucina:local .
   ```
2. Prepare `/opt/stacks/tgfucina/data` (`chown 1000:1000`) and `/opt/stacks/tgfucina/.env` (`chmod 0600`).
3. Replace `<TAILSCALE_IPV4>` and `<ROOT_DOMAIN>` in `deploy/quadlet/`, then install:
   ```bash
   sudo install -m 0644 deploy/quadlet/tgfucina-isolated.network /etc/containers/systemd/
   sudo install -m 0644 deploy/quadlet/tgfucina.container /etc/containers/systemd/
   sudo install -m 0644 deploy/quadlet/traefik-tgfucina.yml /opt/stacks/traefik/dynamic/tgfucina.yml
   sudo systemctl daemon-reload
   sudo systemctl enable --now tgfucina.service
   ```

The container runs with `User=1000:1000`, `DropCapability=all`, `NoNewPrivileges=true`, `ReadOnly=true`, `PidsLimit=64`, `--memory=256m --cpus=0.5`, isolated Podman networking, and Tailscale-only port `8091`.

---

## License

Licensed under the [MIT License](LICENSE).
