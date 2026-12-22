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
    Core -->|Server Key HTTPS\nHTTP_FORCE_IPV4| LLM["LLM Provider\n(Gemini · OpenAI · Anthropic · OpenRouter · Hetzner)"]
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
- **Interactive Proposal → Confirm / Steer / Deny → Self-Testing Harness**:
  - Invoke `.new <idea>` in **any group, forum topic, or Saved Messages** (automatically reads any replied-to message for context and always replies in a **separate stamped message**).
  - First produces a **natural-language proposal** (no code yet) that you can **Confirm** (`.ok`), **Steer** (`.steer <changes>`), or **Deny** (`.no`).
  - On confirmation, synthesizes ES2020 JavaScript and runs a multi-stage **Self-Testing & Self-Correcting Harness** (static syntax/schema → synthetic empty-chat & fixture tests + Telegram HTML validation → live read-only dry-run), automatically repairing errors before presenting a verified **`draft`** for explicit `.approve`.
- **Non-Retroactive by Default & On-Demand `.check` Verification**:
  - Proposed and generated scripts act only on **new messages after activation** (`ctx.activated_at_unix`) unless historical backfill is explicitly requested.
  - Reply to any message with `.check [script_id] [expected]` to replay the script in isolated dry-run mode against that exact message, inspect its regex filter + live SandboxDB state, compare **Expected vs Actual** behavior via LLM (with CoT logged to `build_traces`), and automatically propose a versioned `.fix` if a mismatch is detected.
- **Runtime Error Diagnosis & Versioned Fixes**:
  - When a script exits with an error, `tgfucina` posts a **concise expandable error card** (`<blockquote expandable>`) in the group with an LLM root-cause diagnosis and proposed fix.
  - Reply `.fix` (or accept in the Web Studio Fix Inbox) to run the patch through the self-test harness and bump the script version (`v1 → v2 → …`) with full revision history & rollback (`.versions` / `.rollback`).
- **Hardened QuickJS Sandbox + Isolated Per-Script SQLite DB**:
  - Fresh `AsyncRuntime` + `AsyncContext` per run (`16 MB` RAM, `512 KB` stack, strict timeouts, concurrency cap).
  - **Per-sandbox lightweight SQLite database** (`db.exec` / `db.query` / `db.queryOne` backed by `/data/sandboxes/script_<id>.db`, hard size quota, isolated dry-run clone, blocked `ATTACH`/`PRAGMA`/`VACUUM`) alongside `kv.*`.
  - **Strict non-impersonation & safety invariants** enforced in Rust:
    - **No message deletion**: `delete_message` is permanently forbidden.
    - **Recognizable bot messages**: Every outgoing message is automatically stamped in Rust with `⚒️ tgfucina` (or `⚒️ tgfucina · <script>`).
    - **Flexible reactions**: `tg.react(msgId, emoji?)` supports any Telegram reaction emoji (or `custom:<document_id>`, defaulting to `🤖` if omitted).
    - **No editing human messages**: `tg.editMessage` only permits editing messages previously sent by `tgfucina`.
    - **Rust-enforced scope lock**: JS cannot pass arbitrary `chat_id`s.

---

## Telegram Commands (Groups, Topics & Saved Messages)

Owner dot-commands work in **any group, forum topic, or Saved Messages** (non-owners are ignored; replies are always separate `⚒️ tgfucina`-stamped messages in the same chat/topic, and replying to a message feeds it as context):

| Command | Description |
| :--- | :--- |
| `.help` | Command reference |
| `.new <idea>` | Create a natural-language proposal (auto-targets current group/topic; in Saved Messages pass `<chat_id>[:thread_id] <idea>`) |
| `.steer [id] <changes>` | Refine a pending proposal (reply to proposal card or pass ID) |
| `.ok [id] [ctx]` / `.allowctx [id]` / `.denyctx [id]` / `.fetchctx [id] [chat] [query]` / `.no [id]` | Confirm/build proposal (optionally confirming locally-fetched relevant group messages before sharing with LLM) or cancel |
| `.approve [id]` | Activate a verified draft script |
| `.fix [id]` / `.steerfix [id] <hint>` / `.dismiss [id]` | Accept (tests & bumps version), refine, or dismiss a runtime error fix |
| `.versions <id>` / `.rollback <id> <ver>` | View version history or roll back to a previous version |
| `.revise <id> <changes>` | Revise a script via LLM + self-test harness (bumps version to `draft`) |
| `.dryrun <id>` / `.run <id>` | Dry-run safely (simulated writes, isolated DB) or run live |
| `.check [id] [expected]` | Reply to any message to replay & self-check Expected vs Actual behavior (auto-proposes `.fix` on mismatch) |
| `.ask [id] <question>` (`.q`) | Read-only Q&A with live Telegram API & SandboxDB tools (open model only; works with or without a target script) |
| `.import <id> [clone\|shared] [chat_id[:thread_id]] [name]` | Clone (default, isolated SandboxDB) or share the same script & SandboxDB across another channel/topic (`.unimport` detaches) |
| `.show <id>` / `.scripts` / `.pause <id>` / `.delete <id>` | Inspect, list, pause, or delete scripts |
| `.chats [filter]` / `.topics [chat_id]` | Sync & list dialogs and Forum Topics |
| `.logs <id>` / `.status` / `.errors` / `.restart` | Execution logs, health & graceful restart |

---

## Sandboxed JavaScript API

Scripts define top-level async entrypoints (`run(ctx)`, `onMessage(ctx)`, and/or `onSchedule(ctx)`):

- `tg.getMessages({ limit?, offsetId?, minId?, sinceHours?, sinceUnix? })` *(requires `read_history`)*
- `tg.getMessage(msgId)` / `tg.searchMessages(query, limit?)` *(requires `read_history`)*
- `tg.sendMessage(htmlText, { parseMode?, replyTo?, silent? })` *(requires `send_message`; auto-stamped `⚒️ tgfucina · <script>`)*
- `tg.editMessage(msgId, htmlText, { parseMode? })` *(requires `send_message`; restricted to bot-sent messages only)*
- `tg.react(msgId, emoji?)` *(requires `react`; supports any Telegram reaction emoji or `custom:<document_id>`, defaults to `🤖`)*
- `db.exec(sql, params?)` / `db.query(sql, params?)` / `db.queryOne(sql, params?)` *(requires `db_storage`; isolated per-script SQLite DB)*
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
