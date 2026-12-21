# tgfucina — Roadmap / Next Up

## Next to Implement

### 1. Capability-Gated Web Search & Outbound HTTP for Scripts
- **`web_search` capability (`await web.search(query, limit?)`)**:
  - Rust-side search gateway returning structured `{ title, url, snippet }` results with zero SSRF surface.
  - Pluggable backend (e.g., Gemini Google Search grounding via existing `LLM_API_KEY`, DuckDuckGo, Brave Search API, or self-hosted SearXNG).
  - Dry-run simulates search results; live runs log usage explicitly.
- **`http_fetch` capability (`await net.fetch(url, opts)`)** *(high-privilege, explicit warning in proposals)*:
  - Rust-executed HTTPS requests with strict SSRF protection (blocks loopback `127.0.0.0/8`, `::1`, RFC1918 LAN ranges, link-local `169.254.0.0/16`, and Tailscale CGNAT `100.64.0.0/10`), timeout caps, response body size caps, and optional per-script domain allowlists.

### 2. Owner-Only Global Hook Scope
- Allow personal utility hooks (such as `.search <query>`) to opt into an explicit **owner-only global scope** (triggers on `msg.outgoing == true` in any chat/topic where invoked, replying as a separate `⚒️ tgfucina`-stamped message in that same chat/topic) rather than being locked to a single `chat_id`.

---

## Operational Housekeeping
- Rename local workspace folder from `tgforge/` to `tgfucina/`.
- Delete the old `ghcr.io/fabiett/tgforge` container package (after confirming via `deletion-safety-check`) and tighten/switch `gh` auth to a Fine-Grained PAT scoped strictly to `Fabiett`.
- Deploy `ghcr.io/fabiett/tgfucina:latest` to VPS using `deploy/quadlet/` and complete headless MTProto sign-in over Tailscale.
