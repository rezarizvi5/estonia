# Efficiency Resolver

A transparent LLM proxy that sits between your application and your model
provider (OpenAI, Anthropic, etc.), so you can measure, monitor, and later
optimize your organization's AI token usage - without touching your app code
beyond pointing `base_url` at this service.

**Architecture:** a hybrid, layered design. This FastAPI service is the
product's "brain" (measurement, and eventually optimization + dashboards);
an optional deployed [LiteLLM Proxy Server](litellm-proxy/) gateway sits
underneath it, handling virtual keys, budgets, provider passthrough, and a
shared Redis cache layer - so we don't reinvent that infrastructure.

## How it works

```
Your App  --->  Efficiency Resolver (/v1/chat/completions)  --->  LiteLLM SDK  --->  LiteLLM Proxy Server (optional)  --->  Provider (OpenAI/Anthropic/...)
                        |                                                                    |
                        v                                                                    v
                 Telemetry DB (SQLite/Postgres)                                    Shared Redis cache + virtual keys/budgets (Postgres)
```

The "LiteLLM Proxy Server" hop is optional and opt-in (see
[Routing through the gateway](#routing-through-the-litellm-proxy-gateway)
below) - without it, this service calls providers directly, same as before.

For every request:

1. **Receive** the request on an OpenAI-compatible `/v1/chat/completions` endpoint.
2. **Start the clock** the instant it arrives.
3. **Forward** the payload to [LiteLLM](https://github.com/BerriAI/litellm), which
   handles provider auth and the actual network call.
4. **Receive** the generated text + exact token usage metadata back from LiteLLM.
5. **Stop the clock** and compute latency.
6. **Log telemetry asynchronously** (request payload, response payload, token
   counts, cost, latency, tenant, model) to the database - this never blocks
   or slows down the response sent to the client.
7. **Return** the LLM's output to the client, byte-for-byte what the provider
   returned.

## Project layout

```
app/
  main.py         FastAPI app + the /v1/chat/completions proxy endpoint
  config.py       Settings (env vars / .env)
  auth.py         Tenant identification via proxy API keys
  schemas.py      Request validation (pass-through, OpenAI-compatible)
  llm_client.py   Thin LiteLLM wrapper (non-streaming + streaming)
  optimize.py     Rule-based token/context optimizer (Phase 2)
  telemetry.py    Async, non-blocking telemetry persistence
  db.py           Async SQLAlchemy engine/session setup
  models.py       ORM model for the request_logs table
tests/            Passthrough + telemetry + optimizer behavior tests (mocked LiteLLM)
litellm-proxy/    Deployable LiteLLM Proxy Server gateway (virtual keys, budgets, Redis cache) - see litellm-proxy/README.md
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# Edit .env:
#  - set ANTHROPIC_API_KEY / OPENAI_API_KEY (your real provider keys - LiteLLM reads these)
#  - optionally set PROXY_API_KEYS to lock down who can call this proxy
```

Run the server:

```bash
uvicorn app.main:app --reload --port 8000
```

## Usage

Point your application's OpenAI client at this proxy instead of calling the
provider directly - the request/response shape is unchanged:

```bash
curl -s http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer sk-proxy-acme-123" \
  -d '{
        "model": "claude-3-5-sonnet-20241022",
        "messages": [{"role": "user", "content": "Say hello in 5 words."}]
      }'
```

Streaming (`"stream": true`) is also supported and emits standard
`text/event-stream` chunks; usage/cost telemetry is reconstructed from the
full stream once it completes.

### Authentication model

- The `Authorization: Bearer <key>` header sent to *this proxy* identifies the
  **tenant** (your customer) for usage attribution - it is validated against
  `PROXY_API_KEYS` and never forwarded upstream.
- The **real** provider credentials (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, ...)
  live server-side in this service's environment and are used by LiteLLM to
  authenticate with the provider.
- If `PROXY_API_KEYS` is left empty, the proxy runs in open/dev mode and
  attributes all traffic to a `"default"` tenant - convenient for local
  testing, not recommended for production.

### Telemetry

Every request (success or failure) produces one row in `request_logs`
containing: tenant, model requested/returned, provider, prompt/completion/total
tokens, computed cost (USD), latency (ms), status, optimizer mode/techniques/
savings (see [Token optimization](#token-optimization-phase-2) below), and
(optionally) the full request/response JSON bodies. This is the foundation
the next phases (dashboards, budgets, routing) will build on.

By default telemetry is stored in a local SQLite file
(`efficiency_resolver.db`). For production, set `DATABASE_URL` to a Postgres
DSN, e.g.:

```
DATABASE_URL=postgresql+asyncpg://user:password@host:5432/efficiency_resolver
```

## Testing

```bash
pytest -v
```

Tests mock the LiteLLM call boundary (`app.main.call_llm`) so they run fully
offline and deterministically assert both the client-facing response and the
telemetry row written to the database.

## Routing through the LiteLLM Proxy gateway

By default this service calls providers directly (as described above). To
instead route through a deployed [LiteLLM Proxy Server](litellm-proxy/)
gateway - gaining a shared Redis cache, centralized budgets, and virtual-key
management - set in `.env`:

```
LITELLM_PROXY_BASE_URL=https://<your-proxy>.up.railway.app
LITELLM_PROXY_API_KEY=sk-...   # a virtual key minted via the proxy's /key/generate, not its master key
```

Leaving both unset preserves today's direct-to-provider behavior exactly -
this is a non-breaking, opt-in change (see
[app/llm_client.py](app/llm_client.py)). See
[litellm-proxy/README.md](litellm-proxy/README.md) for how to deploy the
gateway itself and mint virtual keys.

## Token optimization (Phase 2)

[app/optimize.py](app/optimize.py) is the product's core optimization IP: a
rule-based, deterministic pass over the conversation's `messages` that tries
to reduce prompt tokens without changing the meaning of the conversation.
Two techniques, both safe by construction:

- **Whitespace normalization** - collapses redundant blank lines and runs of
  spaces/tabs inside string `content` fields.
- **Conversation-history windowing** - once a conversation has more than
  `OPTIMIZATION_MIN_MESSAGES` non-system messages, keeps only the most recent
  `OPTIMIZATION_HISTORY_WINDOW` of them (system messages are always kept,
  regardless of position), inserting a short synthetic note so the model
  knows history was trimmed rather than silently missing.

Controlled by `OPTIMIZATION_MODE` (see `.env.example`), one of:

| Mode | What's sent to the provider | What's logged |
|------|------------------------------|----------------|
| `off` | Client's original messages | Nothing - zero computation |
| `shadow` (default) | Client's original messages, unchanged | Hypothetical savings, as if it *had* been applied |
| `live` | The optimized messages | Real savings |

`shadow` is the recommended starting point: it proves out token/cost savings
against real traffic with zero risk to response quality, before flipping any
tenant over to `live`. Every request logs the optimizer's mode, which
techniques (if any) fired, and - regardless of mode -
`tokens_before_optimization` / `tokens_after_optimization` / `tokens_saved` /
`cost_saved_usd` on its `request_logs` row, so shadow-mode value is visible
immediately without touching production behavior.

In shadow mode you can compare both prompt texts side-by-side:
`request_payload.messages` is what was actually sent (the client's original),
and `optimized_messages` is the reduced version the optimizer computed
(never sent until you switch to `live`).

Important: shadow mode on the server only makes **one** provider call (the
unoptimized prompt), so `prompt_tokens` in telemetry is only the unoptimized
bill. The `tokens_before` / `tokens_after` columns are local tokenizer
*estimates*. To compare **actual provider-billed** prompt tokens for both
versions side-by-side, use
[scripts/optimizer_compare_actual.py](scripts/optimizer_compare_actual.py)
(two real calls).

### Trying it locally

**Offline, no API keys needed** - [scripts/optimizer_demo.py](scripts/optimizer_demo.py)
runs the optimizer directly on a conversation and prints the input, the
before/after token counts for every mode, and exactly what `live` mode would
send to the provider:

```bash
python3 scripts/optimizer_demo.py                              # built-in example
python3 scripts/optimizer_demo.py --prompt "Hello   there\n\n\n\nhow are you?"  # a quick one-off prompt
python3 scripts/optimizer_demo.py --prompt "2+2?" --system "You are terse."     # with a system message
python3 scripts/optimizer_demo.py --messages my_convo.json      # a full conversation
python3 scripts/optimizer_demo.py --model gpt-4o-mini --min-messages 4 --history-window 2
```

`my_convo.json` is just a list of `{"role": ..., "content": ...}` objects.
`--messages` and `--prompt` are mutually exclusive; without either, the
built-in example conversation is used. For `shadow` and `live`, the demo
prints both **SENT TO PROVIDER** and **OPTIMIZED** message lists so you can
diff them without flipping modes.

**Actual billed tokens, both sides** - make two real provider calls and print
a side-by-side table of `prompt_tokens` for unoptimized vs optimized:

```bash
export LITELLM_PROXY_BASE_URL=https://litellm-proxy-production-6ac4.up.railway.app
export LITELLM_PROXY_API_KEY=sk-...   # a virtual key

python3 scripts/optimizer_compare_actual.py \
  --model gemini-flash-lite \
  --prompt "Write   a    haiku\n\n\n\nabout    tokens."
```

**Full round-trip with a real provider** - run the server locally and hit it
with `curl`, then inspect the `request_logs` row it produced:

```bash
OPTIMIZATION_MODE=live uvicorn app.main:app --reload --port 8000

curl -s http://localhost:8000/v1/chat/completions \
  -H "Authorization: Bearer sk-proxy-acme-123" \
  -d '{"model": "gpt-4o-mini", "messages": [...]}'
```

The response is the real provider output; the corresponding `request_logs`
row (SQLite by default - open `efficiency_resolver.db` with any SQLite
browser, or query it with `sqlite3`/the ORM) has `optimization_mode`,
`optimization_techniques`, `tokens_before_optimization`,
`tokens_after_optimization`, `tokens_saved`, `cost_saved_usd`, and
`optimized_messages` alongside the actual `prompt_tokens` the provider
billed for. In shadow mode, compare `request_payload["messages"]`
(unoptimized, what was sent) vs `optimized_messages` (what would have
been sent in live).

## Notes / next steps

- Tables are created automatically on startup (`Base.metadata.create_all`) for
  simplicity; adopt Alembic migrations before this schema needs to evolve in
  production.
- Cost is computed via `litellm.completion_cost`; if a model/provider isn't in
  LiteLLM's pricing map, `cost_usd` is stored as `NULL` rather than failing
  the request.
- This is intentionally a pure passthrough today - no caching, retries, or
  routing - so telemetry reflects exactly what your provider is doing.
