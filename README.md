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
  telemetry.py    Async, non-blocking telemetry persistence
  db.py           Async SQLAlchemy engine/session setup
  models.py       ORM model for the request_logs table
tests/            Passthrough + telemetry behavior tests (mocked LiteLLM)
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
tokens, computed cost (USD), latency (ms), status, and (optionally) the full
request/response JSON bodies. This is the foundation the next phases
(dashboards, budgets, routing/optimization) will build on.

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

## Notes / next steps

- Tables are created automatically on startup (`Base.metadata.create_all`) for
  simplicity; adopt Alembic migrations before this schema needs to evolve in
  production.
- Cost is computed via `litellm.completion_cost`; if a model/provider isn't in
  LiteLLM's pricing map, `cost_usd` is stored as `NULL` rather than failing
  the request.
- This is intentionally a pure passthrough today - no caching, retries, or
  routing - so telemetry reflects exactly what your provider is doing.
