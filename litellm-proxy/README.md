# LiteLLM Proxy Gateway

This is the "gateway" layer in the hybrid architecture: a deployment of
[LiteLLM's Proxy Server](https://docs.litellm.ai/docs/simple_proxy) sitting
between the FastAPI service (`../app`) and the actual model providers. It
absorbs virtual-key issuance, per-key budgets, provider passthrough, and -
most importantly - the shared Redis cache layer, so we don't build those
from scratch.

```
FastAPI service --> LiteLLM Proxy Server --> Provider (OpenAI/Anthropic/...)
                          |
                     Postgres (keys, budgets, spend logs)
                          |
                        Redis (shared cache)
```

## Files

- `config.yaml` - model list (provider passthrough), cache settings, Postgres/master-key wiring
- `Dockerfile` - pins `ghcr.io/berriai/litellm` to a specific release tag and bakes in `config.yaml`
- `test_streaming.py` - standalone script confirming the deployed proxy streams responses correctly

## Deploying on Railway

1. Create a Railway project; add **Postgres** and **Redis** plugins (`railway add --database postgres`, `railway add --database redis`)
2. Create an empty service for the proxy: `railway add --service litellm-proxy`
3. Set env vars on that service (values from your own secrets, never commit these):
   - `OPENAI_API_KEY`, `ANTHROPIC_API_KEY` - provider credentials
   - `DATABASE_URL=${{Postgres.DATABASE_URL}}` - reference to the Postgres plugin
   - `REDIS_URL=${{Redis.REDIS_URL}}` - reference to the Redis plugin
   - `LITELLM_MASTER_KEY` - a generated admin secret (e.g. `openssl rand -hex 24`), used only to mint virtual keys - never hand this to clients
4. Deploy: `railway up ./litellm-proxy --path-as-root --service litellm-proxy`
5. Generate a public domain: `railway domain --service litellm-proxy --port 4000`
6. Confirm it's up: `curl https://<your-domain>/health/liveliness`

## Generating virtual keys

Use the master key (never the provider keys) to mint scoped keys with budgets:

```bash
curl -s https://<your-domain>/key/generate \
  -H "Authorization: Bearer $LITELLM_MASTER_KEY" \
  -H "Content-Type: application/json" \
  -d '{
        "key_alias": "founder_reza",
        "max_budget": 20,
        "budget_duration": "30d"
      }'
```

Repeat per founder/customer-org as needed. The response's `key` field
(`sk-...`) is what gets handed out - set it as `LITELLM_PROXY_API_KEY` on
whichever service is calling through the gateway.

## Verifying streaming

```bash
export LITELLM_PROXY_BASE_URL=https://<your-domain>
export LITELLM_PROXY_VIRTUAL_KEY=sk-...   # a key from /key/generate

python test_streaming.py gpt-4o-mini
```

This confirms chunks arrive incrementally (not buffered as a single response)
and prints the assembled text plus timing.

## Verifying the cache

Send the same request twice through the proxy (same model, same messages,
`stream` unset). The second call should be dramatically faster since it's
served from Redis instead of round-tripping to the provider - LiteLLM Proxy
also reports this via an `x-litellm-cache-hit` style indicator in the
response's hidden params / cache-control metadata.

## Enabling semantic caching (optional, later)

By default `config.yaml` uses exact-match Redis caching. To catch
differently-worded-but-equivalent prompts too, switch the `cache_params` block
to:

```yaml
cache_params:
  type: redis-semantic
  redis_semantic_cache_embedding_model: text-embedding-3-small
  similarity_threshold: 0.8
```

This adds an embedding-model call on cache lookups (extra cost/latency), so
weigh that against the savings for your traffic pattern before enabling it.

## Continuous deployment

This service is connected to GitHub (`main` branch of this repo) via the
Railway GitHub App - every push/merge to `main` triggers an automatic build
and deploy, using `rootDirectory: litellm-proxy` so the build context matches
this directory's `Dockerfile`. No manual `railway up` is needed for normal
changes; it's only useful for one-off local testing before a PR merges.
