"""Application configuration, loaded from environment variables / .env file."""

from functools import lru_cache

from dotenv import load_dotenv
from pydantic_settings import BaseSettings, SettingsConfigDict

# Pydantic Settings below only populates the fields declared on `Settings`.
# Provider credentials (OPENAI_API_KEY, ANTHROPIC_API_KEY, ...) aren't part of
# our config model - they're read directly from `os.environ` by LiteLLM - so
# we also need to load `.env` into the process environment explicitly here.
load_dotenv()


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Telemetry database. Defaults to a local SQLite file for zero-config dev.
    database_url: str = "sqlite+aiosqlite:///./efficiency_resolver.db"

    # Comma-separated "tenant_name:proxy_api_key" pairs used to authenticate
    # clients calling *this* proxy. Never forwarded to the upstream LLM provider.
    proxy_api_keys: str = ""

    # Whether to persist request/response bodies alongside the metrics.
    log_request_body: bool = True
    log_response_body: bool = True

    app_name: str = "Efficiency Resolver"

    # If set, route completions through a deployed LiteLLM Proxy Server
    # (virtual keys, budgets, shared Redis cache) instead of calling provider
    # SDKs directly. Opt-in and non-breaking: unset means today's behavior
    # (direct provider calls via the LiteLLM SDK) is unchanged.
    litellm_proxy_base_url: str | None = None
    litellm_proxy_api_key: str | None = None

    # Phase 2: rule-based token/context optimizer (see app/optimize.py).
    # "off" skips it entirely; "shadow" (default) computes and logs the
    # savings it *would* produce without changing what's sent to the
    # provider; "live" actually sends the reduced messages.
    optimization_mode: str = "shadow"

    # History windowing only kicks in once a conversation has more than this
    # many non-system messages...
    optimization_min_messages: int = 12
    # ...in which case only the most recent this-many non-system messages
    # are kept (plus all system messages, always).
    optimization_history_window: int = 8

    @property
    def tenant_keys(self) -> dict[str, str]:
        """Map of proxy_api_key -> tenant_name, parsed from PROXY_API_KEYS."""
        mapping: dict[str, str] = {}
        for pair in self.proxy_api_keys.split(","):
            pair = pair.strip()
            if not pair or ":" not in pair:
                continue
            tenant, key = pair.split(":", 1)
            tenant, key = tenant.strip(), key.strip()
            if tenant and key:
                mapping[key] = tenant
        return mapping


@lru_cache
def get_settings() -> Settings:
    return Settings()
