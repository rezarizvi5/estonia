"""Tenant identification for the proxy.

Clients authenticate to *this* proxy with `Authorization: Bearer <proxy_api_key>`,
exactly like they would to OpenAI directly - so no client-side code changes are
needed beyond pointing `base_url` at this service. The proxy key is only used to
attribute usage to a tenant/customer for telemetry & billing purposes; it is
never forwarded upstream. Upstream provider credentials are configured
server-side via environment variables and read directly by LiteLLM.
"""

import logging

from fastapi import Header, HTTPException, status

from app.config import get_settings

logger = logging.getLogger(__name__)

_warned_open_mode = False


async def get_tenant(authorization: str | None = Header(default=None)) -> str:
    settings = get_settings()
    tenant_keys = settings.tenant_keys

    if not tenant_keys:
        global _warned_open_mode
        if not _warned_open_mode:
            logger.warning(
                "PROXY_API_KEYS is not configured - running in open/dev mode. "
                "All requests will be attributed to the 'default' tenant."
            )
            _warned_open_mode = True
        return "default"

    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or malformed Authorization header. Expected 'Bearer <api_key>'.",
        )

    api_key = authorization.split(" ", 1)[1].strip()
    tenant = tenant_keys.get(api_key)
    if tenant is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid API key.",
        )
    return tenant
