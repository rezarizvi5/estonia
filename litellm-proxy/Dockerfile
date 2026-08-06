# Pinned to a specific release for reproducible deploys (avoid `:latest` /
# the deprecated `main-stable` tag in production - see
# https://docs.litellm.ai/docs/proxy/docker_image_security).
FROM ghcr.io/berriai/litellm:v1.95.0

WORKDIR /app

COPY config.yaml /app/config.yaml

EXPOSE 4000

# Keep the base image's own ENTRYPOINT (docker/prod_entrypoint.sh, which
# execs `litellm "$@"`); only override CMD with our args. LiteLLM's --port
# flag is defined with `envvar="PORT"` (see litellm/proxy/proxy_cli.py), so it
# automatically binds to Railway's (or any PaaS's) injected $PORT without us
# needing to pass --port explicitly, and falls back to its 4000 default
# locally - no shell wrapping/env-substitution required.
CMD ["--config", "/app/config.yaml"]
