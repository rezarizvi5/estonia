# Pinned to a specific release for reproducible deploys (avoid `:latest` /
# the deprecated `main-stable` tag in production - see
# https://docs.litellm.ai/docs/proxy/docker_image_security).
FROM ghcr.io/berriai/litellm:v1.95.0

WORKDIR /app

COPY config.yaml /app/config.yaml

EXPOSE 4000

# Keep the base image's own ENTRYPOINT (docker/prod_entrypoint.sh, which
# execs `litellm "$@"`); only override CMD with our args.
#
# We pin --port explicitly to 4000 instead of relying on LiteLLM's --port
# envvar="PORT" auto-binding: Railway injects its own dynamic $PORT (e.g.
# 8080) into every container, which would make LiteLLM listen on that port
# instead of 4000. But the service's public domain has a fixed "target port"
# (4000, matching EXPOSE above) configured separately in Railway - if the
# app binds somewhere else, Railway's health checks against the target port
# fail and it kills/restarts the container in a crash loop. Passing --port
# explicitly overrides the envvar default and keeps the bound port and the
# domain's target port in sync regardless of what Railway sets for $PORT.
CMD ["--config", "/app/config.yaml", "--port", "4000"]
