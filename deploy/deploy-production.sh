#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_FILE="${TYLER_ENV_FILE:-$ROOT_DIR/.env.production}"
COMPOSE_FILE="$ROOT_DIR/docker-compose.prod.yml"

if [[ ! -r "$ENV_FILE" ]]; then
	printf 'Environment file is missing or unreadable: %s\n' "$ENV_FILE" >&2
	exit 2
fi
command -v docker >/dev/null || { echo "Docker is required for deployment." >&2; exit 2; }

compose=(docker compose --env-file "$ENV_FILE" -f "$COMPOSE_FILE")
"${compose[@]}" config --quiet
"${compose[@]}" up --build --detach
"${compose[@]}" ps

domain="$(sed -n 's/^TYLER_DOMAIN=//p' "$ENV_FILE" | tail -n 1 | tr -d "'\"")"
if [[ -z "$domain" ]]; then
	echo "TYLER_DOMAIN is missing from .env.production." >&2
	exit 2
fi
curl --fail --silent --show-error --retry 12 --retry-connrefused --retry-delay 5 \
	"https://$domain/ready"
printf '\nTYLER production endpoint is ready at https://%s\n' "$domain"
