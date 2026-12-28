#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_FILE="${TYLER_ENV_FILE:-$ROOT_DIR/.env.production}"
COMPOSE_FILE="$ROOT_DIR/docker-compose.prod.yml"
BACKUP_DIR="${TYLER_BACKUP_DIR:-$ROOT_DIR/backups}"

if [[ ! -r "$ENV_FILE" ]]; then
	printf 'Environment file is missing or unreadable: %s\n' "$ENV_FILE" >&2
	exit 2
fi
command -v docker >/dev/null || { echo "Docker is required for backups." >&2; exit 2; }
mkdir -p -- "$BACKUP_DIR"
chmod 0700 "$BACKUP_DIR"
umask 0077

timestamp="$(date -u +%Y%m%dT%H%M%SZ)"
archive="$BACKUP_DIR/tyler-postgres-$timestamp.dump"
temporary="$(mktemp "$BACKUP_DIR/.tyler-postgres-$timestamp.XXXXXX")"
trap 'rm -f -- "$temporary"' EXIT

docker compose --env-file "$ENV_FILE" -f "$COMPOSE_FILE" exec -T db \
	sh -ec 'pg_dump --format=custom --no-owner --username "$POSTGRES_USER" "$POSTGRES_DB"' \
	> "$temporary"

# Parse the archive in PostgreSQL's own image before publishing it as a backup.
docker compose --env-file "$ENV_FILE" -f "$COMPOSE_FILE" exec -T db \
	pg_restore --list < "$temporary" > /dev/null

mv -- "$temporary" "$archive"
trap - EXIT
sha256sum "$archive" > "$archive.sha256"
printf 'Verified PostgreSQL backup: %s\n' "$archive"
