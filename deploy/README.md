# TYLER production deployment

This deployment runs PostgreSQL, Redis-backed rate limiting, a one-shot Alembic migration job, the FastAPI backend, and Caddy. Only Caddy publishes host ports. Caddy obtains and renews HTTPS certificates and proxies HTTP and WebSocket traffic to the backend.

## Requirements and first setup

Use a Linux host with Docker Engine and the Docker Compose plugin. Point the deployment domain's DNS A/AAAA records to that host and allow inbound TCP ports 80 and 443 (plus UDP 443 for HTTP/3). Keep the production secret directory and database volume on protected storage.

From the repository root:

1. Copy `deploy/.env.production.example` to `.env.production` and set `TYLER_DOMAIN`, `FRONTEND_URL`, and `CORS_ORIGINS`. If `172.30.0.0/24` overlaps another Docker or host network, choose a free subnet and update `TYLER_DOCKER_SUBNET`, `TYLER_CADDY_IP`, and `TRUSTED_PROXIES` consistently.
2. Run `python3 deploy/create-production-secrets.py`. It creates five random, file-backed secrets under `.secrets/`, refuses to overwrite existing files, and never prints secret values.
3. Validate and start the stack with `deploy/deploy-production.sh`. The script checks the Compose configuration, builds the images, starts PostgreSQL and Redis, applies migrations, starts the API and proxy, then checks `https://<domain>/ready`.

The API requires strong `SECRET_KEY` and `MEMORY_ENCRYPTION_KEY` values. The helper generates a URL-safe JWT key and a Fernet-compatible memory key. PostgreSQL initialization creates a separate application role; Alembic and the API use that role. The PostgreSQL administrator password is only used by the database container.

The init script runs only when PostgreSQL initializes an empty data directory. When adopting an existing database volume, preserve it and create/grant the application role through a reviewed database migration procedure before deploying. Never remove the `postgres_data` volume to resolve an upgrade issue.

## Health, logs, and operations

`/health` reports API liveness. `/ready` checks PostgreSQL connectivity and returns HTTP 503 if the database is unavailable. Compose health checks monitor PostgreSQL, Redis, the API readiness endpoint, and Caddy configuration. Container logs use Docker's JSON log driver with a 10 MB file limit and five retained files; application logs include request IDs and redact common secret patterns.

Use `docker compose --env-file .env.production -f docker-compose.prod.yml ps` for service health and `docker compose --env-file .env.production -f docker-compose.prod.yml logs --tail=200 backend caddy db redis` to inspect recent logs. The backend and database are not published directly to the host. Redis is private to the Compose network.

## Database backups

`deploy/backup-postgres.sh` creates a custom-format PostgreSQL dump, validates its archive table of contents, and writes a SHA-256 checksum. The default destination is `backups/`; set `TYLER_BACKUP_DIR` to a protected mount on separate storage. The script never deletes older backups.

For daily backups on Linux, edit `deploy/tyler-backup.service` to match the install directory and backup mount, then install and enable the service and timer:

```sh
sudo install -m 0644 deploy/tyler-backup.service /etc/systemd/system/tyler-backup.service
sudo install -m 0644 deploy/tyler-backup.timer /etc/systemd/system/tyler-backup.timer
sudo systemctl daemon-reload
sudo systemctl enable --now tyler-backup.timer
```

Confirm the schedule with `systemctl list-timers tyler-backup.timer`, inspect each run with `journalctl -u tyler-backup.service`, and copy backups off the deployment host. Before a recovery, verify the checksum with `sha256sum -c <backup>.sha256` and restore to a separate PostgreSQL instance first. Recovery into the live database is a planned maintenance operation and must not be run casually.

## Upgrade procedure

Review the migration and application changes, place a verified backup off-host, then run `deploy/deploy-production.sh`. The migration job must complete before the API starts. If it fails, inspect `docker compose ... logs migrate` and fix the migration; do not delete the database volume. Schema downgrades are not part of routine deployment recovery.

## Local validation limits

This repository environment does not have Docker or the Compose plugin installed. The deployment files and scripts are prepared, but a clean Docker build, Compose validation, HTTPS certificate issuance, and live backup/restore exercise still need to run on a Docker host with a real DNS name.
