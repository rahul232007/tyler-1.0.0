"""Create file-backed secrets for the production Compose deployment."""

from __future__ import annotations

import base64
import os
import secrets
from pathlib import Path
from urllib.parse import quote


ROOT = Path(__file__).resolve().parents[1]
ENV_FILE = ROOT / ".env.production"
SECRET_DIR = ROOT / ".secrets"


def read_compose_values() -> dict[str, str]:
    if not ENV_FILE.is_file():
        raise SystemExit("Copy deploy/.env.production.example to .env.production first.")
    values: dict[str, str] = {}
    for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip().strip("\"'")
    return values


def write_secret(name: str, value: str) -> None:
    path = SECRET_DIR / name
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o400)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as secret_file:
            secret_file.write(value)
            secret_file.write("\n")
    except Exception:
        path.unlink(missing_ok=True)
        raise
    if os.name == "posix":
        path.chmod(0o444)


def main() -> None:
    config = read_compose_values()
    SECRET_DIR.mkdir(mode=0o700, parents=True, exist_ok=True)
    if os.name == "posix":
        SECRET_DIR.chmod(0o700)
    if any(SECRET_DIR.iterdir()):
        raise SystemExit(
            f"{SECRET_DIR} already contains files. Review them and back them up; "
            "this helper never overwrites existing secrets."
        )

    admin_password = secrets.token_urlsafe(40)
    app_password = secrets.token_urlsafe(40)
    app_user = config.get("POSTGRES_APP_USER", "tyler_app")
    database = config.get("POSTGRES_DB", "tyler")
    database_url = (
        f"postgresql+asyncpg://{quote(app_user, safe='')}:{quote(app_password, safe='')}"
        f"@db:5432/{quote(database, safe='')}"
    )
    memory_key = base64.urlsafe_b64encode(secrets.token_bytes(32)).decode("ascii")

    secrets_to_write = {
        "postgres_admin_password": admin_password,
        "postgres_app_password": app_password,
        "database_url": database_url,
        "secret_key": secrets.token_urlsafe(48),
        "memory_encryption_key": memory_key,
    }
    try:
        for name, value in secrets_to_write.items():
            write_secret(name, value)
    except FileExistsError as exc:
        raise SystemExit(
            "A secret file appeared while generating credentials; no existing file was overwritten."
        ) from exc

    print(f"Created {len(secrets_to_write)} secret files in {SECRET_DIR}.")
    print("Secret values were not printed. Keep the .secrets directory off source control and back it up securely.")


if __name__ == "__main__":
    main()
