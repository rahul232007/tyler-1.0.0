#!/bin/sh
set -eu

app_password=$(cat "$TYLER_APP_DB_PASSWORD_FILE")
if [ -z "$app_password" ]; then
	echo "The TYLER application database password file is empty." >&2
	exit 1
fi

psql \
	--username "$POSTGRES_USER" \
	--dbname "$POSTGRES_DB" \
	--set ON_ERROR_STOP=1 \
	--set app_role="$TYLER_APP_USER" \
	--set app_password="$app_password" \
	--set db_name="$POSTGRES_DB" <<'SQL'
CREATE ROLE :"app_role" LOGIN PASSWORD :'app_password';
GRANT CONNECT ON DATABASE :"db_name" TO :"app_role";
GRANT USAGE, CREATE ON SCHEMA public TO :"app_role";
SQL
