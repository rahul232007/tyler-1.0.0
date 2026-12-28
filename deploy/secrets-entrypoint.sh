#!/bin/sh
set -eu

load_secret_file() {
	variable_name="$1"
	file_path="$2"
	[ -n "$file_path" ] || return 0
	if [ ! -r "$file_path" ]; then
		echo "Required secret file is not readable for ${variable_name}." >&2
		exit 1
	fi
	secret_value=$(cat "$file_path")
	if [ -z "$secret_value" ]; then
		echo "Required secret file is empty for ${variable_name}." >&2
		exit 1
	fi
	export "${variable_name}=${secret_value}"
}

load_secret_file DATABASE_URL "${DATABASE_URL_FILE:-}"
load_secret_file SECRET_KEY "${SECRET_KEY_FILE:-}"
load_secret_file MEMORY_ENCRYPTION_KEY "${MEMORY_ENCRYPTION_KEY_FILE:-}"

exec "$@"
