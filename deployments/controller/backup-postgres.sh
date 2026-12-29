#!/usr/bin/env bash
set -euo pipefail

ENV_FILE="/etc/matrixflow/service-desktop.env"
COMPOSE_DIR="/opt/MatrixFlow/experiments/service_desktop"
BACKUP_DIR="/srv/matrixflow/backups"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"

if [[ ! -f "$ENV_FILE" ]]; then
  echo "Missing $ENV_FILE" >&2
  exit 1
fi
mkdir -p "$BACKUP_DIR"
chmod 0700 "$BACKUP_DIR"
umask 077
cd "$COMPOSE_DIR"
docker compose --env-file "$ENV_FILE" exec -T db sh -c 'pg_dump -U "$POSTGRES_USER" -d "$POSTGRES_DB" -Fc' > "$BACKUP_DIR/matrixflow-postgres-$STAMP.dump"
test -s "$BACKUP_DIR/matrixflow-postgres-$STAMP.dump"
find "$BACKUP_DIR" -type f -name 'matrixflow-postgres-*.dump' -mtime +14 -delete
echo "DATABASE_BACKUP_CREATED $BACKUP_DIR/matrixflow-postgres-$STAMP.dump"
