#!/usr/bin/env bash
# Install versioned 3x3 Fortress Git hooks (.githooks) and wire .git/hooks symlinks for wing doctor.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

chmod +x .githooks/pre-commit .githooks/pre-push scripts/hooks/agent_guard.py
git config core.hooksPath .githooks

if [[ -d .git/hooks ]]; then
  ln -sf ../../.githooks/pre-commit .git/hooks/pre-commit
  ln -sf ../../.githooks/pre-push .git/hooks/pre-push
fi

echo "Installed 3x3 Fortress Git hooks (core.hooksPath=.githooks + .git/hooks symlinks)."
