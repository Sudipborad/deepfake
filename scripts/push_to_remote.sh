#!/usr/bin/env bash
set -euo pipefail

# push_to_remote.sh
# Helper to commit and push the repository to a specified remote (supports token auth).
# Usage examples:
# 1) Non-interactive with token:
#    export GITHUB_TOKEN=ghp_xxx
#    ./scripts/push_to_remote.sh --remote https://github.com/Sudipborad/deepfake.git --branch master --message "Add CI scripts"
# 2) Interactive (will prompt for remote if missing):
#    ./scripts/push_to_remote.sh

REMOTE=""
BRANCH="master"
MSG="Auto commit: updated files"
FORCE_PUSH=0

print_help(){
  cat <<'EOF'
push_to_remote.sh

Options:
  --remote <url>      Remote repository URL (HTTPS)
  --branch <name>     Branch to push (default: master)
  --message <msg>     Commit message
  --force             Force push
  -h, --help          Show help

Environment:
  GITHUB_TOKEN: Optional. If set, the script will use it for HTTPS push authentication.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --remote) REMOTE="$2"; shift 2;;
    --branch) BRANCH="$2"; shift 2;;
    --message) MSG="$2"; shift 2;;
    --force) FORCE_PUSH=1; shift;;
    -h|--help) print_help; exit 0;;
    *) echo "Unknown arg: $1"; print_help; exit 1;;
  esac
done

# Ensure we're in repo root (script location assumed inside scripts/)
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/.." && pwd)
cd "$REPO_ROOT"

if [[ ! -d .git ]]; then
  echo "Error: this directory does not appear to be a git repository: $REPO_ROOT"
  exit 1
fi

# Add all changes
git add -A

# Commit if there are staged changes
if git diff --cached --quiet; then
  echo "No changes to commit."
else
  git commit -m "$MSG"
fi

# Configure remote if provided
if [[ -n "$REMOTE" ]]; then
  # Normalize remote name
  REMOTE_NAME="target"
  # If remote already exists with same URL, reuse name
  EXISTING=$(git remote -v | grep -F "$REMOTE" | awk '{print $1}' | head -n1 || true)
  if [[ -n "$EXISTING" ]]; then
    REMOTE_NAME="$EXISTING"
    echo "Using existing remote '$REMOTE_NAME' for URL: $REMOTE"
  else
    # Remove any existing 'target' remote and add fresh
    git remote remove target 2>/dev/null || true
    git remote add target "$REMOTE"
    REMOTE_NAME=target
    echo "Added remote '$REMOTE_NAME' -> $REMOTE"
  fi
else
  # If no remote specified, try to use 'origin' or prompt
  if git remote | grep -q '^origin$'; then
    REMOTE_NAME=origin
    REMOTE=$(git remote get-url origin)
    echo "No --remote specified, using 'origin' -> $REMOTE"
  else
    read -rp "No remote configured. Enter remote HTTPS URL to push to: " REMOTE
    git remote add target "$REMOTE"
    REMOTE_NAME=target
  fi
fi

# If GITHUB_TOKEN is set and the remote is an https GitHub URL, embed token
PUSH_URL="$REMOTE"
if [[ -n "${GITHUB_TOKEN:-}" && "$REMOTE" == https://github.com/* ]]; then
  # Remove any leading scheme
  # Embed token: https://<token>@github.com/owner/repo.git
  PUSH_URL="https://${GITHUB_TOKEN}@${REMOTE#https://}"
  echo "Using GITHUB_TOKEN for authentication (token not shown)."
fi

# Push
if [[ $FORCE_PUSH -eq 1 ]]; then
  echo "Force pushing branch $BRANCH to $REMOTE_NAME"
  git push --force "$PUSH_URL" "$BRANCH"
else
  echo "Pushing branch $BRANCH to $REMOTE_NAME"
  git push "$PUSH_URL" "$BRANCH"
fi

echo "Push complete."

# Remind user to remove token from environment if using one
if [[ -n "${GITHUB_TOKEN:-}" ]]; then
  echo "Note: GITHUB_TOKEN is still set in your environment. Unset it when finished: unset GITHUB_TOKEN"
fi
