#!/usr/bin/env sh
# Installer for jailbreak-ai (https://github.com/51bodila/jailbreak-ai)
set -eu

REPO_URL="https://github.com/51bodila/jailbreak-ai.git"
TARGET_DIR="$HOME/jailbreak-ai"

# 1. Check git
if ! command -v git >/dev/null 2>&1; then
    printf 'Error: git is not installed.\n' >&2
    printf 'Install git first, then re-run this script:\n' >&2
    printf '  macOS:         brew install git\n' >&2
    printf '  Ubuntu/Debian: sudo apt-get update && sudo apt-get install -y git\n' >&2
    exit 1
fi

# 2. Check python3 (3.9+)
if ! command -v python3 >/dev/null 2>&1; then
    printf 'Error: python3 (3.9 or newer) is not installed.\n' >&2
    printf 'Install Python first, then re-run this script:\n' >&2
    printf '  macOS:         brew install python@3.12\n' >&2
    printf '  Ubuntu/Debian: sudo apt-get update && sudo apt-get install -y python3 python3-venv\n' >&2
    exit 1
fi

if ! python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 9) else 1)'; then
    py_ver=$(python3 -c 'import sys; print("%d.%d" % sys.version_info[:2])' 2>/dev/null || printf 'unknown')
    printf 'Error: Python 3.9 or newer is required (found %s).\n' "$py_ver" >&2
    printf 'Install a newer Python, then re-run this script:\n' >&2
    printf '  macOS:         brew install python@3.12\n' >&2
    printf '  Ubuntu/Debian: sudo apt-get update && sudo apt-get install -y python3 python3-venv\n' >&2
    exit 1
fi

# 3. Clone or update repository
if [ -d "$TARGET_DIR" ]; then
    if [ -d "$TARGET_DIR/.git" ]; then
        printf 'Updating existing repository in %s...\n' "$TARGET_DIR"
        git -C "$TARGET_DIR" pull --ff-only
    else
        printf 'Error: %s already exists and is not a git repository.\n' "$TARGET_DIR" >&2
        exit 1
    fi
else
    printf 'Cloning %s into %s...\n' "$REPO_URL" "$TARGET_DIR"
    git clone "$REPO_URL" "$TARGET_DIR"
fi

# 4. Print next steps
printf '\n'
printf '+--------------------------------------------------------------+\n'
printf '| jailbreak-ai is ready!                                       |\n'
printf '+--------------------------------------------------------------+\n'
printf '| Next commands:                                               |\n'
printf '|   cd "$HOME/jailbreak-ai"                                    |\n'
printf '|   python3 jb.py                 (pick a model for your PC)   |\n'
printf '|   python3 jb.py Qwen/Qwen3-1.7B (run directly on a model)    |\n'
printf '+--------------------------------------------------------------+\n'
