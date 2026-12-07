#!/usr/bin/env bash
# Local setup for the labs: a virtual environment with labkit's dependency.
#
#   bash labs/_kit/setup.sh                      # creates .venv at the repo root
#   bash labs/_kit/setup.sh --with-ollama qwen3:4b   # also pulls a local model
#
# It never installs Ollama itself and never asks for or stores API keys.
set -euo pipefail

KIT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${KIT_DIR}/../.." && pwd)"
VENV_DIR="${REPO_DIR}/.venv"
OLLAMA_MODEL=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --with-ollama)
      OLLAMA_MODEL="${2:-}"
      if [[ -z "${OLLAMA_MODEL}" ]]; then
        echo "usage: $0 [--with-ollama <model>]   e.g. --with-ollama qwen3:4b" >&2
        exit 2
      fi
      shift 2
      ;;
    -h|--help)
      sed -n '2,7p' "$0"
      exit 0
      ;;
    *)
      echo "unknown option: $1" >&2
      exit 2
      ;;
  esac
done

PYTHON="${PYTHON:-python3}"
if ! "${PYTHON}" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)'; then
  echo "Python 3.10 or newer is required (found: $("${PYTHON}" --version 2>&1))." >&2
  exit 1
fi

if [[ ! -d "${VENV_DIR}" ]]; then
  echo "Creating ${VENV_DIR}"
  "${PYTHON}" -m venv "${VENV_DIR}"
fi
"${VENV_DIR}/bin/python" -m pip install --quiet --upgrade pip
"${VENV_DIR}/bin/python" -m pip install --quiet -r "${KIT_DIR}/requirements.txt"
echo "Installed labkit's requirements into ${VENV_DIR}"

if [[ -n "${OLLAMA_MODEL}" ]]; then
  if ! command -v ollama >/dev/null 2>&1; then
    echo "Ollama is not installed. Install it from https://ollama.com, then rerun" >&2
    echo "  bash labs/_kit/setup.sh --with-ollama ${OLLAMA_MODEL}" >&2
    exit 1
  fi
  ollama pull "${OLLAMA_MODEL}"
fi

cat <<EOF

Next steps:
  source "${VENV_DIR}/bin/activate"
  cd labs/<lab folder> && pip install -r requirements.txt
  python3 -c 'import sys; sys.path.insert(0, "../_kit"); import labkit; labkit.doctor()'

No backend yet? Either run Ollama locally, or export a free GEMINI_API_KEY
(https://aistudio.google.com/apikey). See labs/_kit/README.md.
EOF
