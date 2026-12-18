#!/bin/bash
cd "$(dirname "$0")"
source ~/venvs/flakestorm/bin/activate

# export everything defined in .env.flakestorm (e.g. GOOGLE_API_KEY), with or without "export"
set -a
[ -f .env.flakestorm ] && source .env.flakestorm
set +a

# fall back to GEMINI_API_KEY from the project's main .env
if [ -z "$GOOGLE_API_KEY" ] && [ -f ../../.env ]; then
  GOOGLE_API_KEY=$(grep -E '^GEMINI_API_KEY=' ../../.env | head -1 | cut -d= -f2- | tr -d '"'"'"'\r')
  export GOOGLE_API_KEY
fi

export PYTHONPATH=.
python run_flakestorm.py run -c flakestorm.yaml "$@"
