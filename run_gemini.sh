#!/bin/sh
# Usage: GEMINI_API_KEY=... ./run_gemini.sh <workspace> "<issue>"
export AI_API_KEY="${GEMINI_API_KEY:?Set GEMINI_API_KEY first}"
export AI_BASE_URL="https://generativelanguage.googleapis.com/v1beta/openai/"
export AI_MODEL="${AI_MODEL:-gemini-3.5-flash-lite}"
exec "$(dirname "$0")/.venv/bin/ai-harness" --workspace "$1" --issue "$2"
