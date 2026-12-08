#!/usr/bin/env bash
# Wait until no process whose argv starts with the given words is running.
#
#   scripts/wait_for_argv.sh colmap mapper
#
# Matches argv[0] (basename) and argv[1] exactly via `ps -o args=` + awk. Never use
# `pgrep -f "colmap mapper"`: it also matches the shell that launched the job (its own
# command line contains the text), so a waiter like this one can wait on itself forever.
set -euo pipefail
[ $# -ge 1 ] || { echo "usage: $0 PROG [ARG1]" >&2; exit 2; }
prog="$1"; arg1="${2:-}"; poll="${POLL:-30}"
while :; do
  n=$(ps -eo pid=,args= | awk -v me="$$" -v p="$prog" -v a="$arg1" '
        $1 == me { next }
        { n = split($2, parts, "/"); base = parts[n] }
        base == p && (a == "" || $3 == a) { c++ }
        END { print c + 0 }')
  [ "$n" -eq 0 ] && exit 0
  echo "$(date +%FT%T) waiting: $n process(es) '$prog${arg1:+ $arg1}'" >&2
  sleep "$poll"
done
