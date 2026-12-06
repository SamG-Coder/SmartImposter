#!/bin/bash
# engine_run.sh <stage folder> <engine exe> <engine arguments...>
# Runs the engine from a private staging folder, one engine at a time on this machine: a lock
# folder is the turnstile (mkdir is atomic), and no run starts while another engine is up,
# the owner's own window included ("an engine" is any program started from a D:\SmartImposter*
# folder, see engine_up.sh).
stage=$1; exe=$2; shift 2
lock=/d/SmartImposter-engine.lock
up=/d/SmartImposter/.claude/engine-lock/engine_up.sh
while true; do
    if mkdir "$lock" 2>/dev/null; then
        if bash "$up"; then rmdir "$lock"; else break; fi
    fi
    # (a lock left behind by a run that died: it is over 30 minutes old and nothing is running)
    if [ -d "$lock" ] && [ -n "$(find "$lock" -maxdepth 0 -mmin +30 2>/dev/null)" ] && ! bash "$up"; then rmdir "$lock" 2>/dev/null; fi
    sleep 3
done
trap 'rmdir "$lock" 2>/dev/null' EXIT
cd "$stage" || exit 1
"$exe" "$@"
echo "engine exit $?"
