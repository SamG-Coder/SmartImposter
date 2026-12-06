#!/bin/bash
# engine_up.sh: exit 0 if an engine is running on this machine, 1 if none is.
# An engine is any program started from a D:\SmartImposter* folder, whatever its file is called
# (build scripts and test programs under \build\ and \deps\ aside), so a renamed copy counts.
tasklist | grep -qi smart_imposter && exit 0
n=$(powershell -NoProfile -Command "@(Get-CimInstance Win32_Process | Where-Object { \$_.ExecutablePath -like 'D:\SmartImposter*' -and \$_.ExecutablePath -notmatch '\\(deps|build)\\' }).Count" 2>/dev/null | tr -d '\r ')
[ -n "$n" ] && [ "$n" != "0" ]
