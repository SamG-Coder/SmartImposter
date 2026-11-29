param(
    [string]$Cine = "cines/fly_to_planet.txt",
    # shortest time a frame stays on screen (ms). 16.667: real time at 60 fps (needs the frame rate:
    # DLSS performance at 1440p on an RTX 5080). More (33.4): every frame is held for two of the
    # recorder's, the take runs slower than real time, and tools/cine_post.py --paced drops the repeats.
    [string]$Pace = "16.667",
    [string]$Dlss = "performance",
    [string]$Profile = "SmartImposter Showcase",
    [string]$Exe = "target\release\smart_imposter.exe",
    [string]$Extra = ""
)
# Record a --cine sequence with OBS Studio, then cut it with tools/cine_post.py.
#
#   powershell -File tools/record_cine.ps1
#   python tools/cine_post.py "<the recording this prints>" captures/fly_to_planet.mp4
#
# Needs an OBS profile and scene collection both named $Profile: 2560x1440 at 60 fps, a Game
# Capture source of smart_imposter.exe, and the hotkeys Start Recording = Ctrl+Alt+Shift+F11,
# Stop Recording = Ctrl+Alt+Shift+F12 (the same set-up as tools/record_tour.ps1). The recording
# goes where that profile records to. The sequence is dark while its first frame streams in and
# dark again when it has ended: cine_post.py cuts the take out between the two.
$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
Add-Type @"
using System;
using System.Runtime.InteropServices;
public static class CineKeys {
    [DllImport("user32.dll")] public static extern void keybd_event(byte vk, byte scan, uint flags, UIntPtr extra);
    public static void Chord(byte key) {
        byte[] mods = { 0x11, 0x12, 0x10 }; // ctrl, alt, shift
        foreach (var m in mods) keybd_event(m, 0, 0, UIntPtr.Zero);
        keybd_event(key, 0, 0, UIntPtr.Zero);
        System.Threading.Thread.Sleep(120);
        keybd_event(key, 0, 2, UIntPtr.Zero);
        foreach (var m in mods) keybd_event(m, 0, 2, UIntPtr.Zero);
    }
}
"@
# where the profile records to
$ini = Get-ChildItem "$env:APPDATA\obs-studio\basic\profiles" -Directory | ForEach-Object { Join-Path $_.FullName "basic.ini" } |
    Where-Object { (Test-Path $_) -and (Select-String -Path $_ -Pattern "^Name=$([regex]::Escape($Profile))\s*$" -Quiet) } | Select-Object -First 1
if (-not $ini) { throw "no OBS profile named '$Profile'" }
$recDir = (Select-String -Path $ini -Pattern "^FilePath=(.*)$" | Select-Object -First 1).Matches[0].Groups[1].Value.Trim() -replace "/", "\"
"OBS profile '$Profile' records to $recDir"
$logDir = Join-Path $root "captures"
New-Item -ItemType Directory -Force $logDir | Out-Null
$before = @(Get-ChildItem $recDir -File -ErrorAction SilentlyContinue | ForEach-Object FullName)
$obsDir = "C:\Program Files\obs-studio\bin\64bit"
if (-not (Get-Process obs64 -ErrorAction SilentlyContinue)) {
    Remove-Item "$env:APPDATA\obs-studio\.sentinel\run_*" -Force -ErrorAction SilentlyContinue
}
$obsArgs = "--profile `"$Profile`" --collection `"$Profile`" --minimize-to-tray --disable-shutdown-check --disable-updater --disable-missing-files-check"
$obs = Start-Process -FilePath "$obsDir\obs64.exe" -WorkingDirectory $obsDir -ArgumentList $obsArgs -PassThru
Start-Sleep -Seconds 6
# the app first (game capture hooks it), then start recording
$app = Start-Process -FilePath (Join-Path $root $Exe) -WorkingDirectory $root `
    -ArgumentList "--cine $Cine --fullscreen --size 2560x1440 --dlss $Dlss --cine-pace $Pace $Extra" -PassThru `
    -RedirectStandardOutput (Join-Path $logDir "cine_run.log") -RedirectStandardError (Join-Path $logDir "cine_run.err")
Start-Sleep -Seconds 3
[CineKeys]::Chord(0x7A) # F11: start recording
Start-Sleep -Seconds 3
$rec = @(Get-ChildItem $recDir -File | Where-Object { $before -notcontains $_.FullName })
"recording: " + ($rec | ForEach-Object Name)
if ($rec.Count -eq 0) {
    "OBS did not start recording: stopping"
    Stop-Process -Id $app.Id -ErrorAction SilentlyContinue
}
$app.WaitForExit()
Start-Sleep -Seconds 2
[CineKeys]::Chord(0x7B) # F12: stop recording
Start-Sleep -Seconds 6
$rec = @(Get-ChildItem $recDir -File | Where-Object { $before -notcontains $_.FullName })
$rec | ForEach-Object { "{0} {1:N0} MB" -f $_.FullName, ($_.Length / 1MB) }
Select-String -Path (Join-Path $logDir "cine_run.log") -Pattern "^cine:|^      " | ForEach-Object Line
# close OBS normally (the recording is already stopped), forced only if it hangs
& taskkill.exe /PID $obs.Id | Out-Null
if (-not $obs.WaitForExit(20000)) {
    Stop-Process -Id $obs.Id -Force -ErrorAction SilentlyContinue
    Remove-Item "$env:APPDATA\obs-studio\.sentinel\run_*" -Force -ErrorAction SilentlyContinue
    "OBS had to be forced closed"
}
