# FallCam — the iPhone side of the demo

A tiny native app: back camera (~15 images/s), microphone (16 kHz) and speaker, sent to the Mac
over the local network. No certificate to install: it talks plain `ws://` to the Mac, which the
browser could not do (Safari only allows the camera on HTTPS).

## Install on the camera iPhone (once, ~10 min, from any Mac with Xcode)

1. `open project2/ios/FallCam/FallCam.xcodeproj` (regenerate with `xcodegen generate` if needed).
2. Xcode > Settings > Accounts: add your Apple ID (a free account is enough).
3. Target FallCam > Signing & Capabilities: Team = your Personal Team. If the bundle id is taken,
   change `org.fallalert.FallCam` to something unique.
4. Plug the iPhone in, unlock it, pick it as the run destination, press Run.
   - First time only: on the iPhone, Settings > Privacy & Security > Developer Mode > On (restart).
   - First launch only: Settings > General > VPN & Device Management > your Apple ID > Trust.
5. A free account's app works for 7 days: install it at most a few days before the demo.

## Use

1. Mac: `cd project2 && ../.venv/bin/python -m fallagent --app` prints
   `FallCam app: type  <Mac-name>.local:8765`.
2. iPhone (on the same network, e.g. its own Personal Hotspot with the Mac connected): open FallCam,
   type that **name** (not a 192.0.0.x address), press Start, allow camera, microphone and local network.

An iPhone Personal Hotspot can be IPv6-only (seen on 7 Dec 2026): each device then gets a 192.0.0.x
IPv4 address that is private to it, so another device cannot be reached by IPv4. The Mac's Bonjour
name (`scutil --get LocalHostName` + `.local`) resolves to its IPv6 address and works; the server
listens on IPv6 and IPv4.
3. Mac: console at `http://localhost:8765/console`.
