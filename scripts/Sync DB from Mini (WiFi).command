#!/bin/bash
# Sync DB from Mini — prefers the fast LAN path, then Bonjour, then Tailscale.
#
# Why this order: when you're home, the mini's LAN IP is a direct Wi-Fi/Ethernet
# hop (~full speed, the usual ~5 min). Bonjour (.local) is also LAN but depends on
# mDNS, which can hiccup. The Tailscale IP works when you're genuinely remote, but
# relays through a DERP server (~1 MB/s) if Tailscale can't make a direct path —
# that's the slow case we're avoiding by trying LAN first.
#
# If the mini's LAN IP ever changes, update the first CANDIDATE below. Best fix:
# give the mini a DHCP reservation in the router so 192.168.1.246 stays put.

set -uo pipefail

# --- locate the repo's sync script -------------------------------------------
REPO="$HOME/gpt-local-gemma"
SYNC="$REPO/scripts/sync_db_from_mini.sh"
if [[ ! -f "$SYNC" ]]; then
  SYNC="$(mdfind -name sync_db_from_mini.sh 2>/dev/null | head -1)"
fi
if [[ -z "${SYNC:-}" || ! -f "$SYNC" ]]; then
  echo "ERROR: can't find sync_db_from_mini.sh — edit REPO at the top of this file." >&2
  echo; echo "Press any key to close."; read -r -n 1 -s; exit 1
fi

# --- candidate SSH targets, fastest first ------------------------------------
CANDIDATES=(
  "jackpoormanmini4@192.168.1.246"          # 1) mini LAN IP  — direct, fastest when home
  "jackpoormanmini4@Jacks-Mac-mini.local"   # 2) Bonjour      — also LAN, needs mDNS
  "jackpoormanmini4@100.84.222.14"          # 3) Tailscale    — works remote (may relay)
)

# accept-new auto-trusts a first-seen host key (same mini each time) so the probe
# never hangs, and so the sync script's own BatchMode ssh won't trip on it later.
SSH_OPTS=(-o ConnectTimeout=4 -o BatchMode=yes -o StrictHostKeyChecking=accept-new)

PICK=""
for host in "${CANDIDATES[@]}"; do
  echo "→ trying $host ..."
  if ssh "${SSH_OPTS[@]}" "$host" true 2>/dev/null; then
    PICK="$host"
    echo "✓ reachable via $host — syncing over this path"
    break
  fi
done

if [[ -z "$PICK" ]]; then
  echo "✗ mini not reachable on any address (LAN, Bonjour, or Tailscale)." >&2
  echo "  Make sure the mini is awake and on the network, then try again." >&2
  echo; echo "Press any key to close."; read -r -n 1 -s; exit 1
fi

# --- run the real sync over the chosen path ----------------------------------
MINI_SSH="$PICK" "$SYNC"
status=$?

echo
if [[ $status -eq 0 ]]; then
  echo "✓ Sync complete."
else
  echo "✗ Sync exited with code $status — see messages above."
fi
echo "Press any key to close."
read -r -n 1 -s
exit $status
