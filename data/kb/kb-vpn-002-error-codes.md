---
doc_id: KB-VPN-002
title: VPN error codes
category: vpn
version: "2.4"
effective_date: 2025-09-01
status: current
source: synthetic
---

# VPN error codes

Kestrel Connect shows an error code when a connection fails. Find your code below and follow the steps in order.

## VPN-401: Sign-in failed

**Cause:** wrong username or password, or you changed your password recently and the client still uses the old saved one.

1. In Kestrel Connect, click **Sign out** to clear the saved credentials.
2. Sign in again with your current company password.
3. If you changed your password in the last 10 minutes, wait for it to sync and try again.
4. After 5 failed attempts the VPN shows `VPN-429`.

## VPN-403: Access denied

**Cause:** your password is correct, but your account or device is not allowed to use the VPN. Common reasons:

- Your account is not in the `VPN-Users` group (contractors, people who changed department).
- MFA is not enrolled on your account.
- Your laptop failed the device check: operating system updates are missing or disk encryption is off.
- You are using a personal computer.

**Fix:**

1. Make sure MFA is enrolled (KB-PWD-004).
2. Install all pending operating system updates and restart the laptop.
3. Try again from a company laptop.
4. If you still see `VPN-403`, ask your manager to approve VPN access, or create a ticket with category **VPN** and include the code `VPN-403`.

## VPN-408: Connection timed out

**Cause:** the network you are on blocks VPN traffic. This often happens on hotel, airport or café Wi-Fi that has a login page (captive portal).

1. Open a web browser and accept the Wi-Fi terms page first.
2. Connect again.
3. If it still times out, use a phone hotspot instead.

Kestrel Connect needs outbound UDP port 4501 or TCP port 443.

## VPN-429: Too many attempts

**Cause:** 5 failed sign-ins within 10 minutes. The VPN blocks new attempts from your account for 15 minutes. This VPN block does not lock your company account; see KB-PWD-005 for account lockout.

**Fix:** wait 15 minutes, then sign in once with the correct password.

## VPN-502: Gateway unavailable

**Cause:** the VPN gateway is down or under maintenance.

**Fix:** check the service status page. Do not reinstall the client; it will not help. If the status page shows no outage and the error lasts more than 30 minutes, create a ticket with category **VPN**.
