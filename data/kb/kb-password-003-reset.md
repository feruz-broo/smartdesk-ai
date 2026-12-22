---
doc_id: KB-PWD-003
title: Resetting your password
category: passwords
version: "2.1"
effective_date: 2025-01-15
status: current
source: synthetic
---

# Resetting your password

## Self-service reset

1. Open `reset.kestrel.example` on any device.
2. Enter your company email address.
3. Approve the MFA prompt in your authenticator app.
4. Enter a new password that follows the password policy (KB-PWD-002).
5. Sign in again on all your devices with the new password.

The help desk and the IT assistant **cannot** reset passwords in chat. Use the self-service page or the steps below.

## If you cannot use MFA

If you lost your phone or never set up MFA, contact the help desk at extension 4357. Your identity is checked in person at the IT desk, or in a video call together with your manager. You then receive a temporary password that must be changed at first sign-in.

## Error codes on the reset page

| Code | Meaning | What to do |
|---|---|---|
| PWD-001 | Account is locked | Wait 30 minutes, or reset your password here: a reset also unlocks the account |
| PWD-002 | Password is on the leaked or common list | Choose a different passphrase |
| PWD-003 | Password was used before | You cannot reuse your last 10 passwords |
| PWD-004 | Password too short | Use at least 14 characters |

## After a reset

Update the password everywhere it is saved, or the old password will lock your account again:

- KR-Corp Wi-Fi on every device: forget the network and reconnect (KB-WIFI-001).
- Outlook on laptop and phone (`MAIL-AUTH-01` in KB-EMAIL-003).
- Kestrel Connect: sign out and sign in (`VPN-401` in KB-VPN-002).
