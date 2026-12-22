---
doc_id: KB-PWD-005
title: '"I cannot log in": account lockout FAQ'
category: passwords
version: "1.3"
effective_date: 2024-08-20
status: current
source: synthetic
---

# "I cannot log in": account lockout FAQ

"I cannot log in" can mean different problems. First find out **which system** fails and **what message** you see.

## Which system?

| System | Typical message | Where to look |
|---|---|---|
| Windows or Mac sign-in | "Your account has been locked" | This page |
| Email (Outlook) | `MAIL-AUTH-01` | KB-EMAIL-003 |
| VPN (Kestrel Connect) | `VPN-401`, `VPN-403` or `VPN-429` | KB-VPN-002 |
| Wi-Fi | `WIFI-102` | KB-WIFI-002 |
| Password reset page | `PWD-001` to `PWD-004` | KB-PWD-003 |

## Why was my account locked?

After **5** failed sign-in attempts your account is locked for **15 minutes**. The most common reason is an old password saved on another device, for example a phone that keeps trying KR-Corp Wi-Fi or email in the background.

## How do I unlock it?

1. Wait until the lock time has passed, or reset your password at `reset.kestrel.example`. A reset also unlocks the account.
2. Update the password on all devices (see "After a reset" in KB-PWD-003).

## I forgot my password

Use self-service reset (KB-PWD-003). The help desk cannot tell you your password.

## It still does not work

Create a ticket in category **Passwords**. Include the system, the exact error message or code, and the time. Never include your password in the ticket.
