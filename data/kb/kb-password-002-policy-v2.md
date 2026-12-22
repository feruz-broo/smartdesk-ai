---
doc_id: KB-PWD-002
title: Password policy (v2)
category: passwords
version: "2.0"
effective_date: 2025-01-15
status: current
supersedes: KB-PWD-001
source: synthetic
---

# Password policy (v2)

> Replaces KB-PWD-001 (v1).

## Password rules

- At least **14 characters**. A passphrase of several random words is recommended, for example four unrelated words with spaces.
- No required mix of uppercase letters, numbers and symbols.
- Passwords are checked against a list of known leaked and common passwords. These are rejected (`PWD-002`).
- You cannot reuse your last **10** passwords.
- **No scheduled expiry.** Change your password only when you suspect someone knows it, or when IT asks you to.

## Account lockout

After **10** failed sign-in attempts, your account is locked for **30 minutes**. Failed attempts from all systems count together: Windows sign-in, email, VPN and Wi-Fi.

## Multi-factor authentication

MFA is required for **all** sign-ins from outside the office and for the VPN, email, self-service password reset and device registration. See KB-PWD-004.

## General

- Never share your password, including with IT. IT will never ask for it.
- Use a password manager for other work accounts. The company password manager is available in Company Portal.
- Do not use your company password for any personal account.

## What changed from v1

Minimum length 8 → 14, complexity rules removed, 90-day expiry removed, lockout 5 attempts / 15 minutes → 10 attempts / 30 minutes, MFA required everywhere.
