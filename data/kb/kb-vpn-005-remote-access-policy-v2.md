---
doc_id: KB-VPN-005
title: Remote access policy (v2)
category: vpn
version: "2.0"
effective_date: 2025-06-01
status: current
supersedes: KB-VPN-004
source: synthetic
---

# Remote access policy (v2)

> This policy replaces KB-VPN-004 (Remote access policy v1).

## Purpose

This policy describes how employees and contractors may access internal systems from outside the office, and how the company protects those systems.

## Scope

All employees and contractors who use Kestrel Connect or any other remote access to company systems.

## Rules

1. Only company-managed laptops may connect. Personal computers are not allowed.
2. Multi-factor authentication is required for every VPN sign-in.
3. Split tunneling is disabled: all traffic goes through the VPN while you are connected.
4. A VPN session lasts at most 12 hours. A session also disconnects after 30 minutes without traffic.
5. Contractors need written approval from their Kestrel Ridge manager. Contractor access expires after 90 days and must be renewed.
6. VPN credentials must never be shared. Report suspected misuse to IT security immediately.

## What changed from v1

| Topic | v1 (2023) | v2 (2025) |
|---|---|---|
| Personal computers | Allowed with antivirus | Not allowed |
| MFA | Recommended | Required |
| Split tunneling | Enabled | Disabled |
| Session length | 24 hours | 12 hours, 30 minutes idle |
| Contractors | Whole contract | 90 days, renewable |

## Exceptions

Request an exception with a ticket in category **VPN**. IT security must approve every exception in writing.
