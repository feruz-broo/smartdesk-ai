---
doc_id: KB-EMAIL-001
title: Setting up email on a company laptop
category: email
version: "2.0"
effective_date: 2025-02-01
status: current
source: synthetic
---

# Setting up email on a company laptop

Company email runs on the server `mail.kestrel.example`. On a company laptop, the Outlook desktop app is installed and configures itself automatically.

## First-time setup (Windows and macOS)

1. Open **Outlook**. If it is missing, install **Office suite** from Company Portal (KB-SW-001).
2. Enter your company email address, for example `firstname.lastname@kestrel.example`, and click **Connect**.
3. Sign in with your company password and approve the MFA prompt.
4. Wait until the inbox finishes downloading. The first sync can take up to 30 minutes for a large mailbox.

## Server settings

Outlook finds the settings automatically. If another program asks for them:

- Server: `mail.kestrel.example`
- Sign-in: modern authentication (company sign-in page with MFA)
- IMAP and POP are **disabled**. Mail programs that only support IMAP or POP cannot connect.

## Shared mailboxes

Shared mailboxes such as `orders@kestrel.example` appear in Outlook automatically within a few hours after access is granted. Access must be approved by the mailbox owner; request it with a ticket in category **Email**.

## Email signature

Use the standard signature: name, job title, department, phone extension. Do not add images larger than 50 KB.

## Problems

- Error codes that start with `MAIL-` are explained in KB-EMAIL-003.
- If Outlook keeps asking for your password after a password change, see `MAIL-AUTH-01` in KB-EMAIL-003.
