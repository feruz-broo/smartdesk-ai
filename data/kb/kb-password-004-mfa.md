---
doc_id: KB-PWD-004
title: Multi-factor authentication (MFA)
category: passwords
version: "1.4"
effective_date: 2025-01-15
status: current
source: synthetic
---

# Multi-factor authentication (MFA)

MFA means you confirm each sign-in with your phone, in addition to your password.

## Setting up MFA

1. Install the **Kestrel Authenticator** app on your phone from the official app store or Company Portal.
2. On your laptop, open `mfa.kestrel.example` and sign in.
3. Click **Add method → Authenticator app** and scan the QR code with the app.
4. Approve the test notification.
5. Download your **10 backup codes** and keep them somewhere safe, not on the same phone.

## Moving to a new phone

1. Before you reset the old phone, install the app on the new phone.
2. Open `mfa.kestrel.example`, click **Add method** and scan the QR code with the new phone.
3. Remove the old phone from the list.

## Lost or broken phone

1. Sign in with one of your backup codes and add a new phone.
2. If you have no backup codes, call the help desk at extension 4357. After an identity check you receive a **temporary access code valid for 24 hours**, so you can add a new phone.
3. If the phone was stolen, also follow the lost phone steps in KB-EMAIL-002.

## Unexpected MFA prompts

If you get an MFA prompt you did not start, **deny it**. Someone may know your password. Change your password immediately (KB-PWD-003) and create a ticket in category **Passwords**, priority **High**.
