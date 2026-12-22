---
doc_id: KB-VPN-001
title: Connecting to the company VPN
category: vpn
version: "3.1"
effective_date: 2025-09-01
status: current
source: synthetic
---

# Connecting to the company VPN

Kestrel Ridge Supply uses the **Kestrel Connect** VPN client to reach internal systems (file shares, HR portal, ticket system) from outside the office. You do not need the VPN inside the office when you are on the KR-Corp Wi-Fi or an office network cable.

## Before you start

- Your account must be in the `VPN-Users` group. Employees are added automatically on their first working day. Contractors need written manager approval (see KB-VPN-005).
- Multi-factor authentication (MFA) must be set up. See KB-PWD-004.
- You need a company laptop. Personal devices cannot connect to the VPN.

## Connect on Windows

1. Open **Kestrel Connect** from the Start menu. If it is missing, install it from Company Portal (KB-SW-001).
2. In the **Server** field, check that it says `vpn.kestrel.example`.
3. Click **Connect** and sign in with your company email address and password.
4. Approve the push notification in your authenticator app.
5. The tray icon turns green and shows **Connected**.

## Connect on macOS

1. Open **Kestrel Connect** from the Applications folder.
2. The first time, allow the system extension: **System Settings → Privacy & Security → Allow**.
3. Check that the server is `vpn.kestrel.example` and click **Connect**.
4. Sign in and approve the MFA prompt.
5. The menu bar icon shows **Connected**.

## Disconnecting

Click the Kestrel Connect icon and choose **Disconnect**. A session ends automatically after 12 hours, or after 30 minutes without traffic. You then need to sign in again.

## If it does not work

- Write down the error code shown in the client, for example `VPN-403`, and look it up in KB-VPN-002.
- Check the service status page for a VPN outage before contacting the help desk.
- If the problem continues, contact the help desk (extension 4357) or create a ticket with category **VPN**.
