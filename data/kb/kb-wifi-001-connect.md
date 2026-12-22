---
doc_id: KB-WIFI-001
title: Connecting to office Wi-Fi
category: wifi
version: "2.2"
effective_date: 2025-01-15
status: current
source: synthetic
---

# Connecting to office Wi-Fi

## Office networks

| Network | Who uses it | How you sign in |
|---|---|---|
| KR-Corp | Company laptops and company phones | Company email address and password |
| KR-Devices | Registered personal devices | Company email address and password, after registration (KB-WIFI-004) |
| KR-Guest | Visitors | Voucher from reception (KB-WIFI-003) |

KR-Corp is on the internal network, so you do not need the VPN in the office.

## Company laptop (Windows)

1. Click the Wi-Fi icon in the taskbar and choose **KR-Corp**.
2. Enter your company email address and password.
3. If Windows asks you to trust a certificate, check that the server name is `radius.kestrel.example`, then click **Connect**. If the name is different, do not connect and see `WIFI-101` in KB-WIFI-002.
4. After the first time, the laptop connects automatically.

## Company laptop (macOS)

1. Click the Wi-Fi icon in the menu bar and choose **KR-Corp**.
2. Enter your company email address and password.
3. If macOS shows a certificate, check that it is issued to `radius.kestrel.example`, then click **Continue**.

## Company phone

1. Open **Settings → Wi-Fi** and choose **KR-Corp**.
2. Enter your company email address and password.
3. Trust the certificate for `radius.kestrel.example`.

## After you change your password

Your devices keep trying the old password. On every device, choose **Forget this network** for KR-Corp and connect again with the new password. If you skip this, you may see `WIFI-102`, and repeated failed attempts can lock your company account (see KB-PWD-005).
