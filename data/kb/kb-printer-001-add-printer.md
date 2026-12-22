---
doc_id: KB-PRN-001
title: Adding an office printer
category: printers
version: "2.0"
effective_date: 2024-11-01
status: current
source: synthetic
---

# Adding an office printer

All office printers are shared through the print server `print.kestrel.example`.

## Printers in the office

| Name | Location | Type |
|---|---|---|
| PRN-1F-01 | 1st floor, next to reception | Black and white |
| PRN-2F-01 | 2nd floor, copy room | Colour |
| PRN-3F-01 | 3rd floor, kitchen corridor | Black and white |
| KR-SecurePrint | Any printer, release with your badge | Black and white (KB-PRN-003) |

## Windows

1. Open **Company Portal** and install **Kestrel Printers**. This adds all printers and drivers.
2. Or open **Settings → Bluetooth & devices → Printers & scanners → Add device** and choose a printer that starts with `PRN-` or `KR-SecurePrint`.
3. Print a test page.

## macOS

1. Open **Company Portal** and install **Kestrel Printers**.
2. Open **System Settings → Printers & Scanners**. The printers are listed automatically.

You do not need administrator rights, and you should not download drivers from the internet.

## Common questions

**My print job is stuck in the queue.** Open the print queue, cancel your job, and print again. If jobs from other people are stuck too, the printer may be offline; see `PRN-320` in KB-PRN-002.

**The printer is not in the list.** Make sure you are in the office on KR-Corp or connected to the VPN, then reinstall **Kestrel Printers** from Company Portal.

**Can I print from my phone?** No. Mobile printing is not supported.
