---
doc_id: KB-SW-004
title: Software installation error codes
category: software
version: "1.1"
effective_date: 2024-06-01
status: current
source: synthetic
---

# Software installation error codes

Company Portal shows these codes when an installation fails.

## SW-1603: Installation failed

**Cause:** a general installation error, often a pending restart or a damaged download.

1. Restart the laptop.
2. Open Company Portal and click **Retry**.
3. If it fails again, check that you have enough free disk space (see `SW-507`).
4. If it still fails, create a ticket in category **Software** with the program name and the code.

## SW-1618: Another installation is in progress

**Cause:** Windows or Company Portal is already installing something, usually updates.

**Fix:** wait 15 minutes and try again. Do not restart during updates.

## SW-403: Not approved for your role

**Cause:** the program exists in the catalog but your role does not have a license or approval for it.

**Fix:** request it with a ticket, as described in KB-SW-002. The help desk cannot bypass this.

## SW-507: Not enough disk space

**Cause:** less than **10 GB** of free disk space.

1. Empty the Recycle Bin or Trash.
2. Delete old files in Downloads.
3. Move large personal files off the laptop.
4. Try the installation again.
