---
doc_id: KB-EMAIL-003
title: Email error codes
category: email
version: "2.1"
effective_date: 2025-03-01
status: current
source: synthetic
---

# Email error codes

When a message cannot be sent, you receive a bounce message or see an error in Outlook. Find the code below.

## MAIL-421: Sending limit reached

**Cause:** you sent too many messages too quickly. Limits: 30 messages per minute and 500 recipients per day.

**Fix:** wait 15 minutes and send again. For newsletters or messages to many customers, ask the marketing team to use the mailing tool instead of Outlook.

## MAIL-550: Recipient rejected

**Cause:** the address does not exist, has a typo, or the recipient's server rejected the message.

1. Check the spelling of the address.
2. Remove the address from Outlook's suggestion list (click the **X** next to the suggestion) and type it again.
3. If the recipient is internal and the address is correct, the person may have left the company.

## MAIL-552: Message too large or mailbox full

**Cause:** the message is larger than **25 MB**, or your mailbox reached its **50 GB** limit (KB-EMAIL-006).

1. For large files, put the file on the company file share and send a link instead.
2. If your mailbox is full, empty **Deleted Items**, then delete or archive old messages with large attachments.

## MAIL-AUTH-01: Sign-in failed

**Cause:** Outlook or the phone app still uses your old password after a password change, or your account is locked.

1. Close Outlook completely and open it again.
2. Sign in with your new password when asked.
3. On your phone, open Outlook and sign in again.
4. If sign-in still fails, your account may be locked. See KB-PWD-005.

## Message delayed

If a message shows "delayed" for more than 1 hour, check the service status page for an email outage before sending it again.
