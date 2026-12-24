# Knowledge base data

Synthetic IT help desk documents for the fictional company **Kestrel Ridge Supply**. All names, addresses (`*.kestrel.example`) and numbers are invented.

## Corpus: `kb/`

32 Markdown documents, each with YAML metadata at the top: `doc_id`, `title`, `category`, `version`, `effective_date`, `status`, `source`, and `supersedes` / `superseded_by` where a newer version exists.

| Category | Documents |
|---|---|
| vpn | 5 |
| wifi | 5 |
| email | 6 |
| printers | 5 |
| passwords | 5 |
| software | 6 |

Status: 26 `current`, 4 `superseded` (older policy versions), 2 `obsolete` (old setup guides).
Size: 110–532 tokens per document, about 9,200 tokens in total (`cl100k_base`).

## Error codes (25)

| Category | Codes | Defined in |
|---|---|---|
| VPN | VPN-401, VPN-403, VPN-408, VPN-429, VPN-502 | KB-VPN-002 |
| Wi-Fi | WIFI-101, WIFI-102, WIFI-204, WIFI-310 | KB-WIFI-002 |
| Email | MAIL-421, MAIL-550, MAIL-552, MAIL-AUTH-01 | KB-EMAIL-003 |
| Printers | PRN-110, PRN-210, PRN-320, PRN-401 | KB-PRN-002 |
| Passwords | PWD-001, PWD-002, PWD-003, PWD-004 | KB-PWD-003 |
| Software | SW-1603, SW-1618, SW-403, SW-507 | KB-SW-004 |

## Policy versions

| Topic | Old | Current |
|---|---|---|
| Remote access | KB-VPN-004 (v1, 2023) | KB-VPN-005 (v2, 2025) |
| Mailbox limits | KB-EMAIL-005 (v1, 2022) | KB-EMAIL-006 (v2, 2025) |
| Passwords | KB-PWD-001 (v1, 2022) | KB-PWD-002 (v2, 2025) |
| Software installation | KB-SW-005 (v1, 2022) | KB-SW-006 (v2, 2024) |
| Office Wi-Fi setup | KB-WIFI-005 (obsolete, 2021) | KB-WIFI-001 |
| Adding a printer | KB-PRN-005 (obsolete, 2021) | KB-PRN-001 |

## Intentional conflicts

The correct answer always follows the current policy. These conflicts test whether retrieval and generation prefer current documents.

| Question | Wrong (outdated) answer | Source of wrong answer | Correct answer | Source |
|---|---|---|---|---|
| How long does a VPN session last? | 24 hours | KB-VPN-003 (current FAQ, stale line), KB-VPN-004 | 12 hours, 30 minutes idle | KB-VPN-005 |
| When is my account locked? | 5 attempts, 15 minutes | KB-PWD-005 (current FAQ, stale line), KB-PWD-001 | 10 attempts, 30 minutes | KB-PWD-002, KB-PWD-003 |
| Minimum password length? | 8 characters, change every 90 days | KB-PWD-001 | 14 characters, no scheduled expiry | KB-PWD-002 |
| Max attachment / mailbox size? | 20 MB / 10 GB | KB-EMAIL-005 | 25 MB / 50 GB | KB-EMAIL-006, KB-EMAIL-003 |
| Can I use the VPN on a personal computer? | Yes, with antivirus | KB-VPN-004 | No | KB-VPN-005, KB-VPN-003 |
| Can I install free software myself? | Yes, I have admin rights | KB-SW-005 | No, request it | KB-SW-006, KB-SW-002 |
| Which Wi-Fi network do I use? | KESTREL-OFFICE, shared password | KB-WIFI-005 | KR-Corp with your own account | KB-WIFI-001 |
| How do I add a printer? | By IP address, driver from the internet | KB-PRN-005 | Company Portal / print server | KB-PRN-001 |

The two "stale line" cases are the hardest: the wrong fact sits inside a document whose status is `current`, so a status filter alone does not remove it.

## Overlapping content

The same question is answered in more than one document, sometimes with different wording:

- **VPN on hotel Wi-Fi:** KB-VPN-003, KB-WIFI-002, KB-VPN-002 (`VPN-408`)
- **Sign-in fails after a password change:** KB-VPN-002 (`VPN-401`), KB-WIFI-001, KB-WIFI-002 (`WIFI-102`), KB-EMAIL-003 (`MAIL-AUTH-01`), KB-PWD-003, KB-PWD-005
- **"I cannot log in" (needs a follow-up question: which system?):** KB-PWD-005 links to all of the above
- **Print job stuck:** KB-PRN-001 (FAQ) and KB-PRN-002 (`PRN-320`)
- **Software not in Company Portal / `SW-403`:** KB-SW-001, KB-SW-002, KB-SW-004
- **Lost phone:** KB-EMAIL-002, KB-PWD-004

## Service status: `service_status.json`

Synthetic fixture read by `lookup_service_status(service)`. No live integrations. Snapshot time: `as_of`.

| Service | Status | Detail | Related |
|---|---|---|---|
| vpn | degraded | One of two gateways down | VPN-502, KB-VPN-002 |
| wifi | maintenance | Access point upgrade, main office floor 3 | WIFI-204, KB-WIFI-002 |
| email | operational | | |
| printing | outage | Warehouse print server offline | PRN-320, KB-PRN-002 |
| accounts | operational | Sign-in, password reset, MFA | |
| company_portal | operational | Software installation | |

Each service has `aliases` (lowercase) so that "Wi-Fi", "outlook" or "printer" map to a service. An unknown service name must return "unknown", never a guessed status.

## Not in the knowledge base (for out-of-scope tests)

Travel policy, holidays, salaries, office parking, hardware purchase prices. The assistant must say it has no information instead of inventing an answer.
