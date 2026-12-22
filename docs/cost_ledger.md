# Cost ledger: how to fill it in

Add one row to `cost_ledger.csv` for every use of a paid or free-tier service, on the day it happens. Record real numbers only.

| Column | What to write | Example |
|---|---|---|
| date | Date of use, `YYYY-MM-DD` | 2026-12-22 |
| service | Service and item billed | Vast.ai GPU |
| config | Exact setup; write `free tier` if nothing was paid | RTX 4090 24GB, instance 12345 |
| quantity | Amount used, with unit | 1.5 h |
| unit_rate | Price per unit in USD | 0.40 |
| subtotal | quantity × unit_rate, USD; `0` for free tier | 0.60 |
| purpose | Why it was used | quantization benchmark |
| evidence | Where to check the number | Vast.ai billing page, screenshot docs/billing/... |

## Rules

- All money in USD, without the `$` sign, `.` as decimal point.
- Free tier: `subtotal` is `0`; put the price you would pay after the free tier in `purpose`.
- Count GPU idle time and disk storage as separate rows: they are billed even when no request runs.
- API tokens: one row per token type (input cached, input uncached, output), including retries.
- Include Claude development spend.
- If a value contains a comma, wrap it in double quotes.
