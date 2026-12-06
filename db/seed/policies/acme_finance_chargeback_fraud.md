# Acme Cloud — Finance Chargeback, Fraud & High-Value Refund Controls

**Policy ID:** `FIN-RISK-09`  
**Audience:** Finance Admins ONLY (`finance_internal`)  
**Confidentiality:** Strictly restricted to Finance leadership.

## 1. High-Value Refund Sign-Off Threshold
All refund requests greater than **$500.00 (50,000 cents)** must be reviewed and approved exclusively by a `finance_admin`. Support Managers cannot approve transactions above $500.00.

## 2. Serial-Refund Abuse Flag (`FIN-ABUSE-3X`)
Any customer account with **3 or more refunds within a rolling 90-day window** (`refund_count_90d >= 3`) is automatically flagged under rule `FIN-ABUSE-3X`.
- Do NOT auto-approve goodwill or 14-day refunds for flagged accounts.
- Finance must inspect payment intent fingerprints and confirm whether genuine gateway errors occurred before releasing funds.

## 3. Card Network Chargeback Ratio Limits
Acme Cloud monitors monthly Visa/Mastercard dispute ratios closely:
- **0.65% ratio:** Internal Finance early warning threshold (triggers weekly dispute audit).
- **0.90% ratio:** Visa VAMP critical threshold (requires immediate proactive refunding of low-dollar disputed duplicates under $150 before representment).

## 4. Wire & ACH Reversal Settlement
Enterprise invoices paid via ACH or SWIFT wire require 5–7 business days for bank settlement after `n8n` triggers the finance ledger webhook.
