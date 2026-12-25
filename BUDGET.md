# Budget calculation and funding status

Requested amount: **$45 USD**. This is an incremental small-model phase, not a budget for frontier-scale validation.

| Item | Quantity | Rate | USD |
|---|---:|---:|---:|
| T4 GPU backstop | 32 GPU hour | $0.350000 | $11.20 |
| 4 vCPU, 15 GiB VM | 48 VM hour | $0.189999 | $9.12 |
| Temporary standard disk | 100 GB month | $0.040000 | $4.00 |
| Evidence object storage | 300 GB month | $0.020000 | $6.00 |
| Evidence downloads | 50 GB | $0.120000 | $6.00 |
| 10,000 object writes/listings | 10 1,000 operations | $0.005000 | $0.05 |
| 50,000 object reads | 50 1,000 operations | $0.000400 | $0.02 |
| Contingency | | | $8.61 |
| **Total** | | | **$45.00** |

The base estimate is $36.39. The remaining $8.61 is a 23.7% allowance for rate changes, tax and limited failed qualification. No discounts or introductory credits are assumed.

(24 + 24 + 48) x 20 / 60 = 32. These are maximum run-equivalent budgets, not a requirement to run uninformative jobs.

32 GPU-attached hours + 16 CPU-only archive/audit hours = 48. VM CPU/RAM are not counted twice.

Up to 100 GB of reviewed evidence retained for 3 months. A separate 100 GB temporary working disk is budgeted for 1 month and is removed only after verified transfer.

## Funding and historical spending

Unknown. No project-specific grant record was identified in the reviewed evidence. Deduct any confirmed unspent award or cloud credit before applying.

Reviewed runs were admitted under free-only guards. No lifetime billing ledger was available. Do not infer that all historical project costs were zero.

Use existing authorized Kaggle/Colab resources first. This paid estimate is a backstop ceiling, not additional compute on top of free quota. Free execution reduces expenditure and leaves funds unspent.

No paid resource has been started or purchased. Funded execution requires separate authorization and provider quota.

## Price verification

Rates checked 25 December 2026. CPU and RAM use 4 × $0.031611 plus 15 × $0.004237 per hour, totaling $0.189999. T4 is $0.35 per GPU hour. Standard object storage and transfer use the published US-region example. These are planning rates, not a capacity reservation.

- [GPU pricing](https://cloud.google.com/products/compute/gpus-pricing?hl=en)
- [CPU RAM pricing](https://cloud.google.com/products/compute/resources/pricing)
- [disk pricing](https://cloud.google.com/products/block-storage)
- [storage egress operations pricing](https://cloud.google.com/storage/pricing-examples)

Reproduce with `python analysis/calculate_budget.py`. Full arithmetic, milestone counts, assumptions and cost exclusions are in `results/budget_calculation.json`.
