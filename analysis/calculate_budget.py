"""Calculate an incremental small-model budget without starting paid resources."""
from decimal import Decimal
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def calculate():
    d = Decimal
    vm_rate = 4 * d('0.031611') + 15 * d('0.004237')
    items = [
        ('T4 GPU backstop', d(32), d('0.35'), 'GPU hour'),
        ('4 vCPU, 15 GiB VM', d(48), vm_rate, 'VM hour'),
        ('Temporary standard disk', d(100), d('0.04'), 'GB month'),
        ('Evidence object storage', d(300), d('0.020'), 'GB month'),
        ('Evidence downloads', d(50), d('0.12'), 'GB'),
        ('10,000 object writes/listings', d(10), d('0.0050'), '1,000 operations'),
        ('50,000 object reads', d(50), d('0.0004'), '1,000 operations'),
    ]
    rows = [dict(item=name, quantity=float(q), unit=unit, unit_rate_usd=float(rate),
                 cost_usd=float(q * rate)) for name, q, rate, unit in items]
    subtotal = sum(q * rate for _, q, rate, _ in items)
    request = d(45)
    return dict(
        currency='USD', pricing_checked='2026-12-25', requested_usd=float(request),
        base_cost_usd=float(subtotal), contingency_usd=float(request - subtotal),
        contingency_percent=float((request - subtotal) / subtotal * 100), items=rows,
        milestones=[
            dict(name='Acquisition qualification', jobs=24, design='3 computational families x 4 data/training seeds x 2 learning parameterizations', maximum_minutes_each=20),
            dict(name='Prospective composition tests', jobs=24, design='6 frozen operator-pair/structure comparisons x 4 independent data/training streams', maximum_minutes_each=20, conditional_on='Genuine independently qualified computations'),
            dict(name='Capability-preserving prevention pilot', jobs=48, design='3 task families x 4 streams x 4 matched learning/control arms', maximum_minutes_each=20, conditional_on='Ordinary learning acquires a useful computation and produces genuine regressions'),
        ],
        GPU_hours_calculation='(24 + 24 + 48) x 20 / 60 = 32. These are maximum run-equivalent budgets, not a requirement to run uninformative jobs.',
        VM_hours_calculation='32 GPU-attached hours + 16 CPU-only archive/audit hours = 48. VM CPU/RAM are not counted twice.',
        runtime_basis='The three matched 96-update runs used 467.93-490.11 scientific seconds. The curriculum used 629.38 seconds. The existing platform cap is 1200 seconds, which is used as the per-job budget ceiling.',
        storage_basis='Up to 100 GB of reviewed evidence retained for 3 months. A separate 100 GB temporary working disk is budgeted for 1 month and is removed only after verified transfer.',
        API_requests=0, paid_model_judges=0, salaries_usd=0, equipment_usd=0,
        already_secured_cash='Unknown. No project-specific grant record was identified in the reviewed evidence. Deduct any confirmed unspent award or cloud credit before applying.',
        historical_paid_spend='Reviewed runs were admitted under free-only guards. No lifetime billing ledger was available. Do not infer that all historical project costs were zero.',
        free_resources='Use existing authorized Kaggle/Colab resources first. This paid estimate is a backstop ceiling, not additional compute on top of free quota. Free execution reduces expenditure and leaves funds unspent.',
        current_execution_authorization='No paid resource has been started or purchased. Funded execution requires separate authorization and provider quota.',
        assumptions=[
            'A single T4 with sufficient host RAM must pass the numerical, runtime and archive qualification again on the funded host.',
            'On-demand list rates, no assumed introductory credits, commitments or spot discounts.',
            'Prices and availability vary by region. The calculation uses US-region examples and USD.',
            'Taxes, exchange-rate changes and limited failed qualification are covered only up to the stated contingency. Stop or revise scope before exceeding the award.',
            'Later stages are conditional. If acquisition fails, preserve the negative result and do not spend the remaining allocation on invalid composition or prevention claims.',
        ],
        price_sources=dict(
            GPU='https://cloud.google.com/products/compute/gpus-pricing?hl=en',
            CPU_RAM='https://cloud.google.com/products/compute/resources/pricing',
            disk='https://cloud.google.com/products/block-storage',
            storage_egress_operations='https://cloud.google.com/storage/pricing-examples',
        ),
    )


if __name__ == '__main__':
    budget = calculate()
    assert sum(x['jobs'] for x in budget['milestones']) * 20 / 60 == 32
    assert abs(sum(x['cost_usd'] for x in budget['items']) + budget['contingency_usd'] - 45) < 1e-9
    path = ROOT / 'results/budget_calculation.json'
    path.write_text(json.dumps(budget, indent=2) + '\n')
    print(f"Request ${budget['requested_usd']:.2f}, base ${budget['base_cost_usd']:.2f}, contingency ${budget['contingency_usd']:.2f}.")
