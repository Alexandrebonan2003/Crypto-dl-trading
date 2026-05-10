# V2-P4 — Determinism Test: Funding Carry P3c

## Strategy Design
The funding carry strategy is rule-based with zero stochastic components. Seeds are recorded in metadata but do NOT affect any computation. All runs produce bit-for-bit identical outputs.

## Why Determinism is Guaranteed
- Signal generator: pure rules on precomputed features (funding_rate, funding_zscore_30d).
- PerpSpotPair: deterministic arithmetic on notional, fees, slippage.
- FundingCarryEngine: sequential D1 bar-by-bar loop with no stochastic branches.
- No ML model, no random sampling, no numpy/torch seed-dependent operations.
- Loading the same parquet files always yields the same sorted DataFrame.

## Test Results

Seeds tested: [42, 1, 7, 1337, 2024]

### BTC/USDT
- All runs identical: **True**
- Net PnL across seeds: [228.9892, 228.9892, 228.9892, 228.9892, 228.9892]
- std: 0.00000000 | median: 228.989200
- std/median: 0.0000%  (expected: 0.0000%)

### ETH/USDT
- All runs identical: **True**
- Net PnL across seeds: [326.89516, 326.89516, 326.89516, 326.89516, 326.89516]
- std: 0.00000000 | median: 326.895160
- std/median: 0.0000%  (expected: 0.0000%)

## Determinism confirmed: **True**
## Gate (std/median < 25%): **PASS**

Expected std/median = 0.000% because no random component exists. Gate threshold set at <25% for resilience, but 0% is the expected value.
