# V2-P4 — Stress Costs Analysis: Funding Carry P3c

## Context
Validated P3c params: `entry_funding_threshold=0.00015`, `entry_zscore_threshold=1.5`, `max_hold_days=21`.
Capital: $10 000 total, $4 000 per pair (BTC/USDT + ETH/USDT).
Period: 2021-01-01 → 2026-05-01.

## Results by Scenario

| Scenario | BTC Net PnL | BTC Return% | BTC+ | ETH Net PnL | ETH Return% | ETH+ | Both+ |
|----------|------------|------------|------|------------|------------|------|-------|
| Baseline (no stress) | $+229 | +2.29% | ✓ | $+327 | +3.27% | ✓ | ✓ |
| Fees × 1.5 | $+183 | +1.83% | ✓ | $+267 | +2.67% | ✓ | ✓ |
| Fees × 2 | $+137 | +1.37% | ✓ | $+207 | +2.07% | ✓ | ✓ |
| Slippage × 2 | $+197 | +1.97% | ✓ | $+285 | +2.85% | ✓ | ✓ |
| Basis adverse 10 bps | $+189 | +1.89% | ✓ | $+275 | +2.75% | ✓ | ✓ |
| Basis adverse 25 bps | $+129 | +1.29% | ✓ | $+197 | +1.97% | ✓ | ✓ |
| Basis adverse 50 bps | $+29 | +0.29% | ✓ | $+67 | +0.67% | ✓ | ✓ |
| Funding received × 0.75 | $+141 | +1.41% | ✓ | $+205 | +2.05% | ✓ | ✓ |
| Funding received × 0.50 | $+52 | +0.52% | ✓ | $+83 | +0.83% | ✓ | ✓ |
| Combo: fees×1.5 + slippage×2 + basis 25bps + funding×0.75 | $-37 | -0.37% | ✗ | $-27 | -0.27% | ✗ | ✗ |

## Gate: 9/10 scenarios both-positive
- Stress gate (≥60% scenarios pass): **PASS**
- Combo adverse scenario: **FAIL**

## Notes
- Basis stress is post-hoc: applied uniformly at exit over all trades.
- Funding stress scales the actual daily_rate_sum fed to the engine (changes simulation).
- Fees/slippage stress modifies the PerpSpotPairConfig (changes simulation).
- Signal params (threshold, zscore, hold_days) are unchanged across all scenarios.
- The very few trades (10 BTC, 13 ETH over 5 years) mean each trade has high weight.
  Stress results reflect structural fragility to cost assumptions.
