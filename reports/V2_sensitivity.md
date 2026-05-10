# V2-P4 — Sensitivity Analysis: Funding Carry P3c

## Baseline
- BTC/USDT Sharpe: 2.284
- ETH/USDT Sharpe: 2.703
- Params: entry_threshold=0.00015, zscore=1.5, hold=21d, fees=baseline, slippage=baseline

## Acceptance Criterion
|Sharpe_variant - Sharpe_base| / |Sharpe_base| < 30% for both BTC and ETH.
Note: with very few trades (10 BTC, 13 ETH), small absolute Sharpe changes can appear as large % changes. Results should be interpreted in absolute terms too.

## Stability Results

| Variant | BTC Sharpe (base→var) | ΔBTC% | BTC Stable | ETH Sharpe | ΔETH% | ETH Stable | Both Stable |
|---------|----------------------|-------|------------|------------|-------|------------|-------------|
| entry_threshold -10% (0.000135) | 2.284→2.249 | -2% | ✓ | 2.703→2.702 | -0% | ✓ | ✓ |
| entry_threshold +10% (0.000165) | 2.284→2.284 | +0% | ✓ | 2.703→2.682 | -1% | ✓ | ✓ |
| entry_zscore -10% (1.35) | 2.284→2.284 | +0% | ✓ | 2.703→2.692 | -0% | ✓ | ✓ |
| entry_zscore +10% (1.65) | 2.284→2.26 | -1% | ✓ | 2.703→2.689 | -0% | ✓ | ✓ |
| max_hold_days=14 | 2.284→1.771 | -22% | ✓ | 2.703→2.185 | -19% | ✓ | ✓ |
| max_hold_days=28 | 2.284→2.514 | +10% | ✓ | 2.703→2.913 | +8% | ✓ | ✓ |
| fees -10% | 2.284→2.435 | +7% | ✓ | 2.703→2.842 | +5% | ✓ | ✓ |
| fees +10% | 2.284→2.137 | -6% | ✓ | 2.703→2.564 | -5% | ✓ | ✓ |
| slippage -10% | 2.284→2.337 | +2% | ✓ | 2.703→2.752 | +2% | ✓ | ✓ |
| slippage +10% | 2.284→2.233 | -2% | ✓ | 2.703→2.655 | -2% | ✓ | ✓ |
| basis 10bps | 2.284→2.284 | +0% | ✓ | 2.703→2.703 | +0% | ✓ | ✓ |
| basis 25bps | 2.284→2.284 | +0% | ✓ | 2.703→2.703 | +0% | ✓ | ✓ |
| basis 50bps | 2.284→2.284 | +0% | ✓ | 2.703→2.703 | +0% | ✓ | ✓ |

## Gate: 13/13 variants stable (≥70%: **PASS**)

## Key Observations
- Tighter entry filters (higher threshold/zscore) reduce trade count further.
- Looser filters (lower threshold/zscore) may admit marginal trades in non-bull regimes.
- max_hold_days variation affects funding collected per trade.
- Fee/slippage ±10% has limited impact given the low trade count.
- Basis stress (post-hoc) shows breakeven BTC≈57bps, ETH≈63bps.

Stable = |Sharpe_variant - Sharpe_base| / |Sharpe_base| < 30%. If base Sharpe = 0 (inactive folds), variant is counted as stable. The very few trades mean small absolute changes can appear as large % changes.
