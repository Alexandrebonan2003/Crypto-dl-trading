# execution_plan_v2.md

# Plan d'exécution V2 — Multi-stratégie D1, paper trading prolongé

## Système de Trading Crypto BTC / ETH / SOL / BNB / AVAX

> **Version :** V2 amendée post-V1.5. Ce document remplace intégralement les anciens
> `execution_plan_v2.md` et `execution_plan_v1.md` orientés H1 spot.
>
> **Positionnement V2 :** rupture stratégique avec V1/V1.5. La V1 a démontré
> qu'OHLCV-only H1 spot ne génère pas d'edge net de coûts (résultat valide et
> publié dans `reports/V1_research_report.md`). La V2 reformule le problème en
> exploitant les leviers économiques accessibles à un trader retail :
> timeframe plus long (D1), instruments adaptés (perp + spot), portefeuille
> multi-stratégie diversifié (directional ML + cross-sectional momentum + funding carry).
>
> **Périmètre capital V2 :** paper trading uniquement. Aucun capital réel n'est
> déployé dans le scope V2. Le passage capital réel est une décision V3 conditionnelle
> hors scope.

---

## 1. Objectif V2

Construire et opérer une plateforme quant crypto multi-stratégie end-to-end, en
paper trading sur Binance testnet, avec :

- 3 stratégies parallèles non-corrélées (directional ML, cross-sectional momentum, funding carry)
- 5 actifs liquides (BTC, ETH, SOL, BNB, AVAX)
- Timeframe D1 (avec H4 en option pour cross-sectional)
- Données enrichies focused : OHLCV + dérivés + macro + calendrier (pas d'on-chain, pas de sentiment)
- Validation robuste (walk-forward 8+ folds, Monte Carlo, régimes, stress)
- Risk management léger (sizing par stratégie + circuit breakers globaux)
- Paper trading 12+ semaines avec réconciliation quotidienne
- Monitoring (dashboard Streamlit, drift detection, alertes Telegram)

**Critère de réussite V2 : Sharpe paper > 1 sur 12+ semaines consécutives, écart
backtest/paper < 30%, infrastructure live opérationnelle sans incident majeur.**

La V2 n'est pas un système de trading garanti rentable. Elle vise à mesurer
honnêtement si un edge multi-stratégie diversifié existe en conditions live.

---

## 2. Constat fondateur — pourquoi le D1 et le multi-stratégie

### 2.1 Arithmétique des coûts

| Configuration | Coûts annuels (520 trades) | Edge brut requis |
|---|---|---|
| H1 spot taker (V1) | ~2400 € sur 2 k€ | +120% / an |
| D1 spot taker, 100 trades/an | ~50 € sur 2 k€ | +2,5% / an |
| D1 maker-only, 100 trades/an | ~15 € sur 2 k€ | +0,75% / an |

Le passage H1 → D1 divise les coûts par ~50× et rend le problème économiquement
abordable. C'est le levier numéro un du replan.

### 2.2 Diversification stratégique

Les 3 stratégies retenues exploitent des sources d'edge économiques différentes :

| Stratégie | Source d'edge | Type d'exposition | Régime favorable |
|---|---|---|---|
| Directional ML D1 | Inefficiences statistiques sur signal direction | Long/short directionnel | Trends définis |
| Cross-sectional momentum | Persistance relative top vs bottom | Market-neutral (long-short) | Range avec dispersion |
| Funding carry | Prime payée par longs perp sur-leveragés | Delta-neutral (short perp + long spot) | Bull avec funding élevé |

Corrélations Sharpe historiques entre stratégies < 0.4. Un portefeuille équipondéré
bénéficie d'une réduction de variance significative.

### 2.3 Pourquoi ce scope est tenable en 4 mois à 10-20h/sem

- **Pas de capital réel** = pas de risk management paranoïaque, pas de KYC complet, pas de stress émotionnel
- **D1 = peu de calcul** = entraînements rapides, itération rapide
- **Coupes drastiques V2 actuel** : pas de TFT, pas d'AE, pas d'on-chain, pas de sentiment
- **Réutilisation V1** : feature engineering, backtest engine, MLflow, audit
- **5 actifs** = univers minimal viable pour cross-sectional sans surcharge

---

## 3. Scope V2

### Inclus

| Dimension | Scope V2 |
|---|---|
| Univers | BTC/USDT, ETH/USDT, SOL/USDT, BNB/USDT, AVAX/USDT (Binance) |
| Timeframe principal | D1 |
| Timeframe secondaire | H4 (optionnel pour cross-sectional uniquement) |
| Instruments | Spot + Perpetual futures USDT-M |
| Stratégie 1 | Directional ML D1 avec abstention forcée par meta-labeling |
| Stratégie 2 | Cross-sectional momentum hebdomadaire |
| Stratégie 3 | Funding carry (short perp + long spot) |
| Données | OHLCV (5 actifs, spot + perp), funding, OI, long/short ratio, macro (DXY/VIX/TNX), calendrier |
| Features | 7 familles : momentum, volatilité, volume, dérivés, cross-asset, régime, calendrier |
| Modèles | LightGBM (primary), LSTM (secondary), meta-labeling LGBM, ensemble léger |
| Validation | Walk-forward 8 folds expanding + rolling, MC bootstrap, régimes, stress |
| Risk management | Vol-targeted sizing par stratégie, ATR stops, circuit breakers globaux |
| Portfolio | Allocator equal-risk avec budgets de vol par stratégie |
| Paper trading | Binance testnet, 12+ semaines, réconciliation quotidienne |
| Monitoring | Streamlit dashboard, drift KS, alertes Telegram |
| Pipeline | DVC pour reproductibilité |

### Hors scope V2

| Élément | Raison |
|---|---|
| Capital réel | Reporté à V3 conditionnel |
| TFT (Temporal Fusion Transformer) | ROI temps insuffisant vs LGBM+LSTM en D1 |
| Auto-encoder denoising | Probabilité go/no-go ~0% sur features OHLCV+dérivés |
| Optuna 200 trials walk-forward | 100 trials suffisants en D1 |
| On-chain BTC (NUPL, MVRV, SOPR, exchange netflow) | Daily-only, ffill 24h, ROI/temps faible |
| On-chain ETH (gas, TVL, staking, burn) | Idem + signaux très bruités |
| Fear & Greed Index | Daily, retardé, IR faible |
| RL (PPO, A2C, DQN) | Trop instable en solo |
| FinBERT / NLP avancé | 3-4 semaines d'effort, ROI incertain |
| Microstructure / tick data | Change la nature du projet |
| Foundation models TS | Compute insuffisant en local |
| H1 trading | Économiquement non viable (cf. 2.1) |
| Trading sur > 5 actifs | Surcharge sans gain marginal pour xs-momentum à 5 actifs |
| Stratégies options | Hors scope ML/DL classique |

---

## 4. Phases V2

### Vue d'ensemble

| Phase | Thème | Durée cible | Gate de sortie |
|---|---|---|---|
| V2-P0 | Reformulation D1 + cost model perp | 2-3 sem | Dataset D1 + baselines D1 + cost model perp/spot |
| V2-P1 | Données enrichies focused | 2 sem | Funding + OI + macro + calendrier (DVC) |
| V2-P2 | Features ciblées | 2 sem | 7 familles, audit 0, feature store V2 |
| V2-P3a | Stratégie directional ML | 3-4 sem | Sharpe WF > 0.8 net (BTC + ETH) |
| V2-P3b | Stratégie cross-sectional | 2 sem | Sharpe WF > 0.8 net (5 actifs) |
| V2-P3c | Stratégie funding carry | 2-3 sem | Sharpe WF > 1.0 net (BTC + ETH perps) |
| V2-P4 | Validation robuste | 2-3 sem | Rapport go/no-go pour paper trading |
| V2-P5 | Portfolio allocator + risk overlay | 1-2 sem | Allocator opérationnel, ablation par strat |
| V2-P6 | Paper trading multi-stratégie | 2-3 sem dev + 12 sem run | 12+ sem live, écart backtest/paper < 30% |
| V2-P7 | Monitoring + industrialisation | 2 sem | Dashboard, drift, alertes |

**Développement total : 18-26 semaines (4-6 mois calendaires à 10-20h/sem).**
**Paper trading running démarre dès V2-P6 et tourne en parallèle de V2-P7.**

### Convention "MVP vs enrichissement"

Pour tenir la deadline 4 mois, chaque phase distingue :

- **[MVP]** = essentiel pour la gate, à livrer absolument
- **[ENRICH]** = à faire si temps restant, peut être reporté V3 sans bloquer la gate

---

### Phase V2-P0 — Reformulation D1 + cost model étendu

**Objectif :** convertir l'infrastructure V1 vers D1, étendre le cost model pour
supporter perpetual futures, établir des baselines D1 honnêtes avant d'investir
dans la complexité.

**Livrables :**

- [MVP] `src/data/resample.py` — H1 → D1 et H1 → H4 (resampling causal, OHLCV correct)
- [MVP] Dataset D1 BTC/ETH/SOL/BNB/AVAX — début de listing → 2026-05-01
- [MVP] `src/backtest/perp_engine.py` — moteur perp avec funding cost intégré
- [MVP] `src/backtest/cost_model.py` étendu — maker/taker + slippage D1 + funding + financing
- [MVP] `configs/backtests/d1_default.yaml`, `configs/backtests/d1_maker_only.yaml`
- [MVP] `src/labels/triple_barrier_cost_aware.py` — TP/SL avec floor = 3× round-trip cost
- [MVP] `notebooks/V2_p0_baselines_d1.ipynb` — BH, momentum simple, mean-reversion, MA cross D1
- [MVP] `reports/V2_p0_baselines.html`
- [ENRICH] Resampling H4 + baselines H4 (pour cross-sectional)

**Critères d'acceptation :**

- Dataset D1 5 actifs avec 0 violation audit
- Cost model perp testé : funding cumulatif sur 30 jours = somme des funding rates × notional
- Baselines D1 documentées : BH 5 actifs, momentum 30d, mean-reversion 14d, MA 50/200
- Triple barrière cost-aware : labels positifs ~25-35% (vs ~50% direction binaire)
- Rapport HTML avec equity curves baselines D1 toutes périodes

**Risques :**

- Resampling H1 → D1 introduit du leakage (close = dernier H1 close mais labels utilisent open D+1) → tests de causalité explicites
- Cost model perp sous-estime le funding sur périodes extrêmes → comparer à historique réel sur 3 dates de stress (mai 2021, mars 2020, FTX nov 2022)
- Volume D1 trop faible pour SOL/AVAX en début 2021 → ajuster début de période par actif

**Durée :** 2-3 semaines.

#### Gate V2-P0

- [ ] Dataset D1 5 actifs validé (audit 0)
- [ ] Cost model perp testé sur 3 dates historiques
- [ ] 4 baselines D1 documentées avec Sharpe net
- [ ] Triple barrière cost-aware opérationnelle
- [ ] Rapport `V2_p0_baselines.html`

---

### Phase V2-P1 — Données enrichies focused

**Objectif :** ingestion ciblée des sources à fort ROI (funding, OI, long/short,
macro, calendrier). Pipeline DVC reproductible.

**Livrables :**

- [MVP] `src/data/ingestion/derivatives.py` — funding rate, OI, long/short ratio Binance (5 actifs)
- [MVP] `src/data/ingestion/macro.py` — DXY, TNX, VIX via yfinance
- [MVP] `data/external/calendar.yaml` — FOMC, halvings BTC, upgrades ETH majeurs
- [MVP] `dvc.yaml` + `params.yaml` complets
- [MVP] `notebooks/V2_p1_eda_enriched.ipynb`
- [ENRICH] Ingestion CME bitcoin futures basis (yfinance BTC=F)
- [ENRICH] S&P500 et NASDAQ pour cross-asset macro

**Critères d'acceptation :**

- Couverture funding/OI/LSR ≥ début de listing perp jusqu'à 2026-05 sur 5 actifs
- `dvc repro` reconstruit tout en < 30 min
- Forward-fill traçé via `_ffill_age_hours` pour macro
- EDA exporté HTML avec 5 takeaways par source

**Risques :**

- SOL/AVAX perps n'existent que depuis 2021-2022 sur Binance → ajuster période par actif
- yfinance instable → cache local, retry exponentiel
- Rate limit Binance fapi → 20 req/s max, batch hebdo

**Durée :** 2 semaines.

#### Gate V2-P1

- [ ] Funding + OI + LSR ingérés pour 5 actifs (couverture documentée)
- [ ] Macro (DXY, TNX, VIX) ingéré
- [ ] DVC pipeline opérationnel
- [ ] EDA enrichi HTML avec takeaways

---

### Phase V2-P2 — Features ciblées

**Objectif :** 7 familles de features causales, audit 0 violation, feature store V2
prêt pour les 3 stratégies.

**Livrables :**

- [MVP] `src/features/momentum.py` — V1 réutilisé, ajout multi-horizon D1 (1d, 7d, 14d, 30d, 90d)
- [MVP] `src/features/volatility.py` — V1 réutilisé, recalibré D1
- [MVP] `src/features/volume.py` — V1 réutilisé, recalibré D1
- [MVP] `src/features/derivatives.py` — funding zscore 7d/30d, OI pct_change, crowding flag, basis spot/perp
- [MVP] `src/features/cross_asset.py` — ratios pairwise (10 paires), corrélations rolling, beta vs BTC
- [MVP] `src/features/regime.py` — ADX, trend strength, vol regime quantile, Hurst, regime label
- [MVP] `src/features/calendar.py` — encodage cyclique, distance FOMC, distance halving
- [MVP] `configs/datasets/feature_store_v2.yaml`
- [MVP] `reports/V2_p2_feature_audit.html`
- [ENRICH] Feature selection automatisée (Boruta, LGBM importance + VIF)

**Critères d'acceptation :**

- 7 familles, chaque famille a tests de causalité unitaires
- `make audit` : 0 violation sur feature store V2
- LGBM sanity-check sur features V2 → AUC > V1 (~0.52 sur H1)
- Lecture feature store < 5s pour 5 actifs × 5 ans D1
- Matrice corrélation features auditée, top corrélations documentées
- Importance features documentée (top 20)

**Risques :**

- Trop de features cross-asset (5 actifs × 4 paires × 3 transforms = 60+ features) → feature selection LGBM importance + VIF
- Features dérivés non-disponibles avant listing perp → masquer proprement (NaN, pas 0)
- Calendrier features dominent à cause d'effets de session → tests d'isolation

**Durée :** 2 semaines.

#### Gate V2-P2

- [ ] 7 familles implémentées avec tests
- [ ] `make audit` 0 violation
- [ ] LGBM sanity AUC > V1
- [ ] Matrice corrélation et VIF auditées
- [ ] Feature store V2 partitionné parquet

---

### Phase V2-P3a — Stratégie directional ML D1 avec abstention

**Objectif :** classifieur 3-classes (long_edge / no_trade / short_edge) avec
abstention forcée massive via meta-labeling. Trade 30-80 fois par an et par actif,
pas 300+.

**Livrables :**

- [MVP] `src/strategies/directional_ml/classifier.py` — LGBM 3-classes
- [MVP] `src/strategies/directional_ml/meta_labeler.py` — filtre LGBM second étage
- [MVP] `src/strategies/directional_ml/strategy.py` — wrapper Strategy avec abstention
- [MVP] `scripts/train_directional_ml.py`
- [MVP] `reports/V2_p3a_directional_ml.html`
- [ENRICH] LSTM 3-classes en complément
- [ENRICH] Ensemble (LGBM + LSTM) moyenne pondérée

**Architecture clé :**

```
Primary classifier (LGBM 3-classes)
    ↓ → si prob_max < 0.55 → ABSTAIN forcé
    ↓ → sinon signal candidat
        ↓
Meta-labeler (LGBM binaire)
    Features = features primaires + prob_max + régime + funding + vol
    Label = trade_was_profitable_net_of_costs
    ↓ → si meta_prob < 0.55 → ABSTAIN
    ↓ → sinon → SIGNAL final
        ↓
Position sizing par confiance (max_scale × min(meta_prob, primary_prob_max))
```

**Critères d'acceptation :**

- Walk-forward 8 folds expanding D1 → Sharpe médian > 0.8 net (BTC + ETH minimum)
- Trades par an et par actif : 30-80 (pas 300+)
- Précision long/short net of costs > 55% sur fold OOS médian
- Hit rate cohérent BTC vs ETH (delta < 10%)
- SOL/BNB/AVAX entraînés mais non bloquants pour la gate (datasets plus courts)
- Ensemble (si livré) Sharpe ≥ best individual

**Risques :**

- Meta-labeling supprime trop de signaux → pas de trades du tout → relâcher seuil meta
- Abstention insuffisante → fallback : seuil prob_max élevé (0.60-0.65)
- LSTM D1 instable (peu de samples par fold) → focus LGBM, LSTM en confirmation seulement
- Concept drift entre folds anciens et récents → analyser stabilité par fold

**Durée :** 3-4 semaines.

#### Gate V2-P3a

- [ ] WF 8 folds Sharpe médian > 0.8 BTC + ETH
- [ ] 30-80 trades / an / actif
- [ ] Précision OOS > 55%
- [ ] Rapport HTML avec equity curves par fold
- [ ] Meta-labeler améliore primary (A/B documenté)

---

### Phase V2-P3b — Stratégie cross-sectional momentum

**Objectif :** ranker hebdomadaire des 5 actifs sur momentum composite, longer le top,
shorter le bottom. Position market-neutral par construction.

**Livrables :**

- [MVP] `src/strategies/cross_sectional/universe.py` — filtre liquidité dynamique (volume daily > seuil)
- [MVP] `src/strategies/cross_sectional/ranker.py` — momentum composite (returns 7d/14d/30d, vol-adjusted)
- [MVP] `src/strategies/cross_sectional/strategy.py` — rebalancing hebdo (lundi 00:00 UTC), turnover constraint
- [MVP] `scripts/backtest_cross_sectional.py`
- [MVP] `reports/V2_p3b_cross_sectional.html`
- [ENRICH] Variante rebalancing 3-day

**Architecture :**

```
Chaque lundi 00:00 UTC :
    1. Filtrer univers (volume > seuil rolling 30d)
    2. Ranker par score momentum composite
       (z-score combiné returns 7d/14d/30d, ajusté vol 30d)
    3. Long top 1-2 actifs (1/N), short bottom 1-2 actifs (1/N)
    4. Hold 1 semaine, rebalancer
    5. Si score top - bottom < seuil minimal → flat (no trade)
```

**Critères d'acceptation :**

- Walk-forward 8 folds : Sharpe médian > 0.8 net
- MaxDD < 25%
- Beta vs BTC < 0.3 (vraiment market-neutral)
- Turnover annuel raisonnable (~50-100 changements de position / an)
- Pas de période > 8 semaines en flat consécutives
- Décomposition par actif : pas un seul actif qui drive tout le PnL

**Risques :**

- 5 actifs c'est peu pour cross-sectional (idéal académique : 20-50) → accepter, documenter limitation
- SOL/AVAX corrélés (~0.7-0.8) → score ranking biaisé → tester sector neutralization simple
- Rebalancing weekly manque les retournements rapides → variante 3-day en enrich

**Durée :** 2 semaines.

#### Gate V2-P3b

- [ ] Sharpe WF médian > 0.8 net
- [ ] MaxDD < 25%
- [ ] Beta vs BTC < 0.3
- [ ] Rapport HTML avec décomposition par actif
- [ ] Turnover et coûts détaillés

---

### Phase V2-P3c — Stratégie funding carry

**Objectif :** capturer le funding payé par les longs perp en sur-leverage. Position
delta-neutral : short perp + long spot équipondéré, déclenchée seulement quand
funding annualisé > seuil, exit quand funding revient en moyenne.

**Livrables :**

- [MVP] `src/strategies/funding_carry/signal.py` — funding zscore + threshold (annualized > 15-20%)
- [MVP] `src/strategies/funding_carry/perp_spot_pair.py` — gestion paire short perp / long spot
- [MVP] `src/strategies/funding_carry/strategy.py` — orchestration entry/exit
- [MVP] `scripts/backtest_funding_carry.py`
- [MVP] `reports/V2_p3c_funding_carry.html`
- [ENRICH] Extension multi-actifs (5 actifs au lieu de BTC+ETH)

**Architecture :**

```
Entry conditions (BTC + ETH perps initialement) :
    - funding_8h > 0.005 (= 5.5% annualisé seuil bas)
    - ET funding_zscore_30d > 1.0
    - ET pas en circuit breaker
    →  open SHORT perp + open LONG spot (notional égal, leverage 1.5x perp max)

Exit conditions :
    - funding_8h < 0 (inversion) OU
    - funding_zscore_30d < 0 (mean reversion) OU
    - hold > 21 jours (time stop) OU
    - basis_spot_perp diverge > 1% (arbitrage cassé)

Risk per pair :
    - max 30% capital allocated par paire
    - leverage perp 1.5x maximum
    - daily PnL stop : -3% → exit immédiat
```

**Critères d'acceptation :**

- Walk-forward 8 folds : Sharpe médian > 1.0 net (carry est censé être plus stable)
- Funding rate cumulé positif par trade ≥ 80% des cas
- Beta vs BTC < 0.1 (vraiment delta-neutral)
- Pas de drawdown > 8% sur n'importe quelle paire (sinon problème delta-neutralité)
- Coûts perp + spot bien comptabilisés (frais × 4 entrées/sorties + funding intégré)

**Risques :**

- Liquidation short perp en bull violent → leverage strict 1.5x, monitoring continu
- Basis divergence (spot/perp) en stress → exit auto si basis > 1%
- Funding peut rester négatif long → time stop 21j, pas de moyennage à la baisse
- Données funding incomplètes pour SOL/BNB/AVAX en 2021 → focus BTC/ETH initial, extension en enrich

**Durée :** 2-3 semaines.

#### Gate V2-P3c

- [ ] Sharpe WF médian > 1.0 net BTC + ETH
- [ ] Funding cumulé positif ≥ 80% trades
- [ ] Beta vs BTC < 0.1
- [ ] Pas de DD > 8% par paire
- [ ] Coûts complets documentés (frais × 4 + funding)

---

### Phase V2-P4 — Validation robuste

**Objectif :** certifier honnêtement la performance des 3 stratégies prises
individuellement. Décision go/no-go pour paper trading.

**Livrables :**

- [MVP] `src/validation/monte_carlo.py` — bootstrap trades + block bootstrap returns
- [MVP] `src/validation/regime_analysis.py` — performance par régime de marché
- [MVP] `scripts/stress_costs.py` — coûts × 1.5, × 2, slippage × 2, funding × 2
- [MVP] `scripts/sensitivity_analysis.py` — variation hparams ± 10%
- [MVP] `scripts/determinism_test.py` — 5 seeds (pas 10, gain de temps)
- [MVP] `reports/V2_p4_full_validation.html`
- [ENRICH] Walk-forward rolling en plus d'expanding (cohérence)

**Critères d'acceptation :**

- WF expanding 8 folds par stratégie : Sharpe médian dans les seuils respectifs (P3a/b/c)
- Monte Carlo 10000 simulations : médiane Sharpe > 0.8, 5e centile > 0
- Régimes définis (bull 2020-2021, bear 2022, range 2023, recovery 2024+) :
  positif dans ≥ 3/4 régimes par stratégie
- Stress coûts × 1.5 + slippage × 1.5 → toutes stratégies restent positives
- Sensibilité ± 10% hparams : variation Sharpe < 30%
- Déterminisme 5 seeds : std/médiane < 25%

**Risques :**

- Monte Carlo P5 < 0 → la stratégie concernée ne va pas en paper trading
- Stress négatif → relâcher hypothèses (frais maker plutôt que taker)
- Régimes : SOL/AVAX manquent de bull 2020 (listings tardifs) → analyser sur période disponible

**Durée :** 2-3 semaines.

#### Gate V2-P4

- [ ] WF 8 folds par stratégie : Sharpe médian dans seuils
- [ ] Monte Carlo P5 > 0 (toutes stratégies)
- [ ] ≥ 3 régimes / 4 positifs par stratégie
- [ ] Stress combo positif
- [ ] Rapport `V2_p4_full_validation.html` avec décision go/no-go

---

### Phase V2-P5 — Portfolio allocator + risk overlay

**Objectif :** combiner les 3 stratégies en un portefeuille équilibré avec budgets
de vol par stratégie et circuit breakers globaux. Pas de risk management agressif
(pas de capital réel), juste une orchestration propre.

**Livrables :**

- [MVP] `src/portfolio/allocator.py` — allocator equal-risk (vol-targeted par strat)
- [MVP] `src/portfolio/risk_overlay.py` — circuit breakers globaux (DD daily/weekly/total)
- [MVP] `src/risk/sizing.py` — vol target par stratégie + confidence modulation
- [MVP] `src/risk/stops.py` — ATR stop (uniquement pour directional ML, les autres ont leur logique)
- [MVP] `scripts/backtest_portfolio.py`
- [MVP] `reports/V2_p5_portfolio_ablation.html`

**Architecture allocator :**

```
target_portfolio_vol = 15% annualized

per strategy :
    weight_strat = target_strat_vol / realized_strat_vol_60d
    weight_strat capped at 1/N_strategies × 1.5 (max 50% par strat à 3 strats)

global :
    rescale weights so portfolio vol = target_portfolio_vol
    rebalance weights weekly

circuit breakers :
    daily DD > 4% → pause new entries 24h (sauf carry, qui est slow)
    weekly DD > 10% → halt 1 semaine (toutes stratégies)
    total DD from peak > 25% → full halt, manual reset
```

**Critères d'acceptation :**

- Sharpe portfolio > meilleur Sharpe individuel (preuve de diversification)
- MaxDD portfolio < min(MaxDD individuels) × 0.8
- Corrélation realized entre stratégies < 0.5
- Ablation : retirer chaque strat → analyse impact Sharpe global
- Circuit breakers testés sur crashs historiques (mai 2021, juin 2022, FTX nov 2022)

**Durée :** 1-2 semaines.

#### Gate V2-P5

- [ ] Sharpe portfolio > best individual
- [ ] MaxDD portfolio réduit
- [ ] Corrélation realized < 0.5
- [ ] Ablation par stratégie documentée
- [ ] Circuit breakers testés sur crashs

---

### Phase V2-P6 — Paper trading multi-stratégie

**Objectif :** confronter le système à la réalité opérationnelle. Le résultat de
cette phase **est** le résultat final V2.

**Livrables :**

- [MVP] `src/paper/websocket.py` — WS Binance kline_1d + markPrice + fundingRate (5 actifs spot + perps)
- [MVP] `src/paper/inference.py` — LiveInferenceService (3 stratégies en parallèle)
- [MVP] `src/paper/executor.py` — BinanceTestnetExecutor (spot + perp testnet)
- [MVP] `src/paper/reconciliation.py` — job quotidien backtest vs paper
- [MVP] `docs/runbook_paper.md` — démarrage, checks, incidents, arrêt
- [MVP] Cron jobs systemd ou supervisord
- [ENRICH] Hot-reload models from MLflow Registry

**Critères d'acceptation :**

- 12+ semaines de paper trading sans incident majeur (uptime > 95%)
- Écart `|Sharpe_paper - Sharpe_backtest| / Sharpe_backtest < 30%` par stratégie
- Sharpe portfolio paper > 1 net
- MaxDD portfolio paper < 15%
- Réconciliation quotidienne fonctionnelle
- Si écart > 30% sur 14 jours → alerte + investigation
- Au moins 1 stratégie reste positive même si une autre devient négative

**Risques :**

- WS Binance instable → reconnexion exponentielle, détection gaps > 1d
- Divergence paper/backtest > 30% → retour V2-P4 (recalibration cost model)
- Sharpe paper < 0.5 → résultat honnête, V2 reste un succès méthodologique
- Infrastructure locale fragile → runbook + redémarrage automatique
- Période paper non représentative (12 sem peut être hors régime) → documenter

**Durée :** 2-3 semaines de développement, 12+ semaines de running.

#### Gate V2-P6 (critère de réussite projet)

- [ ] 12+ semaines paper trading consécutives
- [ ] Sharpe portfolio paper > 1 net
- [ ] MaxDD portfolio paper < 15%
- [ ] Écart backtest/paper < 30% par stratégie
- [ ] Au moins 1 stratégie positive en permanence
- [ ] Réconciliation quotidienne sans divergence majeure

---

### Phase V2-P7 — Monitoring & industrialisation

**Objectif :** rendre le système maintenable dans la durée, détecter dérives,
alerter. Démarre en parallèle de V2-P6 paper running.

**Livrables :**

- [MVP] `src/monitoring/dashboard.py` — Streamlit multi-pages (Overview, Strategies, Trades, Features, System)
- [MVP] `src/monitoring/drift.py` — KS-test journalier sur features
- [MVP] `src/monitoring/alerts.py` — Telegram (trades, DD, drift, disconnect)
- [ENRICH] `scripts/retrain_quarterly.py` — pipeline réentraînement (à exécuter au moins 1 fois)
- [ENRICH] MLflow Registry promotion/rollback

**Critères d'acceptation :**

- Dashboard accessible localement avec refresh 60s
- Drift detection : alerte si p-value KS < 0.01 sur 7j
- Alertes Telegram fonctionnelles (test envoi)
- Système tourne 1 semaine sans intervention manuelle

**Durée :** 2 semaines setup initial, puis continu.

#### Gate V2-P7

- [ ] Dashboard fonctionnel
- [ ] Drift detection actif
- [ ] Alertes Telegram testées
- [ ] 1 semaine autonome sans intervention

---

## 5. Roadmap V1.5 → V2

```
V1.5 livré et stable
    │
    ▼
V2-P0 : Reformulation D1 (resampling, cost model perp, baselines D1)
    │     Reuse: V1 ingestion, V1 feature engineering, V1 backtest engine, V1 audit
    │     New: D1 dataset 5 actifs, perp engine, triple barrière cost-aware
    ▼
V2-P1 : Données enrichies (funding + OI + macro + calendrier, DVC)
    │
    ▼
V2-P2 : Features ciblées (7 familles)
    │
    ▼
V2-P3a : Directional ML D1 avec abstention + meta-labeling
    │     [Gate critique] Si Sharpe WF < 0.8 → tuning, sinon adopter
    ▼
V2-P3b : Cross-sectional momentum hebdo
    │     [Gate critique] Si Sharpe WF < 0.8 → tuning, sinon adopter
    ▼
V2-P3c : Funding carry (short perp + long spot)
    │     [Gate critique] Si Sharpe WF < 1.0 → relâcher seuils funding, sinon adopter
    ▼
V2-P4 : Validation robuste (WF 8+ + MC + régimes + stress + sensibilité + déterminisme)
    │     [Gate critique] Si MC P5 < 0 sur ≥ 2 strats → STOP, pas de paper trading
    ▼
V2-P5 : Portfolio allocator + risk overlay
    │     [Gate] Sharpe portfolio > best individual
    ▼
V2-P6 : Paper trading 12+ sem multi-stratégie
    │     Réconciliation quotidienne
    │     Si écart > 30% → retour V2-P4 (recalibration)
    │     Si Sharpe paper < 0.5 → résultat honnête, V2 done en CV
    ▼
V2-P7 : Monitoring (dashboard, drift, alertes) — en parallèle de V2-P6
    │
    ▼
V2 DONE
    │
    Décision V3 conditionnelle :
    ├── Paper trading 12+ sem stable et positif → V3 = capital réel
    ├── Paper trading décevant → V3 = autres approches recherche
    └── Tous les cas : CV V2 fort grâce à la rigueur méthodologique
```

---

## 6. Critères de réussite V2 (récapitulatif)

### Réussite "trading"

- WF 8 folds : Sharpe médian dans les seuils par stratégie (0.8 / 0.8 / 1.0)
- Monte Carlo P5 > 0 par stratégie
- Stress coûts × 1.5 + slippage × 1.5 positif
- Paper trading 12+ semaines : Sharpe portfolio > 1 net, MaxDD < 15%
- Écart backtest/paper < 30%

### Réussite "infrastructure"

- DVC pipeline reproductible
- Audit leakage 0 violation sur feature store V2
- WebSocket live stable > 95% uptime
- Réconciliation quotidienne sans divergence majeure
- Dashboard, drift detection, alertes opérationnels

### Réussite "CV"

- Repository GitHub propre, README détaillé, rapports HTML générés
- Pipeline ML/DL end-to-end documenté
- 3 stratégies quant déployables sur exchange real
- 12+ semaines de paper trading data publiable
- Code de qualité : lint, type, tests > 250 passing

---

## 7. Risques V2 et mitigations

| Risque | Probabilité | Impact | Mitigation |
|---|---|---|---|
| Aucune stratégie ne passe sa gate Sharpe | Moyenne | Critique | Acceptable si documenté, V2 reste un succès méthodologique |
| Une seule stratégie passe la gate (sur 3) | Élevée | Moyen | Continuer en mono-stratégie, accepter perte de diversification |
| Paper trading diverge du backtest > 30% | Moyenne | Élevé | Recalibration cost model, investigation slippage réel |
| Scope creep V2 → V3 | Élevée | Élevé | Hors scope explicite : pas de TFT, pas d'AE, pas d'on-chain, pas de capital réel |
| Burnout 4 mois projet | Moyenne | Élevé | Livrables par phase, pauses, résultats visibles tôt (P0 baselines D1) |
| Infrastructure paper trading fragile | Moyenne | Moyen | Runbook, redémarrage auto, monitoring |
| Features dérivés indisponibles SOL/AVAX 2021 | Élevée | Faible | Mask NaN, période adaptée par actif |
| Régime crypto change pendant paper trading | Faible | Moyen | Documenter régime de la période, accepter |
| Compute insuffisant pour LSTM ensembles | Faible | Faible | LGBM seul si nécessaire, RTX 4060 largement suffisant en D1 |
| Liquidations short perp en stress (carry) | Moyenne | Moyen | Leverage 1.5x max, daily DD stop -3%, monitoring continu |

---

## 8. Stratégie compute V2

| Composant | Local RTX 4060 | RunPod A40 | Notes |
|---|---|---|---|
| Resampling H1 → D1 | ✅ | — | Polars, < 5 min |
| Feature engineering V2 | ✅ | — | < 10 min pour 5 actifs |
| LGBM par stratégie | ✅ | — | < 5 min par strat |
| LSTM D1 (peu de samples) | ✅ | — | < 5 min |
| Walk-forward 8 folds × 3 strats | ✅ | — | < 30 min total |
| Monte Carlo 10k | ✅ | — | CPU only, < 5 min |
| Paper trading inference | ✅ | — | CPU only, < 1s par signal |
| Dashboard Streamlit | ✅ | — | CPU only |

**Budget RunPod estimé V2 : 0 USD (le D1 + 5 actifs reste léger). Aucune dépendance externe critique.**

---

## 9. Décision V3 conditionnelle (hors scope V2)

À l'issue de V2-P6, décision binaire :

**Si V2-P6 réussit (Sharpe paper > 1, écart < 30%, 12+ sem stable) :**
→ V3 = passage capital réel progressif (start 500-1000€, scaling après 3 mois live positif)

**Si V2-P6 partiel (1 ou 2 strats positives, Sharpe portfolio 0.3-1) :**
→ V3 = focus sur les stratégies qui ont marché, abandon des autres, paper trading prolongé 6 mois

**Si V2-P6 échoue (Sharpe paper < 0.3 ou écart > 50%) :**
→ V3 hors scope. Documenter honnêtement, capitaliser CV sur infrastructure et méthodologie, passer à autre chose

Aucun engagement implicite à passer en V3 — la V2 est complète à elle seule.
