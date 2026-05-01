# execution_plan_v2.md

# Plan d'exécution V2 — Performance, robustesse et investissement

## Système de Trading Crypto Deep Learning BTC/ETH

> **Positionnement V2 :** extension logique de la V1, orientée vers la validation
> d'un edge réel. La V2 ne promet rien — elle mesure honnêtement si un signal
> exploitable existe, et si oui, le confronte à la réalité via paper trading.

---

## 1. Objectif V2

Reprendre la plateforme V1 stabilisée et l'étendre vers un système de recherche
quant personnel avec :

- Données multi-sources (dérivés, on-chain, macro, sentiment).
- Features avancées (9 familles, régime, cross-asset).
- Modèles avancés (TFT, meta-labeling, ensemble hétérogène).
- Validation robuste (Monte Carlo, stress, régimes, déterminisme).
- Risk management complet (sizing vol, stops, circuit breakers).
- Paper trading live 8+ semaines avec réconciliation.
- Monitoring (dashboard, drift, alertes).

La V2 est un système de *recherche*, pas un système de *trading* garanti rentable.

---

## 2. Prérequis V1

La V2 ne commence **que** si toutes les gates V1 sont passées :

- [ ] Gate V1-P0 : repo + CI + MLflow + démo
- [ ] Gate V1-P1 : dataset 4 ans + labels + audit leakage 0
- [ ] Gate V1-P2 : engine backtest + 3 baselines + rapport HTML
- [ ] Gate V1-P3 : feature store + LSTM + Transformer + audit 0
- [ ] Gate V1-P4 : walk-forward + rapport final + research report + README
- [ ] V1.5 (recommandée mais non bloquante) : funding rate + DVC minimal

**Critère supplémentaire :** le repo V1 est stable — `make lint && make type &&
make test` passent sans warning non résolu.

---

## 3. Scope V2

### Inclus

| Dimension            | Scope V2                                                       |
|----------------------|----------------------------------------------------------------|
| Données supplémentaires | Dérivés (funding, OI, long/short), on-chain BTC+ETH, macro, sentiment light |
| Features             | 9 familles : +dérivés, on-chain, cross-asset, régime, calendrier, sentiment |
| Auto-encodeur        | Denoising AE avec protocole go/no-go strict                    |
| Modèles              | TFT, meta-labeling, ensemble hétérogène (LGBM+LSTM+Transformer)|
| Tuning               | Optuna walk-forward 200 trials                                  |
| Losses               | FocalLoss, MagnitudeWeightedCE                                  |
| Validation           | Walk-forward 8+ folds, Monte Carlo, régimes, stress, sensibilité|
| Risk management      | Sizing vol cible, stops ATR+trailing, regime filter, circuit breakers |
| Paper trading        | Binance testnet, 8+ semaines, réconciliation quotidienne        |
| Monitoring           | Dashboard Streamlit, drift KS, alertes Telegram                 |
| Réentraînement       | Pipeline trimestriel, MLflow Registry, rollback                 |
| Pipeline data        | DVC complet multi-stages                                        |

### Hors scope V2 (recherche optionnelle)

| Élément                  | Raison                                           |
|--------------------------|--------------------------------------------------|
| RL (PPO, A2C)            | Trop instable en solo, pas de valeur ajoutée prouvée |
| TimeGAN / diffusion      | Intéressant mais pas prioritaire pour edge réel     |
| FinBERT / NLP avancé     | 3-4 semaines d'effort, ROI incertain                |
| Foundation models TS     | Dépend du compute, explorer seulement si GB10 dispo |
| Microstructure tick      | Change la nature du projet, hors scope swing        |
| Trading réel avec capital| Pas avant 12+ semaines de paper trading positif     |

---

## 4. Phases V2

### Vue d'ensemble

| Phase   | Thème                          | Durée cible  | Gate de sortie                                  |
|---------|--------------------------------|-------------|--------------------------------------------------|
| V2-P1   | Données enrichies              | 3-4 sem     | Pipeline DVC complet, données 4 ans multi-sources |
| V2-P2   | Features avancées + AE         | 3-4 sem     | 9 familles + AE go/no-go + audit 0               |
| V2-P3   | Modèles avancés                | 4-6 sem     | TFT + meta + ensemble > LGBM sur 2 régimes       |
| V2-P4   | Validation robuste             | 3-4 sem     | WF 8+, MC, stress, sensibilité — rapport honnête  |
| V2-P5   | Risk management                | 2-3 sem     | Sizing + stops + breakers intégrés, Sharpe ↑      |
| V2-P6   | Paper trading                  | 8-12 sem    | Écart backtest/paper < 30%, Sharpe paper > 1       |
| V2-P7   | Monitoring & industrialisation | 2-3 sem + continu | Dashboard, drift, alertes, retrain         |

**Total développement : 4-6 mois (hors temps de paper trading).**

---

### Phase V2-P1 — Données enrichies

**Objectif :** Ingestion multi-sources (dérivés, on-chain, macro, sentiment light),
pipeline DVC reproductible, qualité données validée.

**Livrables :**
- `src/data/ingestion/derivatives.py` — funding rate, OI, long/short ratio Binance
- `src/data/ingestion/onchain_btc.py` — NUPL, MVRV, SOPR, exchange netflow, active addresses
- `src/data/ingestion/onchain_eth.py` — gas, TVL, staking, burn/issuance
- `src/data/ingestion/macro.py` — DXY, TNX, VIX, S&P500, NASDAQ via yfinance
- `src/data/ingestion/sentiment_fgi.py` — Fear & Greed Index
- `data/external/calendar.yaml` — FOMC, halvings, upgrades ETH
- `dvc.yaml` + `params.yaml` complets (tous stages)
- `notebooks/V2_eda_enriched.ipynb` exporté HTML

**Critères d'acceptation :**
- `dvc repro` reconstruit tout depuis zéro en < 45 min
- Couverture ≥ 4 ans sur toutes sources (avec forward-fill documenté)
- Chaque source a `_ffill_age_hours` pour tracer la fraîcheur
- Tests d'intégration passent
- EDA enrichi montre 5 takeaways par nouvelle source

**Risques :**
- Glassnode payant → fallback sources publiques (bitcoin-data.com)
- Etherscan rate limit → clé API gratuite, retry
- yfinance instable → cache local, retry
- Fear & Greed API down → cache 24h, fallback NaN

**Durée :** 3-4 semaines.

#### Gate V2-P1

- [ ] `dvc repro` reconstruit tout en < 45 min
- [ ] Couverture ≥ 4 ans toutes sources
- [ ] Forward-fill documenté avec `_ffill_age_hours`
- [ ] Tests intégration passent
- [ ] EDA enrichi exporté HTML

---

### Phase V2-P2 — Features avancées + auto-encodeur

**Objectif :** Feature store complet 9 familles + auto-encodeur validé ou rejeté.

**Livrables :**
- `src/features/derivatives.py` — funding zscore, OI pct_change, crowding flag
- `src/features/onchain.py` — métriques + zscore + pct_change + staleness
- `src/features/cross_asset.py` — ETH/BTC ratio, corrélations rolling macro
- `src/features/regime.py` — ADX, trend strength, Hurst, regime_label composite
- `src/features/calendar.py` — encodage cyclique, distance FOMC/halving
- `src/features/sentiment.py` — FGI zscore + regime
- `src/models/denoising_ae/` — model, data, train
- `reports/V2_ae_validation.md` — décision go/no-go documentée
- Feature store V2 partitionné parquet

**Critères d'acceptation :**
- 9 familles features, chacune avec tests causalité
- `make audit` : 0 violation sur feature store V2
- Feature store lecture < 5s pour 4 ans H1 BTC+ETH
- AE validé (gain AUC ≥ +1pt sur ≥ 2 régimes) ou rejeté (documenté)
- LGBM refait avec features V2 → hausse AUC vs V1

**Risques :**
- AE ne donne rien → prévu, documenter et retirer du pipeline
- Trop de features corrélées → matrice corrélation, VIF, feature selection
- Build du feature store lent → paralléliser par famille, cache

**Durée :** 3-4 semaines.

#### Gate V2-P2

- [ ] 9 familles implémentées, tests causalité
- [ ] `make audit` : 0 violation
- [ ] AE décision documentée
- [ ] LGBM V2 AUC > LGBM V1 AUC
- [ ] Matrice corrélation auditée

---

### Phase V2-P3 — Modèles avancés

**Objectif :** TFT, meta-labeling, ensemble hétérogène, losses orientées décision.
Le meilleur modèle doit battre LGBM sur 2+ régimes.

**Livrables :**
- `src/models/tft/model.py` + `train.py`
- `src/training/losses.py` — FocalLoss, MagnitudeWeightedCE
- `src/models/meta_labeling/meta.py` + `train.py`
- `src/models/ensemble.py` — EnsembleClassifier hétérogène
- `src/training/tuning.py` — Optuna walk-forward
- `configs/tuning/transformer_search_v1.yaml`
- `notebooks/V2_tft_interpretability.ipynb`
- `reports/V2_dl_vs_baselines.html`

**Critères d'acceptation :**
- TFT entraîné, métriques loggées (si OOM → réduire encoder_length)
- Losses FocalLoss + MagnitudeWeighted testées (reproduisent CE si gamma=0)
- Ensemble 5-seed stable (std Sharpe / médiane < 20%)
- Meta-labeling : réduction trades ~30%, précision en hausse
- Optuna 200 trials exécuté (RunPod si > 3 jours local)
- Rapport benchmark V2 complet
- **Gate critique :** meilleur DL bat LGBM ≥ 2pt AUC sur BTC ET ETH, PF supérieur
  sur ≥ 2 régimes. Sinon → retour tuning ou révision features.

**Risques :**
- TFT trop lourd (encoder_length=168, batch=32) → RunPod ou réduire à 96
- Tuning Optuna 200 trials = 2-4 jours local → acceptable avec pruning
- Meta-labeling n'améliore rien → documenter, garder comme optionnel
- DL ne bat pas LGBM malgré features enrichies → résultat honnête et important

**Durée :** 4-6 semaines.

#### Gate V2-P3

- [ ] LSTM + Transformer + TFT + Ensemble entraînés
- [ ] Ensemble 5-seed : std/médiane Sharpe < 20%
- [ ] Meilleur DL bat LGBM ≥ 2pt AUC sur BTC ET ETH
- [ ] PF backtest supérieur sur ≥ 2 régimes
- [ ] Meta-labeling testé, résultat documenté
- [ ] Rapport benchmark V2 HTML

---

### Phase V2-P4 — Validation robuste

**Objectif :** Certifier honnêtement la performance. C'est la phase la plus
intellectuellement honnête du projet. Si les résultats ne passent pas,
on n'avance pas.

**Livrables :**
- `src/validation/monte_carlo.py`
- `src/validation/regime_analysis.py`
- `scripts/stress_costs.py`
- `scripts/sensitivity_analysis.py`
- `scripts/determinism_test.py`
- `reports/V2_full_validation.html`

**Critères d'acceptation :**
- Walk-forward expanding 8+ folds → Sharpe médian > 1
- Walk-forward rolling 8+ folds → cohérent avec expanding
- Monte Carlo 10000 simulations : médiane Sharpe > 1, 5e centile > 0
- Régimes : utilisable dans ≥ 3 régimes / 4
- Stress coûts (frais × 2, slippage × 2) → système reste positif
- Sensibilité : variation ± 10% hparams ne détruit pas la perf
- Déterminisme : 10 seeds → std/médiane < 20%
- Rapport consolidé avec décision go/no-go P5

**Risques :**
- Résultats décevants → accepter honnêtement, documenter, décider si continuer
- Monte Carlo 5e centile < 0 → pas de passage en paper trading
- Stress coûts négatif → retour risk management ou features

**Durée :** 3-4 semaines.

#### Gate V2-P4

- [ ] WF 8+ folds : Sharpe médian > 1
- [ ] Monte Carlo P5 Sharpe > 0
- [ ] ≥ 3 régimes / 4 utilisables
- [ ] Stress combo (frais × 1.5 + slippage × 1.5) positif
- [ ] std/médiane seeds < 20%
- [ ] Rapport V2_full_validation.html avec décision go/no-go

---

### Phase V2-P5 — Risk management

**Objectif :** Transformer le signal probabiliste en décisions de taille optimales
avec garde-fous. Améliorer Sharpe net et réduire MaxDD.

**Livrables :**
- `src/risk/sizing.py` — vol target + confidence modulation + Kelly capped (ref)
- `src/risk/stops.py` — ATR stop, trailing stop, time stop
- `src/risk/regime_filter.py` — multiplicateur par régime
- `src/risk/circuit_breakers.py` — DD daily/hebdo/equity
- `src/risk/risk_manager.py` — orchestrateur + wrapper RiskManagedStrategy
- `reports/V2_risk_ablation.html`

**Critères d'acceptation :**
- Sizing vol cible → Sharpe net en hausse vs V2-P4
- Stops intégrés au backtest
- Regime filter opérationnel
- Circuit breakers testés sur crashs historiques (mars 2020, mai 2021, FTX nov 2022)
- Ablation par composant : chaque brique a un rapport A/B
- **Gate critique :** Sharpe net ↑, MaxDD ↓, Calmar > 1.5

**Risques :**
- Over-optimization du risk → test OOS strict (pas de tuning sur test)
- Circuit breakers trop agressifs → paramétrer conservativement
- Stops trop serrés → ATR mult ≥ 2.5

**Durée :** 2-3 semaines.

#### Gate V2-P5

- [ ] Sizing vol → Sharpe net en hausse
- [ ] Stops intégrés
- [ ] Circuit breakers testés sur crashs historiques
- [ ] Calmar > 1.5
- [ ] Rapport ablation par composant

---

### Phase V2-P6 — Paper trading live

**Objectif :** Confronter le système à la réalité opérationnelle sans capital réel.
C'est la seule mesure honnête de l'écart sim-to-real.

**Livrables :**
- `src/paper/websocket.py` — WS Binance kline_1h + markPrice + fundingRate
- `src/paper/inference.py` — LiveInferenceService (ensemble + scaler + meta + risk)
- `src/paper/executor.py` — BinanceTestnetExecutor (ordres async, réconciliation)
- `src/paper/reconciliation.py` — job quotidien backtest vs paper
- `docs/runbook_paper.md` — démarrage, checks, incidents, arrêt

**Critères d'acceptation :**
- 8+ semaines de paper trading sans incident majeur
- Écart `|Sharpe_paper - Sharpe_backtest| / Sharpe_backtest < 30%`
- Sharpe paper > 1 net de coûts
- MaxDD paper < 15%
- Performance stable sur BTC ET ETH
- Réconciliation quotidienne fonctionnelle
- Si écart > 20% sur 14 jours → alerte + investigation

**Risques :**
- WS Binance instable → reconnexion exponentielle, détection gaps
- Divergence paper/backtest > 30% → retour V2-P4 (recalibration)
- Sharpe paper < 0.5 → pas de go pour investissement réel
- Infrastructure locale fragile → runbook + redémarrage automatique

**Durée :** 8-12 semaines de running (2-3 semaines de développement).

#### Gate V2-P6 (critère de réussite projet)

- [ ] 8+ semaines de paper trading
- [ ] Sharpe paper > 1 net
- [ ] MaxDD paper < 15%
- [ ] Écart backtest/paper < 30%
- [ ] Perf stable BTC ET ETH
- [ ] Réconciliation quotidienne sans divergence majeure

---

### Phase V2-P7 — Monitoring & industrialisation

**Objectif :** Rendre le système maintenable dans la durée, détecter les dérives,
alerter, réentraîner.

**Livrables :**
- `src/monitoring/dashboard.py` — Streamlit multi-pages
- `src/monitoring/drift.py` — KS-test horaire, PSI catégoriel
- `src/monitoring/alerts.py` — Telegram (trades, DD, drift, disconnect)
- `scripts/retrain_quarterly.py` — pipeline réentraînement
- MLflow Registry : promotion/rollback modèles
- `docs/runbook_retrain.md`

**Critères d'acceptation :**
- Dashboard accessible localement avec refresh 30s
- Drift detection : alerte si p-value KS < 0.01 sur 7j, > 20% features driftent
- Alertes Telegram fonctionnelles (test envoi)
- Réentraînement trimestriel testé de bout en bout
- Rollback modèle en < 5 min via MLflow Registry
- Système tourne 1 semaine sans intervention

**Durée :** 2-3 semaines setup initial, puis continu.

#### Gate V2-P7

- [ ] Dashboard fonctionnel
- [ ] Drift detection actif
- [ ] Alertes Telegram testées
- [ ] Réentraînement trimestriel documenté et testé
- [ ] Rollback < 5 min
- [ ] 1 semaine autonome sans intervention

---

## 5. Roadmap V1 → V2

Séquence stricte — chaque étape est un incrément testable :

```
V1 livrée et stable
    │
    ▼
V1.5 (optionnel) : funding rate + DVC minimal
    │
    ▼
V2-P1 : Enrichir données (dérivés → on-chain → macro → sentiment)
    │        Chaque source ajoutée avec tests, audit leakage
    │        Pipeline V1 continue de fonctionner (nouvelles sources optionnelles via config)
    ▼
V2-P2 : Étendre features (9 familles + AE go/no-go)
    │        Chaque famille activable par config
    │        Refaire LGBM baseline avec features complètes → mesurer l'apport
    ▼
V2-P3 : Modèles avancés (losses → TFT → tuning → ensemble → meta)
    │        Chaque modèle benchmarké vs meilleure stratégie V1
    │        Si DL ne bat pas LGBM V2 → retour features ou accepter
    ▼
V2-P4 : Validation robuste (WF 8+ → MC → régimes → stress → seeds)
    │        Rapport honnête, décision go/no-go
    │        Si Monte Carlo P5 < 0 → STOP, pas de paper trading
    ▼
V2-P5 : Risk management (sizing → stops → regime → breakers)
    │        Ablation par composant
    │        Sharpe ↑, MaxDD ↓ requis
    ▼
V2-P6 : Paper trading (8+ semaines)
    │        Réconciliation quotidienne
    │        Si écart > 30% → retour V2-P4
    ▼
V2-P7 : Monitoring (dashboard → drift → alertes → retrain)
    │
    ▼
Décision investissement réel
    │
    Seulement si TOUS les critères sont remplis :
    ├── Paper trading 12+ semaines positif
    ├── Sharpe paper > 1 stable
    ├── MaxDD paper < 15%
    ├── Écart backtest/paper < 30%
    ├── Capital = capital perdable intégralement
    └── Sizing conservateur (max 1-2% risque par trade)
```

---

## 6. Go/no-go avant capital réel

**Critères absolus — tous doivent être remplis :**

1. Paper trading 12+ semaines consécutives (pas 8 bonnes semaines sur 20)
2. Sharpe paper > 1 net de tous les coûts
3. MaxDD paper < 15%
4. Écart Sharpe backtest vs paper < 30%
5. Performance positive sur BTC ET ETH
6. Circuit breakers testés et fonctionnels
7. Dashboard monitoring opérationnel
8. Drift detection actif sans faux positifs massifs
9. Procédure de rollback testée
10. Capital envisagé = capital qu'on peut perdre intégralement sans conséquence

**Si un seul critère n'est pas rempli → pas de capital réel.**

**Sizing initial :** max 5% du capital par position, max 1-2% de risque par trade.
Augmentation progressive uniquement après 3 mois de live positif.

---

## 7. Critères de réussite V2

### Robustesse

- WF 8+ folds : Sharpe médian > 1
- Monte Carlo : P5 Sharpe > 0, médiane > 1
- Régimes : positif dans ≥ 3/4 régimes
- Stress coûts × 2 : système reste positif
- Multi-seeds : std/médiane < 20%

### Paper trading

- 8+ semaines sans incident majeur
- Écart backtest/paper < 30%
- Sharpe paper > 1 net

### Performance nette

- Sharpe > 1 net (frais + slippage + funding)
- Profit Factor > 1.4
- Calmar > 1.5

### Drawdown

- MaxDD < 15% en paper
- Circuit breakers testés (crashs historiques)

### Monitoring

- Dashboard uptime > 99%
- Drift detection : < 5% faux positifs
- Alertes Telegram : latence < 30s
- Réentraînement trimestriel exécuté au moins 1 fois

---

## 8. Risques V2 et mitigations

| Risque                                | Prob.   | Impact   | Mitigation                                              |
|----------------------------------------|---------|----------|----------------------------------------------------------|
| Overfit malgré validation robuste      | Moyenne | Critique | Monte Carlo + stress + multi-seeds + paper trading        |
| Pas d'edge réel (résultat nul)         | Élevée  | Élevé    | Accepter honnêtement. V2 reste une réussite d'apprentissage |
| Changement de régime post-V2-P4        | Moyenne | Élevé    | Regime detection + réentraînement trimestriel              |
| API exchange / ruptures données        | Moyenne | Moyen    | Multi-source + cache local + tests intégration             |
| Scope creep V2 → V3                    | Élevée  | Élevé    | Hors scope explicite. Pas de RL, pas de NLP, pas de tick   |
| Paper trading diverge du backtest      | Moyenne | Élevé    | Réconciliation quotidienne, seuil alerte 20%               |
| Burnout 6 mois de projet              | Moyenne | Élevé    | Livrables par phase, pauses, résultats visibles            |
| Capital réel trop tôt                  | Moyenne | Critique | 10 critères go/no-go absolus, engagement écrit             |
| Compute insuffisant pour TFT           | Faible  | Moyen    | RunPod ponctuel, réduire encoder_length                    |
| Drift non détecté → pertes silencieuses| Faible  | Élevé    | KS-test horaire, seuil conservateur, alerte Telegram       |

---

## 9. Stratégie compute V2

| Composant                | Local RTX 4060 | RunPod A40 | Notes                              |
|--------------------------|----------------|------------|-------------------------------------|
| Feature engineering V2   | ✅             | —          | Polars, < 15 min                    |
| LGBM V2 baseline        | ✅             | —          | < 2 min                             |
| LSTM / Transformer       | ✅             | —          | Identique V1                        |
| TFT (encoder=96, bs=32)  | ✅             | —          | ~3-4 Go VRAM, ~1-2h                 |
| TFT (encoder=168, bs=32) | ⚠️ tight       | ✅         | ~5-6 Go VRAM, RunPod si OOM         |
| AE denoising             | ✅             | —          | < 30 min                            |
| Optuna 200 trials × WF   | ⚠️ 2-4 jours  | ✅ 4-8h    | Local acceptable, RunPod si pressé  |
| Monte Carlo 10k          | ✅             | —          | CPU only, < 10 min                  |
| Paper trading inference   | ✅             | —          | CPU only, < 2s par signal           |
| Dashboard Streamlit       | ✅             | —          | CPU only                            |

**Budget RunPod estimé V2 :** 20-50 USD total (tuning + TFT si besoin).
**Rien de critique ne dépend du GB10 ou du A3000.**
