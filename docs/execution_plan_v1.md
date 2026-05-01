# execution_plan_v1.md

# Plan d'exécution V1 — MVP CV-friendly

## Système de Trading Crypto Deep Learning BTC/ETH

> **Positionnement V1 :** plateforme de recherche ML/DL sur séries temporelles financières,
> avec pipeline anti-leakage, backtesting réaliste et validation walk-forward.
> La V1 ne prétend pas être un système rentable. Elle prouve une maîtrise méthodologique.

---

## 1. Objectif V1

Construire un pipeline ML/DL complet, rigoureux et démontrable sur séries temporelles
crypto (BTC + ETH, H1). Le projet doit être :

- **Livrable** en 7-10 semaines à temps plein.
- **Montrable** à un recruteur ML/DL.
- **Reproductible** par un pair en < 30 minutes depuis un clone frais.
- **Honnête** — les résultats faibles sont documentés, pas cachés.

**Titre projet :**
*"Leakage-safe ML/DL research platform for BTC/ETH time-series with walk-forward
validation and realistic backtesting"*

---

## 2. Scope V1

### Inclus

| Dimension         | Scope V1                                                  |
|--------------------|-----------------------------------------------------------|
| Actifs             | BTC/USDT + ETH/USDT                                      |
| Timeframe          | H1 principal                                              |
| Données            | OHLCV Binance via ccxt (gratuit, public)                  |
| Features           | 3 familles OHLCV-only : momentum, volatilité, volume      |
| Labels             | Direction (seuil) + triple barrier + volatilité réalisée   |
| Baselines          | Buy & Hold, règles (Donchian, MA cross, RSI), LightGBM    |
| Modèles DL         | LSTM 2 couches + Transformer encoder léger                |
| Ensemble           | Multi-seed simple (3 seeds, moyenne softmax)              |
| Validation         | Walk-forward expanding 5+ folds, split temporel strict     |
| Backtest           | Engine custom event-driven, coûts réalistes               |
| Tracking           | MLflow local                                              |
| Rapport            | HTML comparatif interactif (plotly inline)                 |
| Recherche          | `reports/V1_research_report.md` — hypothèse, protocole, résultats, limites |
| Tests              | pytest, coverage ≥ 80% sur modules critiques               |
| Qualité code       | ruff + mypy + type hints + docstrings Google               |
| CI                 | GitHub Actions (lint + type + test)                        |

### V1.5 optionnelle (si temps disponible après V1 livrée)

| Élément                    | Justification                                         |
|-----------------------------|-------------------------------------------------------|
| Funding rate Binance        | Feature dérivée la plus discriminante, API gratuite   |
| DVC minimal (OHLCV+labels)  | Ligne CV supplémentaire, reproductibilité data         |
| Optuna léger (30 trials)    | Tuning minimal du Transformer, faisable localement     |

La V1.5 n'est commencée que si la V1 est entièrement livrée et les gates passées.

---

## 3. Exclusions explicites V1

Ces éléments sont **interdits en V1** pour protéger le scope :

- Données dérivés (sauf funding rate en V1.5)
- Données on-chain (BTC et ETH)
- Données macro (DXY, VIX, TNX)
- Données sentiment
- DVC pipeline complet (sauf V1.5 minimal)
- TFT / Foundation models / Auto-encodeur
- Meta-labeling
- Tuning Optuna lourd (> 30 trials)
- Monte Carlo bootstrap
- Stress tests coûts
- Risk management avancé (sizing vol, stops, circuit breakers)
- Paper trading
- Dashboard / monitoring / drift detection / alerting
- RL, TimeGAN, microstructure, NLP
- VectorBT
- Tout compute externe obligatoire

---

## 4. Phases V1

### Vue d'ensemble

| Phase   | Thème                          | Durée cible | Gate de sortie                                  |
|---------|--------------------------------|-------------|--------------------------------------------------|
| V1-P0   | Setup & cadrage technique      | 1 sem       | Repo + CI + démo end-to-end                      |
| V1-P1   | Data foundation                | 2-3 sem     | Dataset 4 ans + labels + audit leakage OK        |
| V1-P2   | Backtest engine & baselines    | 2-3 sem     | Engine réaliste + 3 baselines + rapport HTML     |
| V1-P3   | Features & modèles DL          | 2-3 sem     | Feature store + LSTM + Transformer + comparaison |
| V1-P4   | Validation & rapport final     | 1-2 sem     | Walk-forward + rapport + README + research report|

**Total : 7-10 semaines.**

---

### Phase V1-P0 — Setup & cadrage technique

**Objectif :** Repo opérationnel, CI verte, exemple end-to-end reproductible.
Éliminer toute friction technique avant la moindre ligne de modèle.

**Livrables :**
- `pyproject.toml` + `uv.lock` + `.gitignore` + `.python-version`
- `src/config/` complet : paths, constants, costs, settings, logging
- `src/tracking/mlflow_utils.py`
- `.pre-commit-config.yaml` + `.github/workflows/ci.yml`
- `Makefile` avec cibles standard
- `scripts/fetch_ohlcv.py` + `scripts/demo_buyhold.py`
- `notebooks/V1_demo_buyhold.ipynb`
- Run MLflow démo + PNG equity `reports/V1_demo_buyhold.png`
- `README.md` minimal avec Quickstart

**Critères d'acceptation :**
- `uv sync && uv run pytest` passe en < 5 min sur machine propre
- CI GitHub Actions verte sur `main`
- `make dataset-demo` télécharge 1 mois de BTC H1, écrit en parquet
- `uv run python scripts/demo_buyhold.py` trace l'equity, logge dans MLflow
- Pre-commit hooks actifs (ruff, mypy, pytest rapide)

**Risques :** Aucun risque technique. Risque unique : passer trop de temps à peaufiner le setup.
**Mitigation :** Timeboxer à 5 jours maximum. Le setup doit être fonctionnel, pas parfait.

**Durée :** 1 semaine.

#### Gate V1-P0

- [ ] `uv sync && uv run pytest` passe en < 5 min
- [ ] CI verte sur `main`
- [ ] `make dataset-demo` produit un parquet BTC H1 1 mois
- [ ] `scripts/demo_buyhold.py` produit PNG + run MLflow
- [ ] Pre-commit hooks actifs

---

### Phase V1-P1 — Data foundation

**Objectif :** Dataset OHLCV propre, 4+ ans BTC+ETH H1, labels générés, audit
leakage passé, splits temporels définis.

C'est la phase la plus sous-estimée. Elle détermine 60% de la qualité finale.

**Livrables :**
- `src/data/ingestion/ccxt_ohlcv.py` + `src/data/exceptions.py`
- `src/data/cleaning/align.py` + `gaps.py`
- `src/data/loaders.py`
- `src/labels/direction.py` + `triple_barrier.py` + `volatility_target.py`
- `src/features/audit.py` + cible `make audit`
- `src/validation/splits.py`
- `notebooks/V1_eda_quality.ipynb` exporté HTML
- `reports/V1_data_quality.html`

**Critères d'acceptation :**
- Couverture temporelle ≥ 4 ans sur BTC et ETH
- Trous < 0.5% des barres H1
- `make audit` : 0 violation leakage
- Labels triple-barrier générés pour horizons 24h et 72h
- Notebook EDA exporté HTML avec 10 takeaways rédigés
- Tests d'intégration du pipeline passent

**Risques :**
- API Binance rate-limiting → tenacity retry + pagination 1000 bougies
- Trous de données > 24h → politique de fill documentée, warning logué
- Labels triple-barrier lents → implémentation numpy vectorisée

**Durée :** 2-3 semaines.

#### Gate V1-P1

- [ ] `make dataset` reconstruit tout depuis zéro en < 30 min
- [ ] Couverture ≥ 4 ans BTC + ETH, trous < 0.5%
- [ ] `make audit` : 0 violation
- [ ] Labels triple-barrier pour horizons 24h et 72h
- [ ] Tests d'intégration passent
- [ ] Notebook EDA exporté HTML avec 10 takeaways

---

### Phase V1-P2 — Backtest engine & baselines

**Objectif :** Moteur de simulation honnête (frais, slippage, funding) + 3 baselines
produisant un rapport HTML complet. On définit les règles du juge avant de
construire le joueur.

**Livrables :**
- `src/backtest/orders.py` + `portfolio.py` + `engine.py`
- `src/backtest/fees.py` + `slippage.py`
- `src/backtest/metrics.py`
- `src/backtest/reporting.py` + `templates/report.html.j2`
- `src/models/baselines/buyhold.py` + `rules.py` + `lgbm_baseline.py`
- `src/features/basic.py` (features pour LightGBM)
- Scripts CLI pour chaque baseline
- `reports/V1_baselines.html`

**Critères d'acceptation :**
- Buy & Hold BTC sur 4 ans reproduit stats cohérentes historiques
- Baselines règles produisent résultats cohérents littérature
- LightGBM entraîné et évalué en walk-forward 5 folds — résultat documenté honnêtement
  (AUC > 0.52 attendu mais non bloquant ; si AUC < 0.52, audits doivent être propres)
- Rapport HTML comparatif généré par `make report-baselines`
- Stress test : doubler frais → stratégies cohérentes (pas de bug de signe)

**Risques :**
- Bug de signe dans le backtest → test round-trip buy→sell avec calcul manuel
- LightGBM AUC < 0.51 → vérifier pipeline features/labels avant de continuer
- Scope creep en ajoutant des stratégies → 3 baselines maximum, pas plus

**Durée :** 2-3 semaines.

#### Gate V1-P2

- [ ] Buy & Hold BTC reproduit stats attendues
- [ ] Baselines règles cohérentes littérature
- [ ] LightGBM entraîné, évalué, résultat documenté
- [ ] Rapport HTML avec les 6 stratégies (2 BH + 3 règles + 1 LGBM)
- [ ] Stress test frais × 2 : pas de bug de signe

---

### Phase V1-P3 — Features & modèles DL

**Objectif :** Feature store OHLCV-only (3 familles) + LSTM + Transformer léger
qui se comparent honnêtement à LightGBM.

**Livrables :**
- `src/features/momentum.py` + `volatility.py` + `volume.py`
- `src/features/pipeline.py` (orchestrateur)
- `src/training/datasets.py` (WindowedTimeSeriesDataset + TemporalScaler)
- `src/models/lstm/model.py`
- `src/models/transformer/model.py`
- `src/training/train_lstm.py` + `train_transformer.py`
- `configs/models/lstm_v1.yaml` + `transformer_v1.yaml`

**Critères d'acceptation :**
- 3 familles de features avec tests de causalité unitaires
- `make audit` : 0 violation sur feature store complet
- LSTM s'entraîne localement en < 1h (RTX 4060)
- Transformer s'entraîne localement en < 2h
- Test causal mask : bruit futur → output Transformer inchangé (tolérance 1e-5)
- Feature store parquet partitionné, lecture < 5s pour 4 ans H1 BTC+ETH

**Risques :**
- DL ne bat pas LightGBM → **c'est un résultat valide.** Le documenter comme tel.
  La valeur CV est dans le pipeline, pas dans la performance.
- OOM sur RTX 4060 → réduire batch (32) ou window (48) ou d_model (64)
- Features redondantes → matrice corrélation dans EDA, documenter

**Durée :** 2-3 semaines.

#### Gate V1-P3

- [ ] 3 familles features implémentées, chacune avec tests causalité
- [ ] Feature store parquet, lecture < 5s
- [ ] `make audit` : 0 violation
- [ ] LSTM + Transformer entraînés, métriques loggées MLflow
- [ ] Causal mask test passe
- [ ] Matrice corrélation features auditée

---

### Phase V1-P4 — Validation walk-forward & rapport final

**Objectif :** Walk-forward complet + rapport final + README professionnel +
research report + nettoyage code. C'est la phase de livraison.

**Livrables :**
- `src/validation/walk_forward.py`
- `src/models/ensemble.py` (multi-seed simple, 3 seeds)
- `scripts/walk_forward_final.py`
- `scripts/generate_final_report.py`
- `reports/V1_final_report.html`
- `reports/V1_research_report.md`
- `README.md` complet et professionnel
- `CHANGELOG.md` à jour
- Couverture pytest ≥ 80% sur src/features/, src/backtest/, src/models/

**Critères d'acceptation :**
- Walk-forward expanding 5+ folds exécuté sur BTC et ETH
- Ensemble 3-seed : prédictions agrégées, métriques loggées
- Rapport HTML avec toutes stratégies : BH×2, règles×3, LGBM, LSTM, Transformer, Ensemble
- Research report avec : hypothèse, protocole, résultats, analyse, limites, next steps
- README : quickstart reproductible clone → install → demo en < 30 min
- `make lint && make type && make test` passent
- Couverture ≥ 80%

**Risques :**
- Scope creep en voulant "améliorer les résultats" → les résultats sont les résultats
- Research report bâclé → timeboxer à 1 jour, structurer avant d'écrire
- README incomplet → template fixe, remplir case par case

**Durée :** 1-2 semaines.

#### Gate V1-P4 (Definition of Done V1)

- [ ] Walk-forward 5+ folds sur BTC et ETH
- [ ] Rapport HTML final complet
- [ ] Research report rédigé
- [ ] README quickstart reproductible
- [ ] CI verte, coverage ≥ 80%
- [ ] `make lint && make type && make test` passent
- [ ] Repo publiable sur GitHub

---

## 5. Les trois règles intangibles V1

Ces règles s'appliquent à **chaque tâche, chaque commit, sans exception**.

**Règle 1 — Zéro leakage.** Toute feature à l'instant `t` utilise uniquement des
données strictement antérieures à `t`. Normalisations fit sur train uniquement.
Le module `src/features/audit.py` vérifie à chaque build.

**Règle 2 — Coûts intégrés dès le jour un.** Aucune métrique ne s'affiche en brut.
Toutes les performances sont nettes de frais + slippage + funding. Résultat brut = bug.

**Règle 3 — Comparaison forcée à la baseline.** Tout modèle est comparé à Buy & Hold
et à LightGBM. Un modèle qui ne bat pas LGBM est documenté comme tel — pas caché.

---

## 6. Critères de réussite V1

### Réussite technique

- `make lint && make type && make test` passent
- Coverage pytest ≥ 80% sur `src/features/`, `src/backtest/`, `src/models/`
- README quickstart reproductible en < 30 min sur clone frais
- CI GitHub Actions verte
- Code typé, documenté (docstrings Google), loggé (loguru, pas print)

### Réussite CV

- Repo GitHub public présentable
- Rapport HTML interactif avec figures plotly
- Pipeline complet de bout en bout : ingestion → features → labels → modèles → validation → backtest → rapport
- Research report démontrant une démarche scientifique
- README professionnel avec architecture, résultats, limitations

### Réussite ML

- Walk-forward 5+ folds exécuté
- Audit leakage : 0 violation
- LightGBM entraîné et évalué (résultat documenté, même si AUC faible)
- LSTM et Transformer entraînés, métriques comparées
- Ensemble multi-seed produit des prédictions

### Réussite backtest

- Coûts intégrés dans toutes les métriques
- Buy & Hold correctement reproduit
- Rapport comparatif complet et honnête
- Résultats faibles documentés honnêtement (pas maquillés)

---

## 7. Research report V1 — structure attendue

`reports/V1_research_report.md` doit contenir :

```markdown
# V1 Research Report — BTC/ETH Directional Classification

## 1. Research Question
Can ML/DL models trained on OHLCV-derived features outperform
simple baselines for BTC/ETH directional classification on H1 timeframes,
after accounting for realistic transaction costs?

## 2. Methodology
- Dataset description (period, assets, bars, features)
- Labeling scheme (direction + triple barrier)
- Validation protocol (walk-forward expanding, N folds, embargo)
- Models compared (baselines, LGBM, LSTM, Transformer, Ensemble)
- Cost model (taker/maker fees, slippage, funding)

## 3. Results
- Table: Model × AUC × Sharpe × MaxDD × PF (net of costs)
- Equity curves figure
- Per-fold analysis

## 4. Analysis
- What worked / what didn't
- Feature importance (LGBM)
- Attention patterns (Transformer, if informative)

## 5. Limitations
- OHLCV-only features
- 4 years of data
- No alternative data sources
- Single exchange
- Classification, not calibrated probabilities

## 6. Next Steps (V2)
- Derivatives, on-chain, macro data
- TFT / meta-labeling
- Risk management
- Paper trading
```

---

## 8. Stratégie compute V1

**Tout s'entraîne localement sur RTX 4060 (8 Go VRAM, 32 Go RAM).**

| Composant             | Batch | Window | Durée estimée | VRAM estimée |
|------------------------|-------|--------|---------------|--------------|
| Feature engineering    | —     | —      | 5-10 min      | CPU only     |
| LightGBM baseline     | —     | —      | < 1 min       | CPU only     |
| LSTM (hidden=128, 2L)  | 64    | 64     | 15-30 min     | ~2 Go        |
| Transformer (d=128, 4L)| 32    | 64     | 30-60 min     | ~3-4 Go      |
| Ensemble 3 seeds       | —     | —      | 3× durée unit | idem         |
| Walk-forward 5 folds   | —     | —      | 5× durée unit | idem         |

**Si OOM :** réduire dans cet ordre : batch_size → window_size → d_model → n_layers.

**Aucun compute externe requis.** RunPod/Colab réservés à la V2.

---

## 9. Découpage semaine par semaine

| Semaine | Phase | Focus                                                     |
|---------|-------|------------------------------------------------------------|
| S1      | V1-P0 | Repo, config, CI, MLflow, démo buy & hold                 |
| S2      | V1-P1 | Ingestion OHLCV 4 ans BTC+ETH, cleaning, alignement       |
| S3      | V1-P1 | Labels, audit leakage, splits, EDA notebook               |
| S4      | V1-P2 | Structures backtest, engine, slippage, fees, métriques     |
| S5      | V1-P2 | Baselines (BH, règles, LightGBM), rapport HTML            |
| S6      | V1-P3 | Features momentum/volatilité/volume, feature store         |
| S7      | V1-P3 | Dataset PyTorch, LSTM, Transformer, comparaison            |
| S8      | V1-P4 | Walk-forward, ensemble, rapport final, research report     |
| S9      | V1-P4 | README, nettoyage, coverage, publication                   |
| S10     | V1.5  | (Optionnel) Funding rate + DVC minimal + Optuna léger      |

---

## 10. Ordre de coupe si retard

Si le projet prend du retard, couper dans cet ordre (du plus facile au plus dur) :

1. V1.5 entière (funding rate, DVC, Optuna)
2. Ensemble multi-seed (garder le meilleur modèle seul)
3. Transformer (garder LSTM seul comme modèle DL)
4. Baselines règles (garder seulement Donchian)
5. Notebook EDA détaillé (garder un EDA minimal)

**Ne jamais couper :**
- Audit anti-leakage
- Backtest engine avec coûts réalistes
- Baselines Buy & Hold + LightGBM
- Walk-forward validation
- Research report
- README propre

---

## 11. Risques V1 et mitigations

| Risque                              | Prob.   | Impact   | Mitigation                                                |
|--------------------------------------|---------|----------|-----------------------------------------------------------|
| Scope creep (ajouter features V2)    | Élevée  | Élevé    | Exclusions explicites. Chaque ajout = question "est-ce V1?"|
| Leakage silencieux                   | Moyenne | Critique | audit.py à chaque build, tests d'injection                |
| Backtest irréaliste                  | Moyenne | Élevé    | Engine event-driven, delay, slippage variable, stress × 2  |
| DL ne bat pas LGBM                   | Élevée  | Faible   | Résultat valide, documenter honnêtement                   |
| LGBM AUC < 0.51                      | Moyenne | Moyen    | Vérifier pipeline (bug?), documenter si pipeline propre    |
| Burnout semaine 6                    | Moyenne | Élevé    | Livrables visibles par phase, pauses planifiées            |
| API Binance down                     | Faible  | Moyen    | Cache local, retry, données déjà téléchargées             |
| OOM RTX 4060                         | Faible  | Faible   | Réduire batch/window/d_model, toujours faisable            |

---

## 12. Ce que la V1 n'est PAS

- **Pas un bot de trading.** C'est une plateforme de recherche.
- **Pas une promesse de rentabilité.** Le marché crypto est probablement efficient
  pour un modèle OHLCV-only.
- **Pas un produit fini.** C'est un MVP démontrant une méthodologie.
- **Pas un exercice académique.** Le backtest est réaliste, les coûts sont intégrés,
  les résultats sont honnêtes.

La V1 est réussie si un recruteur ML peut :
1. Lire le README et comprendre le projet en 2 minutes.
2. Cloner et reproduire la démo en 30 minutes.
3. Ouvrir le rapport HTML et voir des résultats nets de coûts.
4. Lire le research report et voir une démarche scientifique.
5. Parcourir le code et voir du Python propre, typé, testé.
