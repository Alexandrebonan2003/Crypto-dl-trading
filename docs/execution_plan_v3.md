# execution_plan_v3.md

# Plan d'exécution V3 — Mise en production capital réel

## Système de Trading Crypto Multi-stratégie BTC / ETH / SOL / BNB / AVAX

> **Version :** V3 amendée post-V2 paper trading. Ce document suppose que la V2
> a passé toutes ses gates avec succès (Sharpe paper > 1, écart backtest/paper < 30%,
> 12+ semaines stables).
>
> **Positionnement V3 :** la V3 N'EST PAS une nouvelle version du système de trading.
> Le système de trading est figé en V2 (3 stratégies, 5 actifs, D1, validations passées).
> La V3 est l'**infrastructure de mise en production sur capital réel** :
> validation OOS rétrospective, paper live final, garde-fous matériels, scaling
> automatisé, monitoring renforcé, procédures opérationnelles.
>
> **Contrainte fondamentale :** aucun modèle, aucune feature, aucune stratégie nouvelle
> en V3. Si le système V2 ne génère pas l'edge en live, on ne corrige pas en V3 — on
> retourne en V2 ou on arrête.

---

## 1. Objectif V3

Déployer le système de trading V2 sur capital réel personnel (1000 € initial, scaling
progressif), avec garde-fous matériels hardcodés, validation OOS rigoureuse, et
monitoring opérationnel.

**Critère de réussite V3 — primaire :**
Survie du système sur 12 mois de capital réel sans déclenchement du kill-switch
permanent (DD total > 25%).

**Critère de réussite V3 — secondaire :**
Sharpe live > 1.0 sur 12 mois, MaxDD < 20%, performance positive cumulée nette.

La V3 n'a PAS pour objectif un rendement explosif. Elle a pour objectif de
**survivre suffisamment longtemps pour que l'edge statistique se manifeste**.
Tout objectif "rendement absolu maximal" est explicitement hors scope.

---

## 2. Engagement écrit V3

> Cet engagement constitue la pierre angulaire de la V3. Il est versionné dans Git,
> daté, et reproduit littéralement dans `docs/V3_ENGAGEMENT.md` lors du commit
> initial de la V3. Toute modification ultérieure de cet engagement nécessite un
> commit Git dédié avec justification publique.

```
ENGAGEMENT V3 — TRADING CAPITAL REEL CRYPTO

Je m'engage par cet ecrit aux contraintes suivantes pour toute la duree de
l'operation de la V3 sur capital reel :

1. CAPITAL
   - Capital initial maximum : 1000 EUR
   - Scaling : +500 EUR tous les 90 jours uniquement si Sharpe live > 1.0
     ET MaxDD < 15% ET aucun kill-switch declenche
   - Capital total maximum sur 12 premiers mois : 3000 EUR
   - Le capital alloue est de l'argent integralement perdable sans consequence
     sur ma vie personnelle ou professionnelle

2. LEVERAGE
   - Leverage maximum sur perpetual futures : 2.0x (deux fois)
   - Leverage par defaut : 1.5x
   - Aucune derogation possible, meme en cas de "forte confiance" du modele
   - Position spot uniquement = leverage 1.0x

3. STRATEGIES
   - Aucune nouvelle strategie ne peut etre ajoutee en cours d'operation
   - Aucun override manuel discretionnaire des signaux du systeme
   - Aucune modification des hyperparametres en mode "tuning live"
   - Toute envie d'amelioration = arret systeme, retour V2, gate complete

4. KILL-SWITCH
   - Drawdown depuis ATH > 25% du capital alloue = halt total
   - Halt total = arret systeme, capital retire sur compte spot,
     cooloff 7 jours minimum, post-mortem ecrit obligatoire avant redemarrage

5. RYTHME
   - Verification du systeme : maximum 1 fois par jour, 5 minutes maximum
   - Pas de monitoring intra-journalier emotionnel
   - Decisions prises uniquement a froid, jamais sous pression

6. TRANSPARENCE
   - Tous les trades, metriques et incidents sont loggues et versionnes
   - Rapport mensuel obligatoire dans reports/V3_live/{YYYY-MM}.md
   - Aucune dissimulation des pertes ou des erreurs

Signe : Thomas
Date : [date du commit Git initial V3]
```

Cet engagement est **techniquement enforced** par les hard limits du code (cf. §6).

---

## 3. Prérequis V3

La V3 ne commence **que** si toutes les gates V2 sont passées avec succès :

- [ ] Gate V2-P6 : 12+ semaines paper trading testnet
- [ ] Sharpe portfolio paper > 1.0 net
- [ ] MaxDD portfolio paper < 15%
- [ ] Écart `|Sharpe_paper - Sharpe_backtest| / Sharpe_backtest < 30%`
- [ ] Au moins 1 stratégie sur 3 reste positive en permanence
- [ ] Réconciliation quotidienne sans divergence majeure
- [ ] Aucun incident infra majeur sur les 4 dernières semaines
- [ ] Repo V2 stable : `make lint && make type && make test` passing

**Si une seule de ces gates n'est pas remplie : pas de V3.** On reste en V2 ou on arrête.

---

## 4. Scope V3

### Inclus

| Dimension | Scope V3 |
|---|---|
| Système de trading | Hérité V2, gelé (3 stratégies, 5 actifs, D1) |
| Capital initial | 1000 € sur compte Binance personnel |
| Scaling capital | +500 € / 90j si gates Sharpe live > 1, MaxDD < 15% |
| Capital max V3 (12 premiers mois) | 3000 € |
| Leverage | Max 2x perp, défaut 1.5x, hardcoded |
| Validation OOS replay | 12 mois (mai 2025 → mai 2026) avec gel total des modèles |
| Paper live final | 3 mois testnet avant capital réel |
| Garde-fous matériels | Hard limits Python (kill-switch, position limits, leverage cap) |
| Exécution | Binance live (spot + USDT-M perp), API personnelle |
| Audit trail | Loggers structurés, MLflow, Git versionning trades |
| Monitoring | Dashboard Streamlit live + drift + alertes Telegram + email critique |
| Procédures incident | Runbook détaillé, kill-switch testé, post-mortem template |
| Comptabilité | Export trades pour déclaration fiscale FR (PFU 30%) |

### Hors scope V3

| Élément | Raison |
|---|---|
| Nouveaux modèles ML/DL | Système figé V2 |
| Nouvelles stratégies | Système figé V2 |
| Nouvelles features | Système figé V2 |
| Leverage > 2x | Engagement écrit |
| Capital > 3000 € | Engagement écrit (12 premiers mois) |
| Trading discrétionnaire / manuel | Engagement écrit |
| Altcoins hors univers V2 | Système figé V2 |
| Stratégies "expérimentales" en parallèle | Confond les sources d'edge |
| Réentraînement live ou online learning | Risque de drift catastrophique |
| Réentraînement trimestriel automatique | Reporté à V4 (après 12 mois live stables) |
| HFT / market making | Hors scope projet |
| DEX / DeFi | Hors scope projet |
| Infrastructure cloud (AWS, GCP) | Local suffit pour D1 |

---

## 5. Phases V3

### Vue d'ensemble

| Phase | Thème | Durée cible | Gate de sortie |
|---|---|---|---|
| V3-P0 | Engagement + setup compte + sécurité | 1-2 sem | Compte Binance live + 2FA + clés API restreintes + engagement signé |
| V3-P1 | OOS replay 12 mois | 2 sem | Rapport OOS replay validé, écart vs WF backtest < 20% |
| V3-P2 | Hard limits + kill-switch + tests stress | 1-2 sem | Hard limits hardcodés, kill-switch testé sur scénarios |
| V3-P3 | Paper live testnet 3 mois (final) | 0 dev + 3 mois run | Sharpe paper > 0.8, écart vs replay < 30% |
| V3-P4 | Capital allocation engine + scaling | 1 sem | Scaling auto opérationnel, gates testées |
| V3-P5 | Live trading capital réel (1000 € initial) | 0 dev + en continu | Système opérationnel, premier trimestre clôturé |
| V3-P6 | Monitoring renforcé | 1-2 sem | Dashboard, drift, alertes, email critique |
| V3-P7 | Procédures opérationnelles + comptabilité | 1 sem | Runbook complet, export fiscal, post-mortem template |

**Développement total : 6-9 semaines.**
**Running total avant capital réel : 3 mois (paper live final).**
**Running total V3 complet : 12+ mois (opération continue).**

---

### Phase V3-P0 — Engagement + setup compte + sécurité

**Objectif :** poser les fondations administratives et de sécurité avant tout code V3.

**Livrables :**

- `docs/V3_ENGAGEMENT.md` — engagement écrit signé et versionné Git
- Compte Binance live activé (KYC complet, 2FA hardware si possible — YubiKey)
- Clés API Binance dédiées V3 :
  - Permissions : Spot trading + USDT-M Futures trading
  - **Désactivé** : withdrawals, transferts internes
  - **Restriction IP** : whitelist IP fixe (utiliser VPN statique si IP dynamique)
  - Stockées dans `.env` (gitignore strict) + sauvegarde chiffrée hors-ligne
- `docs/V3_SECURITY.md` — procédure sécurité (rotation clés, accès, backups)
- Compte e-mail dédié pour alertes critiques (séparé du Gmail principal)
- Bot Telegram dédié V3 (séparé V2)
- Backup hardware wallet pour funds non-engagés (Ledger ou équivalent)

**Critères d'acceptation :**

- Engagement écrit committé avec hash signé
- Clés API testées en lecture seule en premier (fetch_balance), puis upgradées
- Test 2FA fonctionnel
- Test alerte Telegram + email
- Backup `.env` chiffré hors-ligne validé

**Risques :**

- Phishing / clés compromises → restriction IP + désactivation withdrawals comme backup ultime
- Perte 2FA → seed phrase 2FA imprimée et coffre-fort
- Compte Binance suspendu (KYC issue, géoblocage France) → backup Bybit prêt à activer

**Durée :** 1-2 semaines (peut chevaucher V2-P6 paper running).

#### Gate V3-P0

- [ ] Engagement Git committé
- [ ] Compte Binance live opérationnel
- [ ] 2FA hardware activé
- [ ] Clés API restreintes (no withdrawals, IP whitelist)
- [ ] Backups chiffrés hors-ligne
- [ ] Telegram + email alertes testés

---

### Phase V3-P1 — OOS replay 12 mois

**Objectif :** simuler le système V2 figé comme s'il avait tourné en live du
1er mai 2025 au 30 avril 2026, sans aucune utilisation des données post-2025-05-01
pour entraîner ou ajuster quoi que ce soit. Produire 12 mois de track record
OOS strict, comparable à un live trading rétrospectif.

**Livrables :**

- `src/v3/oos_replay.py` — moteur de replay OOS strict
- `scripts/run_oos_replay.py` — orchestration complète
- `reports/V3_p1_oos_replay.html` — rapport détaillé
- `data/v3/oos_replay/` — outputs structurés (trades, equity, signals par jour)
- `docs/V3_oos_methodology.md` — documentation méthodologique signée

**Protocole strict :**

```
1. SNAPSHOT MODELS au 2025-05-01 :
   - Pour chaque stratégie : copier les modèles entraînés sur données ≤ 2025-04-30
   - Hash SHA256 des modèles, committés Git
   - Hash SHA256 des features de référence pour drift checks
   - Aucune modification ultérieure des modèles autorisée

2. SIMULATION jour par jour de 2025-05-02 à 2026-04-30 :
   - À chaque jour D : le système ne voit que les données ≤ D-1
   - Recalcul features sur fenêtre glissante
   - Inférence avec modèles snapshot
   - Application allocator + risk overlay
   - Émission ordres simulés (cost model V2)
   - Reconstruction equity curve

3. NO PEEK GUARANTEE :
   - Test unitaire test_oos_replay_no_peek : injecter du bruit dans les
     données post-D, vérifier que les décisions à D ne changent pas
   - Audit Git : aucun commit modifie les modèles snapshot pendant le replay

4. COMPARAISON avec walk-forward backtest :
   - WF backtest fold récent (couvrant période identique) vs OOS replay
   - Écart Sharpe < 20% = validation
   - Écart > 20% = investigation (probable bug ou feature drift)
```

**Critères d'acceptation :**

- 12 mois OOS replay complets sans interruption
- Sharpe portfolio OOS > 1.0 (cible idéale)
- MaxDD OOS < 20%
- Écart Sharpe OOS vs WF backtest même période < 20%
- Au moins 2 stratégies sur 3 ont Sharpe individuel > 0.5 sur la période OOS
- Distribution mensuelle des returns documentée
- Performance par régime documenté (la période 2025-05 → 2026-04 contient
  potentiellement 2-3 régimes différents)

**Risques :**

- Modèles drift sur 12 mois → écart OOS vs backtest élevé → analyser feature drift
- Période 2025-05 → 2026-04 atypique (régime spécifique) → documenter, pas un fail en soi
- Bug de leakage non détecté en V2 se manifeste en OOS → bloquant, retour V2

**Durée :** 2 semaines (calcul rapide en D1, surtout du dev pour audit + rapport).

#### Gate V3-P1

- [ ] OOS replay 12 mois complété sans interruption
- [ ] Test no-peek passing
- [ ] Sharpe OOS > 1.0
- [ ] MaxDD OOS < 20%
- [ ] Écart vs WF < 20%
- [ ] Rapport `V3_p1_oos_replay.html` validé
- [ ] Hash modèles snapshot committés

---

### Phase V3-P2 — Hard limits + kill-switch + tests stress

**Objectif :** implémenter les garde-fous matériels qui rendent l'engagement écrit
techniquement enforced. Aucune limite ne doit pouvoir être franchie sans
modification du code committée.

**Livrables :**

- `src/v3/hard_limits.py` — constantes immuables et enforcement
- `src/v3/kill_switch.py` — kill-switch global avec persistance
- `src/v3/safety_guard.py` — wrapper validateur d'ordres
- `tests/v3/test_hard_limits.py` — battery de tests stress
- `docs/V3_HARD_LIMITS.md` — documentation des limites avec rationale
- `scripts/test_kill_switch_dry_run.py` — script de test sur testnet

**Hard limits hardcodées :**

```python
# src/v3/hard_limits.py
# DO NOT MODIFY WITHOUT GIT COMMIT REVIEW
# Modifications require: dedicated commit, signed-off, justification in commit body

# Capital limits
INITIAL_CAPITAL_EUR = 1000.0
MAX_CAPITAL_FIRST_YEAR_EUR = 3000.0
SCALING_INCREMENT_EUR = 500.0
SCALING_FREQ_DAYS = 90

# Leverage limits
MAX_LEVERAGE_PERP = 2.0
DEFAULT_LEVERAGE_PERP = 1.5

# Position limits
MAX_NOTIONAL_PER_TRADE_PCT = 25.0     # 25% du capital max sur une position
MAX_NOTIONAL_PER_STRATEGY_PCT = 50.0  # 50% par stratégie max
MAX_POSITIONS_OPEN = 6                # 5 actifs × ~1.2 strategy concurrent

# Loss limits
DAILY_LOSS_HALT_PCT = 4.0             # halt 24h
WEEKLY_LOSS_HALT_PCT = 10.0           # halt 7j
MAX_CONSECUTIVE_LOSSES_HALT = 8

# Kill-switch (permanent, manual reset)
TOTAL_DRAWDOWN_KILL_SWITCH_PCT = 25.0
COOLOFF_AFTER_KILL_HOURS = 168        # 1 semaine forcée
POSTMORTEM_REQUIRED_BEFORE_RESTART = True
```

**Kill-switch :**

```python
# src/v3/kill_switch.py
class KillSwitch:
    """Persistent kill-switch with file-based state.
    Once triggered, requires:
    1. Manual file deletion + git commit explaining reason
    2. Cooloff period elapsed
    3. Post-mortem document committed
    """
    KILL_FILE = Path("data/v3/.killed")
    POSTMORTEM_DIR = Path("docs/v3_postmortems/")

    def is_killed(self) -> bool: ...
    def trigger(self, reason: str, metrics: dict) -> None: ...
    def can_restart(self) -> tuple[bool, str]: ...
```

**Safety guard :**

```python
# src/v3/safety_guard.py
class OrderSafetyGuard:
    """Validates every order against hard limits before submission.
    Rejects ANY order that violates limits, regardless of strategy or signal."""

    def validate(self, order: Order, portfolio: Portfolio) -> ValidationResult:
        # 1. Check kill-switch state
        # 2. Check daily/weekly DD limits
        # 3. Check leverage cap
        # 4. Check notional per trade limit
        # 5. Check max positions open
        # 6. Check consecutive losses
        # 7. Check capital allocation matches scaling rules
        # Returns ApprovedOrder or RejectionReason
```

**Tests stress :**

- Test injection de signal frauduleux avec leverage 5x → rejet
- Test signal après daily DD -3.9% → accepté ; après -4.1% → rejeté
- Test kill-switch trigger sur DD -25% → tous ordres futurs rejetés
- Test kill-switch reset sans post-mortem → impossible
- Test kill-switch reset sans cooloff → impossible
- Test signal avec capital alloué > 1000€ semaine 1 → rejeté
- Test signal après 8 trades perdants consécutifs → rejeté

**Critères d'acceptation :**

- 100% des tests stress passing
- Tentative de modification des constantes en mémoire (monkey-patching) → throw exception
- Audit Git : commit modifiant `hard_limits.py` requiert co-signature et justification
- Documentation `V3_HARD_LIMITS.md` complète avec rationale chaque limite

**Durée :** 1-2 semaines.

#### Gate V3-P2

- [ ] Hard limits hardcodés et immuables
- [ ] Kill-switch testé sur 5+ scénarios
- [ ] Safety guard rejette 100% des ordres invalides
- [ ] Battery de tests stress passing
- [ ] Documentation `V3_HARD_LIMITS.md` complète
- [ ] Tentative de bypass impossible sans commit Git

---

### Phase V3-P3 — Paper live testnet 3 mois (validation infrastructure)

**Objectif :** dernière validation infrastructure avant capital réel. 3 mois de
paper live testnet avec **le système V3 complet** (V2 + hard limits + safety guard
+ kill-switch + scaling engine en mode simulé).

**Livrables :**

- Configuration paper live identique à V2-P6 mais avec wrapper V3 (safety guard actif)
- `reports/V3_p3_paper_live_final.html` — rapport mensuel × 3
- Audit log des rejets safety guard (devrait être 0 ou très rare)

**Critères d'acceptation :**

- 12 semaines (3 mois) de paper live testnet sans interruption
- Sharpe paper > 0.8 (un peu plus laxe que V2-P6 car période plus courte)
- Écart `|Sharpe_paper - Sharpe_replay_OOS| / Sharpe_replay_OOS < 30%`
- 0 incident infra majeur (uptime > 99%)
- Safety guard n'a rejeté aucun ordre légitime du système V2
- Kill-switch n'a jamais été déclenché à tort

**Risques :**

- Période 3 mois trop courte pour être significative → accepté, c'est complémentaire
  au replay OOS 12 mois
- Régime favorable artificiellement → analyser performance par sous-période
- Divergence vs replay OOS → investigation slippage / cost model

**Durée :** 0 développement, 3 mois de running.

#### Gate V3-P3 (CRITIQUE — gate finale avant capital réel)

- [ ] 3 mois paper live consécutifs
- [ ] Sharpe paper > 0.8
- [ ] Écart vs OOS replay < 30%
- [ ] 0 incident infra majeur
- [ ] Safety guard validation : aucun rejet abusif
- [ ] Réconciliation quotidienne sans divergence
- [ ] Au moins 1 stratégie positive en permanence

---

### Phase V3-P4 — Capital allocation engine + scaling automatisé

**Objectif :** mécaniser l'allocation de capital et le scaling progressif. Aucune
intervention manuelle possible pour augmenter le capital sans satisfaire les gates.

**Livrables :**

- `src/v3/capital_allocator.py` — allocator avec scaling progressif
- `src/v3/scaling_engine.py` — décide automatiquement quand scale up
- `src/v3/live_metrics.py` — calcul Sharpe, MaxDD, drawdown live
- `tests/v3/test_capital_allocator.py`, `tests/v3/test_scaling_engine.py`
- `scripts/v3_check_scaling_eligibility.py` — outil CLI pour vérifier l'état

**Architecture :**

```python
class CapitalScaler:
    """Augmente le capital alloué automatiquement selon performance live.
    AUCUNE intervention manuelle possible sans modifier le code."""

    INITIAL_CAPITAL = 1000.0
    INCREMENT = 500.0
    INCREMENT_FREQ_DAYS = 90
    SHARPE_GATE = 1.0
    MAXDD_GATE = 0.15

    def can_scale_up(self, live_metrics: LiveMetrics, last_scale_up: datetime,
                      current_capital: float) -> tuple[bool, list[str]]:
        """Returns (eligible, list_of_reasons_if_not).
        Eligibility:
        - >= 90 days since last scale_up (or initial deployment)
        - Sharpe live > 1.0 over the last 90 days
        - MaxDD over last 90 days < 15%
        - No kill-switch triggered in last 90 days
        - Current capital + 500 <= 3000 (first year limit)
        """
```

**Calcul live metrics :**

- Sharpe glissant 90 jours, calculé sur returns réels nets de tous coûts
- MaxDD depuis début de période (ATH local 90j)
- Win rate, profit factor, average trade
- Per-strategy breakdown

**Critères d'acceptation :**

- Scaling auto refuse si une seule des conditions n'est pas remplie
- Tentative de set capital manuellement > eligible → throw exception
- Logs trace chaque décision de scaling (accepté/refusé + raison)
- Tests unitaires couvrent 8+ scenarios (eligible, sharpe insuffisant, dd trop élevé,
  kill-switch présent, période insuffisante, capital max atteint, etc.)

**Durée :** 1 semaine.

#### Gate V3-P4

- [ ] Capital scaler opérationnel
- [ ] Scaling refuse correctement les cas inéligibles
- [ ] Tentative bypass impossible
- [ ] Tests unitaires passing
- [ ] CLI de vérification fonctionnel

---

### Phase V3-P5 — Live trading capital réel

**Objectif :** déploiement effectif sur capital réel personnel. Cette phase n'a
pas de "gate de sortie" classique : elle est la phase d'opération continue.

**Livrables :**

- 1000 € transférés sur compte Binance live
- Système V3 lancé via `scripts/run_v3_live.py`
- Monitoring opérationnel (cf. V3-P6)
- Rapport mensuel obligatoire dans `reports/V3_live/{YYYY-MM}.md`

**Procédure de démarrage :**

```
J-7  : Briefing personnel : revue de l'engagement écrit
J-3  : Test final infrastructure (heartbeat WS, exécution testnet)
J-1  : Transfert 1000€ sur Binance, vérification balance
J0   : Lancement run_v3_live.py
J+1  : Premier check opérationnel (rapport + dashboard)
J+7  : Premier rapport hebdomadaire
J+30 : Premier rapport mensuel + revue
J+90 : Première fenêtre de scaling éligible
```

**Critères d'opération continue :**

- Vérification quotidienne : 5 min max, 1 fois par jour
- Rapport hebdomadaire automatique : trades, PnL, drawdown, alertes
- Rapport mensuel manuel : analyse, observations, post-mortem si incidents
- En cas de kill-switch : cooloff 7j + post-mortem committé Git AVANT redémarrage

**Risques opérationnels :**

- API Binance down → système attend, alertes Telegram
- Internet maison down → système sur VPS de secours (cf. V3-P7) ou attente
- Bug code en prod → kill-switch + retour testnet pour debug
- Régime crypto adverse 3-6 mois → drawdown attendu, ne pas paniquer
  (les hard limits protègent)
- Stress émotionnel → respecter rythme 1×/jour, jamais d'override

**Durée :** opération continue. Premier milestone V3 = 12 mois live.

#### Gate V3-P5 (continue)

- [ ] Capital initial déployé
- [ ] Premier mois clôturé sans incident grave
- [ ] Premier rapport mensuel publié
- [ ] Au moins 1 cycle de scaling test (J+90 + 90 = J+180) atteint

---

### Phase V3-P6 — Monitoring renforcé

**Objectif :** monitoring V3 supérieur à V2 paper. Le capital réel exige une
visibilité instantanée et des alertes plus rapides que le testnet.

**Livrables :**

- `src/v3/monitoring/dashboard_live.py` — Streamlit dédié V3 live
- `src/v3/monitoring/alerts_critical.py` — alertes critiques (email + Telegram + SMS optionnel)
- `src/v3/monitoring/heartbeat.py` — système heartbeat 5min, alerte si silence
- `src/v3/monitoring/slippage_tracker.py` — tracking slippage réel vs prédit
- `src/v3/monitoring/latency_monitor.py` — latence inférence + exécution
- `reports/V3_live_dashboard_template.html`

**Différences vs monitoring V2 :**

| Métrique | V2 | V3 |
|---|---|---|
| Refresh dashboard | 60s | 30s |
| Alertes Telegram | Trades + DD | + heartbeat silence + latency spike + drift |
| Email critique | Non | Oui (kill-switch, désync, panne) |
| SMS critique | Non | Optionnel (kill-switch uniquement) |
| Heartbeat | Non | Oui (5min) |
| Slippage tracker | Approximation | Réel mesuré tick-par-tick |
| Reconciliation balance | Quotidienne | 30 minutes |

**Pages dashboard V3 live :**

1. **Overview** : capital total, capital alloué, PnL J/W/M/depuis début, Sharpe glissant 30/90j, MaxDD courant
2. **Stratégies** : breakdown par strategy, dernières signals, hit rate
3. **Positions** : positions ouvertes, leverage, distance liquidation, unrealized PnL
4. **Trades** : table filtrable, slippage réel vs prédit
5. **Risk** : daily/weekly DD vs limites, kill-switch state, hard limits status
6. **Système** : heartbeat WS, latency, désync count, API errors
7. **Drift** : top features driftées, p-value KS, alertes
8. **Scaling** : éligibilité prochain palier, jours restants, gates status

**Alertes critiques (email + Telegram immédiat) :**

- Kill-switch déclenché
- Désynchronisation balance > 1% détectée
- API errors > 10 en 5min
- Heartbeat WS silence > 15min
- Latency inférence > 30s
- Slippage trade > 30 bps (anormal)

**Critères d'acceptation :**

- Dashboard V3 accessible localement avec uptime > 99% pendant V3-P5
- Toutes alertes critiques testées (envoi forcé)
- Heartbeat opérationnel
- Slippage tracker remonte au moins 5 trades pour validation
- Drift detection alerte testée

**Durée :** 1-2 semaines (peut chevaucher début V3-P5).

#### Gate V3-P6

- [ ] Dashboard live fonctionnel
- [ ] 6 alertes critiques testées
- [ ] Heartbeat opérationnel
- [ ] Slippage tracker validé
- [ ] Documentation accès dashboard committée

---

### Phase V3-P7 — Procédures opérationnelles + comptabilité

**Objectif :** rendre le système maintenable seul, avec procédures écrites pour
chaque incident probable. Préparer comptabilité fiscale française.

**Livrables :**

- `docs/V3_runbook.md` — runbook opérationnel complet
- `docs/V3_incident_response.md` — procédures incident
- `docs/V3_postmortem_template.md` — template post-mortem obligatoire
- `docs/V3_taxes_FR.md` — guide comptabilité PFU 30%
- `scripts/v3_export_trades_for_tax.py` — export annuel pour déclaration
- `scripts/v3_emergency_flatten.py` — script urgence : flatten toutes positions
- (Optionnel) Setup VPS de secours (Hetzner / OVH ~5€/mois)

**Runbook contenu :**

1. Démarrage système (séquence d'init)
2. Arrêt contrôlé (flatten + halt)
3. Vérification quotidienne (checklist 5min)
4. Procédure scaling éligibilité
5. Que faire si : WS down, API down, balance désync, kill-switch trigger,
   crash code, internet down, panne électrique
6. Procédure rotation clés API (annuelle)
7. Procédure backup config + .env

**Comptabilité française PFU :**

- Crypto trading classé "actif numérique" → PFU 30% sur plus-values
- Distinction occasionnel vs habituel (depuis 2023, BIC pour habituel)
- Export trades CSV avec : date, type, asset, qty, prix entrée, prix sortie, PnL EUR
- Conversion EUR/USDT au taux du jour de chaque trade
- Conservation pièces justificatives 6 ans

**Procédure post-mortem (obligatoire après kill-switch) :**

```markdown
# Post-mortem V3 — Incident {date}

## Résumé exécutif
- Type d'incident : [kill-switch DD / kill-switch consécutif / autre]
- Capital au déclenchement : [montant]
- Drawdown réalisé : [pct]
- Durée de l'incident : [hours]

## Timeline
- {timestamp} : événement initiateur
- ...

## Cause racine
- Hypothèse 1 : ...
- Hypothèse 2 : ...
- Cause retenue : ...

## Actions correctives
- [ ] Action 1
- [ ] Action 2
- ...

## Décision redémarrage
- [ ] Cooloff 7j respecté
- [ ] Cause comprise et corrigée OU acceptée comme tail risk
- [ ] Engagement écrit toujours respecté
- [ ] Capital reset si nécessaire
```

**Critères d'acceptation :**

- Runbook testé : un autre dev (toi en mode "dans 6 mois") peut redémarrer le
  système en suivant uniquement le runbook
- Emergency flatten testé sur testnet
- Export taxes testé sur 1 mois de trades
- Post-mortem template appliqué à un incident simulé

**Durée :** 1 semaine.

#### Gate V3-P7

- [ ] Runbook complet et testé
- [ ] Procédures incident documentées
- [ ] Emergency flatten testé
- [ ] Export fiscal testé
- [ ] Post-mortem template prêt

---

## 6. Roadmap V2 → V3

```
V2-P6 paper trading 12+ semaines stable
    │
    ▼
[Décision V3] : tous critères V2-P6 remplis ?
    │
    ▼
V3-P0 : Engagement écrit + setup compte + sécurité
    │
    ▼
V3-P1 : OOS replay 12 mois (mai 2025 → mai 2026)
    │   → Sharpe OOS > 1, écart < 20% vs WF
    │   → Sinon : retour V2 ou arrêt projet
    ▼
V3-P2 : Hard limits + kill-switch + tests stress
    │
    ▼
V3-P3 : Paper live testnet 3 mois (validation finale infra)
    │   → Sharpe paper > 0.8, écart vs replay < 30%
    │   → Sinon : retour investigation
    ▼
V3-P4 : Capital allocator + scaling engine
    │
    ▼
V3-P5 : LIVE CAPITAL RÉEL (1000€ initial)
    │   → Premier trimestre obligatoire avant scaling
    │
    ▼
V3-P6 : Monitoring renforcé (en parallèle de V3-P5)
    │
    ▼
V3-P7 : Procédures opérationnelles
    │
    ▼
12 mois de live continu
    │
    Décision V4 (hors scope V3) :
    ├── Sharpe live > 1.2 stable + 12 mois sans kill-switch → V4 = scaling > 3000€
    ├── Sharpe live 0.5-1.2 → V4 = optimisations conservatrices
    ├── Kill-switch déclenché ≥ 1 fois → V4 = retour V2, retravail
    └── Sharpe live < 0 sur 12 mois → V4 = arrêt définitif, capital récupéré
```

---

## 7. Critères de réussite V3

### Réussite "infrastructure"

- 12+ mois de live continu sans incident grave
- 0 kill-switch déclenché par bug (uniquement par DD legitime si déclenché)
- Uptime système > 99%
- Slippage réel < 10 bps moyen par trade
- Réconciliation 30min sans divergence > 0.5%

### Réussite "discipline"

- 0 override manuel des signaux
- 0 modification des hard limits sans commit Git justifié
- Engagement écrit respecté en intégralité
- 12 rapports mensuels publiés
- Post-mortems si kill-switch (qualité du processus, pas de dissimulation)

### Réussite "performance"

- Sharpe live 12 mois > 1.0 (cible)
- Sharpe live 12 mois > 0.5 (acceptable)
- MaxDD < 20%
- Capital final >= capital initial cumulé (pas de perte nette sur 12 mois)
- Au moins 1 scaling automatique réalisé (donc 1 trimestre Sharpe > 1)

### Réussite "CV"

- Repository Git public propre, V3 documentée
- Track record live publiable (avec montants masqués si souhaité)
- Procédures opérationnelles publiables comme exemple de discipline
- Story claire : "j'ai construit, validé, déployé, opéré pendant 12 mois un système
  quant crypto sur capital personnel avec garde-fous matériels et discipline d'engagement écrit"

---

## 8. Risques V3 et mitigations

| Risque | Probabilité | Impact | Mitigation |
|---|---|---|---|
| Bug en prod liquide une position | Faible | Critique | Tests stress V3-P2, paper 3 mois V3-P3, kill-switch DD 25% |
| Kill-switch déclenché légitime (DD réel > 25%) | Moyenne | Élevé | Cooloff 7j + post-mortem obligatoire, capital récupérable |
| API Binance compromise / clés volées | Faible | Critique | IP whitelist + no withdrawals + 2FA hardware |
| Régime crypto adverse 6 mois consécutifs | Moyenne | Élevé | Hard limits protègent, accepter drawdown, pas d'override |
| Override manuel "juste cette fois" | Élevée | Critique | Hard limits + engagement écrit Git + revue mensuelle propre |
| Drift de modèle non détecté | Moyenne | Moyen | Drift detection KS quotidien, retour V2 si drift critique |
| Désync portfolio / exchange | Faible | Moyen | Reconciliation 30min, alerte critique, pause auto |
| Burnout opérationnel | Moyenne | Moyen | Vérification 5min/jour max, rapport mensuel, pas plus |
| FOMO sur memecoin / altcoin hors univers | Élevée | Critique | Engagement écrit explicite, capital V3 séparé |
| Scaling trop rapide en cas de gain | Moyenne | Élevé | Scaling auto refuse si gates non remplies, code immuable |
| Compte Binance suspendu / France ban | Faible | Élevé | Backup Bybit prêt, capital toujours sortable |
| Internet maison down | Élevée | Faible | D1 = pas urgent, attente OK ; VPS de secours optionnel |
| Crash machine locale | Moyenne | Faible | VPS de secours optionnel, scripts d'auto-resume |
| Erreur fiscale | Élevée | Moyen | Export trades + guide V3-P7, conserver 6 ans |

---

## 9. Stratégie compute V3

| Composant | Local RTX 4060 | VPS optionnel |
|---|---|---|
| OOS replay 12 mois | ✅ < 1h | — |
| Hard limits / kill-switch | ✅ | — |
| Live trading inference D1 | ✅ | ✅ (backup) |
| Dashboard Streamlit live | ✅ | ✅ (backup) |
| Alertes Telegram + email | ✅ | ✅ |

**Budget compute V3 :** 0 € (local) ou 5-10 €/mois (VPS Hetzner ARM si backup souhaité).

---

## 10. Décision V4 conditionnelle (hors scope V3)

À l'issue de 12 mois de live V3, décision basée sur la performance réalisée :

**Si V3 réussit pleinement (Sharpe live > 1.2, 0 kill-switch, scaling effectif) :**
→ V4 = scaling capital au-delà de 3000€, possiblement 5-15k€, hold 24+ mois

**Si V3 réussit modérément (Sharpe live 0.5-1.2, MaxDD < 20%) :**
→ V4 = optimisations conservatrices : recalibration cost model, retravail features
   sur les drift constatés. Capital constant.

**Si V3 partiel (Sharpe live 0-0.5 ou 1 kill-switch déclenché) :**
→ V4 = retour V2 méthodologique. 6 mois de re-validation OOS avant relance.

**Si V3 échoue (Sharpe live < 0 ou ≥ 2 kill-switch) :**
→ V4 = arrêt définitif du trading auto crypto retail. Capital récupéré.
   Le projet reste un succès CV grâce à la rigueur. Passage à autre chose.

Aucun engagement implicite à passer en V4. La V3 est complète à elle seule en CV
et en expérience d'apprentissage, indépendamment du résultat financier.

---

## 11. Récapitulatif final V3

**Ce que la V3 garantit :**

- Discipline d'investissement : engagement écrit + hard limits + kill-switch + scaling auto
- Infrastructure live de qualité production
- Validation OOS rigoureuse avant capital réel
- Monitoring opérationnel professionnel
- Procédures complètes (incident, fiscal, post-mortem)
- Capital limité (3000€ max première année) = perte maximale tolérable

**Ce que la V3 NE garantit PAS :**

- Performance positive (le système peut perdre malgré tout)
- Edge stable dans le temps (régimes crypto changent)
- Rendement explosif (objectif explicitement modéré : 15-30%/an cible idéale)

**Le succès CV de la V3 ne dépend PAS du résultat financier**, mais de la qualité
de l'exécution. Un système qui perd 800€ sur 12 mois mais qui a documenté
proprement chaque incident, respecté son engagement écrit, et publié son post-mortem
est un meilleur signal CV qu'un système qui gagne 5000€ par chance sans rigueur.
