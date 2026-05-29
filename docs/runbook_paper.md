# Runbook — V2-P6 Paper Trading (Funding Carry)

> **Status:** Infrastructure READY (offline/replay mode).
> Live Binance WebSocket connector: NOT YET IMPLEMENTED (V3 milestone).

---

## 1. Prérequis

```
uv sync --all-groups        # install dependencies
make features               # build D1 feature store (requires make dataset)
```

Pour un test rapide sans données :

```bash
uv run python scripts/run_paper_once.py --mock
```

---

## 2. Fichier `.env` attendu

Le mode offline actuel **ne nécessite pas de clés API**.

Si une connexion live est ajoutée ultérieurement, créer un fichier `.env`
**non commité** à la racine du repo :

```ini
# .env  — NE JAMAIS COMMITER CE FICHIER
BINANCE_API_KEY=xxxxx
BINANCE_API_SECRET=xxxxx
MLFLOW_TRACKING_URI=file:///path/to/mlruns
```

Le fichier `.env` est dans `.gitignore`. Ne jamais mettre de clés dans le code source.

---

## 3. Lancer une itération

### Mode replay (données historiques locales)

```bash
# Replay sur les 60 derniers jours (défaut)
uv run python scripts/run_paper_once.py

# Replay sur une période spécifique
uv run python scripts/run_paper_once.py --start 2024-01-01 --end 2025-01-01

# Avec logs détaillés
uv run python scripts/run_paper_once.py --verbose
```

### Mode mock (test rapide, aucune donnée requise)

```bash
uv run python scripts/run_paper_once.py --mock
```

---

## 4. Lancer la réconciliation

```bash
uv run python scripts/reconcile_paper.py
```

Codes de retour :
- `0` : OK ou WARN (divergence mineure)
- `1` : FAIL (divergence critique, investigation requise)

---

## 5. Générer les rapports

```bash
uv run python scripts/generate_v2_p6_report.py
# → reports/V2_p6_paper_infra.html

uv run python scripts/generate_v2_p7_report.py
# → reports/V2_p7_monitoring.html
```

---

## 5b. Monitoring (V2-P7 + V2-P7.1)

### Rapport de monitoring quotidien (V2-P7.1)

```bash
make monitor
# ou
uv run python scripts/run_monitoring.py
```

Ce script est **read-only** — il n'écrit que `data/paper/monitoring_status.json`.

Codes de retour :
- `0` : global status OK ou WARN
- `1` : global status ALERT ou FAIL (adapter le cron pour envoyer une alerte)

**Interprétation du statut global :**

| Status | Signification | Action |
|--------|--------------|--------|
| `OK` | Tous les checks passent | Aucune action |
| `WARN` | Anomalie mineure (ex. funding parfois négatif, drift faible) | Surveiller sur 3–5 jours |
| `ALERT` | Drift statistiquement significatif (KS p < 0.01) | Investiguer les causes (changement de régime ?) |
| `FAIL` | Erreur comptable dure (cash négatif, equity ≤ 0, déséquilibre > 1%) | Stopper et investiguer |
| `SKIPPED` | Pas assez de données | Normal en début de session |

**Limites Sharpe fiables :**
- `UNRELIABLE` (n_bars < 30) : valeur purement indicative, ne pas interpréter
- `LOW` (30 ≤ n_bars < 100) : tendance visible mais incertitude élevée
- `OK` (n_bars ≥ 100) : estimation utilisable, IQR encore large

### Lancer le dashboard Streamlit

```bash
make dashboard
# ou
streamlit run scripts/run_dashboard.py
# → http://localhost:8501
```

Le dashboard est **read-only** : il ne touche pas à la stratégie, aux paramètres, ni à la comptabilité P3c.

Nouveaux éléments V2-P7.1 dans le dashboard :
- **Bannière global status** en haut (OK/WARN/ALERT/FAIL)
- **Tableau Accounting Invariants** avec statut par check
- **Portfolio Drift** séparé de **Market/Input Drift**
- **Sharpe reliability** avec avertissement si UNRELIABLE ou LOW

### Drift detection (standalone)

```bash
uv run python -c "
from pathlib import Path
from src.monitoring.drift import run_drift_checks
report = run_drift_checks(Path('data/paper'))
for c in report.checks + report.market_checks:
    print(c.metric, c.monitor_status, c.detail)
"
```

Nécessite ≥ 74 barres (60 ref + 14 current) pour détecter du drift. Sous ce seuil, tous les checks passent en "skipped".

**Seuils drift :**
- `p ≥ 0.05` → OK
- `0.01 ≤ p < 0.05` → WARN
- `p < 0.01` → ALERT

### Alertes Telegram (optionnel, désactivé par défaut)

Ajouter au `.env` :

```ini
TELEGRAM_BOT_TOKEN=your_bot_token_here
TELEGRAM_CHAT_ID=your_chat_id_here
```

Sans ces variables, l'alerter est silencieux (no-op). Alertes disponibles :
- `alert_new_trade` — ENTER ou EXIT
- `alert_drawdown` — drawdown dépasse un seuil
- `alert_drift` — drift KS détecté (p < 0.01)
- `alert_reconciliation_fail` — WARN ou FAIL de `reconcile_paper.py`

---

## 6. Interpréter NO_TRADE

Un signal `NO_TRADE` est **normal et attendu** dans la grande majorité des cas.

La stratégie P3c est opportuniste et très sélective :
- Elle ne trade que lorsque `funding_rate ≥ 0.00015` **ET** `funding_zscore ≥ 1.5`.
- Historiquement : 10 trades BTC + 13 trades ETH sur 5 ans (2021–2026).
- En dehors des périodes de bull market / euphorie (janv.–nov. 2021, oct. 2023–déc. 2024),
  le taux de funding est structurellement trop bas.

**Zero signal pendant plusieurs semaines est un comportement correct**, pas un bug.

Raisons possibles affichées dans `reason` :
| Raison | Explication |
|--------|-------------|
| `no_signal` | Funding et/ou z-score sous le seuil |
| `allocator:max_open_pairs_reached` | 2 paires déjà ouvertes |
| `allocator:already_open` | Paire déjà ouverte pour ce symbole |
| `overlay:insufficient_edge:Xbps<50bps` | Edge net insuffisant (rare) |
| `overlay:basis_too_wide:Xbps>25bps` | Basis spot/perp trop large |

---

## 7. Gestion des sessions (V2-P7.1)

### Problème : données de plusieurs runs mélangées

`data/paper/equity.jsonl` est en mode **append uniquement** — chaque appel à
`run_paper_once.py` ajoute des barres à la suite. Sans isolation, plusieurs runs
consécutifs créent une courbe equity composite incohérente, ce qui rend les métriques
(Sharpe, MaxDD) non-interprétables.

**Symptômes** d'une session corrompue / mixte :
- Equity monte à X puis revient près de la valeur initiale
- Timestamps non-monotones dans `equity.jsonl`
- Sauts de plusieurs jours entre barres
- `session.json` absent dans `data/paper/`

### Workflow recommandé pour une session propre

```bash
# 1. Archiver les données existantes et réinitialiser
make paper-reset
# → Affiche les fichiers actuels, demande confirmation
# → Archive dans data/paper_archive/YYYY-MM-DD_HHMMSS/
# → Crée un répertoire data/paper/ vide
# → Aucune donnée n'est jamais supprimée définitivement

# 2. Lancer la première itération (crée session.json automatiquement)
uv run python scripts/run_paper_once.py --start 2024-01-01 --end 2025-01-01
# → Écrit data/paper/session.json avec les métadonnées de session

# 3. Vérifier l'état du monitoring
make monitor
# → Affiche le statut session (session_id, mode, period)
# → Section "Verdict" distingue infra OK vs données exploitables

# 4. Lancer le dashboard
make dashboard
```

### `make paper-reset` en détail

```bash
make paper-reset                    # prompt interactif [y/N]
PAPER_RESET_CONFIRM=1 make paper-reset  # automatique (cron/CI)
```

Le script `scripts/paper_reset.py` :
- Affiche les fichiers présents dans `data/paper/` avec leur taille
- Copie l'intégralité vers `data/paper_archive/YYYY-MM-DD_HHMMSS/` via `shutil.copytree`
- Supprime `data/paper/` et recrée un répertoire vide
- **Ne supprime jamais définitivement les données** — toujours archivées d'abord

### `session.json` — métadonnées de session

Créé automatiquement par `run_paper_once.py` si absent. Contenu :

```json
{
  "session_id": "offline_20260510_143022",
  "created_at": "2026-05-10T14:30:22.123456",
  "mode": "offline",
  "initial_equity": 10000.0,
  "phase": "V2-P3c",
  "strategy_version": "funding_carry",
  "parameters_frozen": true,
  "source": "manual",
  "start_date": "2024-01-01",
  "end_date": "2025-01-01",
  "notes": ""
}
```

Si `session.json` est absent, `make monitor` affichera un avertissement WARN :
> "⚠️ session.json absent — data may mix multiple runs"

### Session data checks (V2-P7.1)

Les checks de session sont **read-only** et distincts du monitoring infra global :

| Check | Condition WARN |
|-------|---------------|
| `session_metadata_present` | `session.json` absent |
| `equity_timeline_monotonicity` | Timestamps non-monotones dans `equity.jsonl` |
| `large_time_gap` | Écart > 7 jours entre barres consécutives |
| `equity_reset_detection` | Equity revient près de la valeur initiale après avoir monté > 2% |
| `funding_consistency` | Funding dans `equity.jsonl` ≠ total dans `trades.jsonl` (> 20% écart) |
| `trades_date_range` | Trades hors de la plage de dates equity |

**Important** : ces checks sont des **heuristiques**. Un WARN session ne signifie pas
forcément que les données sont inutilisables — il signale qu'une vérification manuelle
est recommandée avant d'interpréter les métriques.

### Distinction infra OK vs données exploitables

`make monitor` distingue maintenant deux niveaux :

**Global status** (infra monitoring) :
- Couvre : invariants comptables, portfolio drift, market drift
- `OK` = l'infrastructure de monitoring fonctionne correctement
- **Ne valide PAS automatiquement les données paper comme exploitables**

**Session status** (qualité des données) :
- `OK` = session propre, données cohérentes
- `WARN` = signal de mélange détecté, interpréter avec prudence
- `ALERT` = incohérence forte, ne pas utiliser pour décision trading

**Verdict final dans `make monitor` :**
- `✅ Monitoring infra OK — paper data session clean.` → les deux sont OK
- `⚠️ Monitoring infra OK — but SESSION DATA may be suspect.` → infra OK mais données douteuses
- `🚨 Monitoring infra ALERT/FAIL — investigate before trading.` → problème sérieux

### Arrêter le système

Le système est sans daemon en mode offline. Stopper simplement l'exécution du script.

Pour réinitialiser proprement (avec archive) :

```bash
make paper-reset
```

---

## 8. En cas de divergence comptable (WARN ou FAIL)

1. Lire les détails dans la sortie de `reconcile_paper.py`.
2. Vérifier si `data/paper/equity.jsonl` est cohérent avec `data/paper/positions.json`.
3. Si le fichier `positions.json` est corrompu : supprimer et relancer `run_paper_once.py`.
4. Si le cash est négatif : vérifier les coûts d'entrée (bug potentiel si `notional_usd` > `initial_cash`).

**Seuils de réconciliation :**
| Seuil | Niveau |
|-------|--------|
| Δ equity < 0.5% | OK |
| Δ equity 0.5%–2.0% | WARN |
| Δ equity > 2.0% | FAIL |
| Open positions differ | FAIL |

---

## 9. Pourquoi zéro trade pendant plusieurs semaines est normal

La stratégie Funding Carry est conçue pour rester **100% cash** lorsque les conditions
de financement ne sont pas favorables. C'est un comportement défensif intentionnel :

- **Bear 2022** : 0 trade BTC + 0 trade ETH (funding négatif/bas)
- **Jan–Oct 2025** : 0 trade (funding insuffisant)

La valeur de la stratégie est dans **l'absence de pertes** pendant les périodes
défavorables, combinée à des gains solides en bull market (Sharpe 3–5 sur les folds actifs).

> "La stratégie ne perd pas en bear market — elle ne trade pas."

---

## 10. Fichiers de persistance

| Fichier | Contenu | Action |
|---------|---------|--------|
| `data/paper/positions.json` | Open positions courantes | Écrasé à chaque bar |
| `data/paper/equity.jsonl` | Historique equity bar-by-bar | Append uniquement |
| `data/paper/trades.jsonl` | Trades complétés | Append uniquement |

Ces fichiers sont dans `.gitignore` — ils ne sont jamais commités.

---

## 11. Extension vers live (non implémentée — V3)

Pour connecter à Binance live :

1. Implémenter `LiveFeed` dans `src/paper/feed.py` (actuellement un stub).
2. Charger les clés depuis `Settings` (`.env`), jamais depuis le code source.
3. Implémenter `BinanceTestnetExecutor` en remplacement de `PaperExecutor`.
4. Mettre en place un cron (systemd / supervisord) pour l'exécution quotidienne.
5. Ajouter alertes Telegram via `python-telegram-bot` (V2-P7).

---

*Maintenu par l'équipe V2. Dernière mise à jour : 2026-05-10 (V2-P7.1 session management ajouté).*
