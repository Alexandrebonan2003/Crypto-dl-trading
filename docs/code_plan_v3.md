# code_plan_v3.md

# Plan de code V3 — Mise en production capital réel

> **Version :** V3 amendée post-V2 paper trading. Ce document étend le backlog V2.
> Il ne modifie aucun module V2 sauf pour wrapper les ordres dans le safety guard
> V3. L'architecture V2 reste intacte et utilisable.
>
> Chaque tâche V3 suppose que toutes les gates V2 sont passées (paper trading 12+
> semaines stable, Sharpe > 1, écart < 30%).
>
> **Principe directeur V3 :** aucun nouveau modèle, aucune nouvelle stratégie,
> aucune nouvelle feature. La V3 est une couche **opérationnelle et de sécurité**
> au-dessus de la V2.

---

## 1. Conventions héritées de V2

Toutes les conventions V1 + V2 s'appliquent (stack, style, reproductibilité,
zéro leakage, coûts dès le jour 1, baseline-first, MVP/ENRICH).

**Ajouts V3 :**

- **Module `src/v3/`** dédié — sépare clairement la couche opérationnelle live
  des modules de recherche V1/V2
- **Hard limits** comme constantes Python module-level — modification = commit Git
- **Engagement écrit** versionné Git, signé par hash
- **Audit Git strict** pour `src/v3/hard_limits.py` — co-signature requise (via
  GitHub branch protection si remote)
- **Loggers structurés JSON** pour live trading — facilitent post-mortem
- **Persistence par fichier** pour kill-switch (pas de DB) — simple et auditable
- **python-binance** ou **ccxt-pro** pour exécution live (vs ccxt sync en V2)
- **prometheus-client** pour métriques système (optionnel, ENRICH)
- **emails / smtplib** ou service tiers (Mailgun) pour alertes critiques

---

## 2. Extensions de l'arborescence V2

```
crypto-dl-trading/
├── docs/
│   ├── V3_ENGAGEMENT.md                     # V3 — engagement écrit signé
│   ├── V3_HARD_LIMITS.md                    # V3 — doc des limites + rationale
│   ├── V3_SECURITY.md                       # V3 — procédure sécurité
│   ├── V3_runbook.md                        # V3 — runbook opérationnel
│   ├── V3_incident_response.md              # V3 — procédures incident
│   ├── V3_postmortem_template.md            # V3 — template post-mortem
│   ├── V3_taxes_FR.md                       # V3 — guide fiscal FR
│   ├── V3_oos_methodology.md                # V3 — méthodo replay OOS
│   └── v3_postmortems/                      # V3 — post-mortems datés
│       └── README.md
├── data/
│   └── v3/
│       ├── oos_replay/                      # V3 — outputs OOS replay
│       ├── live_state/                      # V3 — état runtime persistant
│       │   ├── .killed                      # V3 — kill-switch state file
│       │   ├── capital.json                 # V3 — capital alloué actuel
│       │   ├── last_scaling.json            # V3 — date dernier scaling
│       │   └── consecutive_losses.json      # V3 — compteur pertes consécutives
│       ├── live_trades/                     # V3 — trades live persistés
│       ├── slippage_log/                    # V3 — slippage tracking
│       └── reconciliation/                  # V3 — rapports reconcil 30min
├── reports/
│   ├── V3_p1_oos_replay.html                # V3 — rapport OOS replay
│   ├── V3_p3_paper_live_final.html          # V3 — rapport paper live 3 mois
│   ├── V3_live/                             # V3 — rapports mensuels live
│   │   └── {YYYY-MM}.md
│   └── V3_live_dashboard_template.html      # V3 — dashboard template
├── scripts/
│   ├── v3_setup_account.py                  # V3 — wizard setup compte Binance
│   ├── run_oos_replay.py                    # V3 — orchestration replay 12 mois
│   ├── test_kill_switch_dry_run.py          # V3 — test stress kill-switch
│   ├── v3_check_scaling_eligibility.py      # V3 — CLI check scaling
│   ├── run_v3_live.py                       # V3 — entry point live trading
│   ├── v3_emergency_flatten.py              # V3 — flatten urgence
│   ├── v3_export_trades_for_tax.py          # V3 — export annuel fiscal
│   └── v3_reconcile_balance.py              # V3 — réconciliation 30min
├── src/
│   └── v3/                                  # V3 — module entièrement nouveau
│       ├── __init__.py
│       ├── hard_limits.py                   # V3 — constantes immuables
│       ├── kill_switch.py                   # V3 — kill-switch persistant
│       ├── safety_guard.py                  # V3 — validateur d'ordres
│       ├── capital_allocator.py             # V3 — allocator avec scaling
│       ├── scaling_engine.py                # V3 — décision scaling auto
│       ├── live_metrics.py                  # V3 — calcul Sharpe, MaxDD live
│       ├── oos_replay.py                    # V3 — moteur replay OOS
│       ├── live_executor.py                 # V3 — wrapper executor live (vs paper V2)
│       ├── reconciliation.py                # V3 — reconcil 30min vs Binance
│       ├── audit_log.py                     # V3 — logger structuré JSON
│       └── monitoring/
│           ├── __init__.py
│           ├── dashboard_live.py            # V3 — Streamlit V3 live
│           ├── alerts_critical.py           # V3 — alertes critiques
│           ├── heartbeat.py                 # V3 — heartbeat 5min
│           ├── slippage_tracker.py          # V3 — slippage réel
│           └── latency_monitor.py           # V3 — latence inférence + exec
├── tests/
│   └── v3/                                  # V3 — tests dédiés
│       ├── test_hard_limits.py
│       ├── test_kill_switch.py
│       ├── test_safety_guard.py
│       ├── test_capital_allocator.py
│       ├── test_scaling_engine.py
│       ├── test_oos_replay.py
│       ├── test_live_executor.py
│       └── test_reconciliation.py
└── ...                                      # V1+V2 inchangés
```

---

## 3. Backlog V3 — tâche par tâche

22 tâches au total : 19 [MVP] + 3 [ENRICH].

---

### Phase V3-P0 — Engagement + setup compte + sécurité

---

#### TASK-V3-01 [MVP] — Engagement écrit Git + structure dossiers V3

**Prérequis :** Gate V2-P6 passée.
**Fichiers à créer :** `docs/V3_ENGAGEMENT.md`, `src/v3/__init__.py`,
`tests/v3/__init__.py`, `data/v3/.gitkeep`, `docs/v3_postmortems/README.md`.

**Contenu `V3_ENGAGEMENT.md` :** texte exact du §2 du `execution_plan_v3.md`,
avec date du commit et hash SHA256 fourni par Git.

**Procédure :**
1. Créer le fichier avec le texte d'engagement
2. `git add docs/V3_ENGAGEMENT.md && git commit -m "V3: engagement écrit signé"`
3. Le hash du commit devient la signature de l'engagement

**Tests :** simple : le fichier existe et matche un template attendu (test
unitaire qui vérifie présence de mots-clés "engagement", "leverage", "1000 EUR",
"kill-switch", etc.).

---

#### TASK-V3-02 [MVP] — Setup compte Binance live + clés API + sécurité

**Prérequis :** TASK-V3-01.
**Fichiers à créer :** `docs/V3_SECURITY.md`, `scripts/v3_setup_account.py`,
`.env.v3.template`.

**Pas de code complexe — c'est une checklist + un wizard CLI :**

```python
# scripts/v3_setup_account.py
"""Wizard interactif pour la mise en place du compte V3.
- Vérifie les permissions des clés API (lecture seule au démarrage)
- Teste fetch_balance via ccxt
- Teste alerte Telegram dédiée V3
- Teste alerte email dédiée V3
- Affiche checklist sécurité (2FA hardware, IP whitelist, no withdrawals)
- Génère un rapport `docs/V3_setup_checklist_completed.md`
"""

class V3AccountSetupWizard:
    def run_checks(self) -> SetupChecklist: ...
    def test_telegram(self, bot_token: str, chat_id: str) -> bool: ...
    def test_email(self, smtp_config: dict) -> bool: ...
    def verify_api_permissions(self, api_key: str, secret: str) -> dict: ...
```

**Tests :** mockés (pas de vrai compte en CI).

**Important :** ce script ne contient AUCUN secret en dur. Tout passe par `.env`.

---

### Phase V3-P1 — OOS replay 12 mois

---

#### TASK-V3-03 [MVP] — Snapshot des modèles V2 au 2025-05-01

**Prérequis :** Gate V3-P0.
**Fichiers à créer :** `scripts/v3_snapshot_models.py`, `data/v3/snapshots/.gitkeep`.

```python
# scripts/v3_snapshot_models.py
"""Pour chaque stratégie V2 :
1. Identifie le dernier modèle entraîné sur données ≤ 2025-04-30
2. Copie modèle + scaler + config dans data/v3/snapshots/{strategy}/
3. Calcule SHA256 et committe dans data/v3/snapshots/MANIFEST.json
4. Génère un rapport docs/V3_snapshot_report.md (date, hash, perf training)

Le snapshot est immuable : tout commit modifiant data/v3/snapshots/ après
ce point déclenche un warning CI.
"""

@dataclass
class ModelSnapshot:
    strategy_name: str
    snapshot_date: datetime
    model_path: Path
    scaler_path: Path
    config_path: Path
    sha256: str
    training_metrics: dict
```

**Tests :** snapshot reproductible, hashes stables.

---

#### TASK-V3-04 [MVP] — Moteur OOS replay strict

**Prérequis :** TASK-V3-03.
**Fichiers à créer :** `src/v3/oos_replay.py`, `tests/v3/test_oos_replay.py`.

```python
# src/v3/oos_replay.py
class OOSReplayEngine:
    """Simule jour-par-jour le système V2 figé sur la période OOS.

    Garanties :
    - À chaque jour D, le système ne voit que les données ≤ D
    - Modèles immuables (SHA256 vérifié à chaque step)
    - Aucun appel à fit() ou train() autorisé pendant le replay
    """

    def __init__(self, snapshot_manifest: Path, oos_start: datetime,
                 oos_end: datetime, allocator: EqualRiskAllocator,
                 cost_model: PerpCostModel | SpotCostModel):
        self._verify_snapshot_integrity(snapshot_manifest)
        self._models = self._load_frozen_models(snapshot_manifest)

    def run(self) -> OOSReplayReport:
        for day_d in self._iter_days(self.oos_start, self.oos_end):
            features_until_d_minus_1 = self._build_features_causal(day_d)
            signals = self._infer_all_strategies(features_until_d_minus_1, day_d)
            allocation = self.allocator.compute_weights(...)
            orders = self._signals_to_orders(signals, allocation)
            fills = self._simulate_fills(orders, day_d)
            self._update_portfolio(fills, day_d)
        return self._build_report()

    def _verify_snapshot_integrity(self, manifest: Path) -> None:
        """Vérifie que les SHA256 des modèles correspondent au manifest.
        Lève une exception si modification détectée."""
```

**Tests critiques :**
- `test_oos_replay_no_peek` : injecter du bruit dans `data > D` → décisions à D
  inchangées (tolérance 0)
- `test_oos_replay_immutable_models` : tentative de fit() pendant replay → exception
- `test_oos_replay_full_year_btc_eth_sol` : run complet sur dataset mocké
- `test_oos_replay_snapshot_tampering` : modifier manuellement un snapshot →
  exception au démarrage

---

#### TASK-V3-05 [MVP] — Script run_oos_replay + rapport HTML

**Prérequis :** TASK-V3-04.
**Fichiers à créer :** `scripts/run_oos_replay.py`,
`scripts/generate_v3_p1_report.py`, `reports/V3_p1_oos_replay.html`,
`docs/V3_oos_methodology.md`.

```python
# scripts/run_oos_replay.py
"""Orchestration complète :
1. Vérifie engagement signé
2. Charge snapshot manifest
3. Lance OOSReplayEngine sur 2025-05-01 → 2026-04-30
4. Compare avec WF backtest fold récent même période
5. Génère rapport HTML avec :
   - Equity curves OOS vs WF
   - Distribution mensuelle returns
   - Performance par régime
   - Décomposition par stratégie
   - Heatmap calendaire des PnL quotidiens
   - Métriques: Sharpe, MaxDD, Calmar, Profit Factor, Win Rate
6. Décision automatique: PASS si Sharpe OOS > 1 ET écart < 20% ET MaxDD < 20%
   Sinon FAIL avec explications
"""
```

**Critère de gate V3-P1 :** rapport HTML committé avec décision PASS.

---

### Phase V3-P2 — Hard limits + kill-switch

---

#### TASK-V3-06 [MVP] — Hard limits hardcodés

**Prérequis :** Gate V3-P1.
**Fichiers à créer :** `src/v3/hard_limits.py`, `docs/V3_HARD_LIMITS.md`,
`tests/v3/test_hard_limits.py`.

```python
# src/v3/hard_limits.py
"""HARD LIMITS V3 — DO NOT MODIFY WITHOUT GIT COMMIT REVIEW

Modifications require:
- Dedicated commit
- Justification in commit body (min 200 chars)
- Branch protection: must be reviewed (if remote)
- Co-signed by self via signed commit (gpg sign)

These constants are FROZEN. Any attempt to monkey-patch them at runtime
raises HardLimitTamperingError.
"""
from typing import Final

# Capital
INITIAL_CAPITAL_EUR: Final[float] = 1000.0
MAX_CAPITAL_FIRST_YEAR_EUR: Final[float] = 3000.0
SCALING_INCREMENT_EUR: Final[float] = 500.0
SCALING_FREQ_DAYS: Final[int] = 90

# Leverage
MAX_LEVERAGE_PERP: Final[float] = 2.0
DEFAULT_LEVERAGE_PERP: Final[float] = 1.5

# Position
MAX_NOTIONAL_PER_TRADE_PCT: Final[float] = 25.0
MAX_NOTIONAL_PER_STRATEGY_PCT: Final[float] = 50.0
MAX_POSITIONS_OPEN: Final[int] = 6

# Loss limits
DAILY_LOSS_HALT_PCT: Final[float] = 4.0
WEEKLY_LOSS_HALT_PCT: Final[float] = 10.0
MAX_CONSECUTIVE_LOSSES_HALT: Final[int] = 8

# Kill-switch
TOTAL_DRAWDOWN_KILL_SWITCH_PCT: Final[float] = 25.0
COOLOFF_AFTER_KILL_HOURS: Final[int] = 168
POSTMORTEM_REQUIRED_BEFORE_RESTART: Final[bool] = True


class HardLimitTamperingError(Exception):
    """Raised on attempt to modify hard limits at runtime."""


def verify_hard_limits_integrity() -> None:
    """Called at startup. Verifies the hash of this file matches
    what's recorded in docs/V3_HARD_LIMITS_HASH.txt.
    If hash differs, raises HardLimitTamperingError."""
    import hashlib
    current_hash = hashlib.sha256(
        Path(__file__).read_bytes()
    ).hexdigest()
    expected_hash_file = Path(__file__).parent.parent.parent / "docs" / "V3_HARD_LIMITS_HASH.txt"
    if not expected_hash_file.exists():
        # Premier lancement — enregistre le hash
        expected_hash_file.write_text(current_hash + "\n")
        return
    expected = expected_hash_file.read_text().strip()
    if current_hash != expected:
        raise HardLimitTamperingError(
            f"Hard limits file modified! Expected hash {expected}, got {current_hash}. "
            f"If modification is legitimate, update {expected_hash_file} via dedicated commit."
        )
```

**Tests stress (`tests/v3/test_hard_limits.py`) :**
- `test_constants_are_final` : tentative de monkey-patch → exception
- `test_integrity_check_passes_clean` : sur fichier non modifié, OK
- `test_integrity_check_fails_on_tamper` : modifier hash file → exception
- `test_all_limits_are_positive` : sanity check valeurs

---

#### TASK-V3-07 [MVP] — Kill-switch persistant

**Prérequis :** TASK-V3-06.
**Fichiers à créer :** `src/v3/kill_switch.py`, `tests/v3/test_kill_switch.py`.

```python
# src/v3/kill_switch.py
class KillSwitch:
    """Persistent kill-switch backed by file on disk.
    Once triggered, ALL trading activities stop until manual reset."""

    KILL_FILE: Path = Path("data/v3/live_state/.killed")
    POSTMORTEM_DIR: Path = Path("docs/v3_postmortems/")

    def is_killed(self) -> bool:
        return self.KILL_FILE.exists()

    def trigger(self, reason: KillReason, metrics: dict) -> None:
        """Triggers the kill-switch:
        1. Creates .killed file with JSON payload
        2. Logs reason + metrics + timestamp
        3. Sends critical alerts (email + Telegram)
        4. Cannot be undone except via can_restart() workflow"""

    def can_restart(self) -> tuple[bool, list[str]]:
        """Returns (allowed, list_of_blocking_reasons).
        Restart allowed only if:
        1. KILL_FILE has been deleted manually (commit Git)
        2. Cooloff period (168h) elapsed since trigger
        3. Post-mortem document exists in POSTMORTEM_DIR with date matching trigger
        4. Post-mortem mentions the kill reason explicitly
        """

    def post_mortem_required(self, trigger_ts: datetime) -> bool: ...

@dataclass
class KillReason:
    type: Literal["total_dd", "consecutive_losses", "manual", "bug_panic"]
    detail: str
    triggered_at: datetime
```

**Tests :**
- `test_kill_switch_triggers_persists` : appel trigger → fichier créé
- `test_kill_switch_blocks_restart_no_postmortem` : sans post-mortem → blocking
- `test_kill_switch_blocks_restart_no_cooloff` : cooloff non écoulé → blocking
- `test_kill_switch_allows_restart_with_all_conditions` : tout OK → restart possible

---

#### TASK-V3-08 [MVP] — Safety guard (validateur d'ordres)

**Prérequis :** TASK-V3-07.
**Fichiers à créer :** `src/v3/safety_guard.py`, `tests/v3/test_safety_guard.py`.

```python
# src/v3/safety_guard.py
class OrderSafetyGuard:
    """Validates EVERY order against hard limits before submission to exchange.
    Rejects ANY order that violates limits, regardless of strategy or signal.
    Logs all rejections for audit."""

    def __init__(self, kill_switch: KillSwitch, capital_state: CapitalState,
                 portfolio: PortfolioState, audit_logger: AuditLogger):
        ...

    def validate(self, order: Order) -> ValidationResult:
        # 1. Kill-switch state
        if self.kill_switch.is_killed():
            return ValidationResult(approved=False, reason="kill_switch_active")

        # 2. Daily DD check
        if self.portfolio.daily_dd_pct() > DAILY_LOSS_HALT_PCT:
            return ValidationResult(approved=False, reason="daily_dd_exceeded")

        # 3. Weekly DD check
        if self.portfolio.weekly_dd_pct() > WEEKLY_LOSS_HALT_PCT:
            return ValidationResult(approved=False, reason="weekly_dd_exceeded")

        # 4. Total DD check (kill-switch trigger)
        if self.portfolio.total_dd_pct() > TOTAL_DRAWDOWN_KILL_SWITCH_PCT:
            self.kill_switch.trigger(...)
            return ValidationResult(approved=False, reason="total_dd_kill_switch")

        # 5. Leverage cap
        implied_leverage = order.notional / self.portfolio.equity
        if implied_leverage > MAX_LEVERAGE_PERP:
            return ValidationResult(approved=False, reason="leverage_exceeded")

        # 6. Notional per trade limit
        if order.notional / self.capital_state.allocated > MAX_NOTIONAL_PER_TRADE_PCT / 100:
            return ValidationResult(approved=False, reason="notional_per_trade_exceeded")

        # 7. Max positions open
        if len(self.portfolio.open_positions) >= MAX_POSITIONS_OPEN:
            if order.symbol not in [p.symbol for p in self.portfolio.open_positions]:
                return ValidationResult(approved=False, reason="max_positions_reached")

        # 8. Consecutive losses
        if self.portfolio.consecutive_losses >= MAX_CONSECUTIVE_LOSSES_HALT:
            return ValidationResult(approved=False, reason="max_consecutive_losses")

        # 9. Capital allocation matches scaling state
        if order.notional > self.capital_state.allocated * 1.1:  # 10% margin
            return ValidationResult(approved=False, reason="capital_overallocation")

        return ValidationResult(approved=True)
```

**Tests stress :**
- 12+ scenarios couvrant chaque branche de validate()
- `test_safety_guard_logs_all_rejections` : audit trail complet
- `test_safety_guard_kill_switch_short_circuit` : si kill_switch actif, pas de check ultérieur

---

#### TASK-V3-09 [MVP] — Tests stress kill-switch end-to-end

**Prérequis :** TASK-V3-08.
**Fichiers à créer :** `scripts/test_kill_switch_dry_run.py`,
`tests/v3/test_kill_switch_e2e.py`.

```python
# scripts/test_kill_switch_dry_run.py
"""End-to-end stress test on testnet:
1. Initialize V3 system with mock capital 1000€
2. Force progressive losses jusqu'à -25% (via signaux fakes)
3. Vérifier kill-switch déclenché à ~-25%
4. Tenter de redémarrer sans post-mortem → bloqué
5. Créer post-mortem dummy
6. Tenter de redémarrer sans cooloff → bloqué
7. Mock le passage du temps (cooloff)
8. Tenter restart → autorisé
9. Vérifier que toutes les positions ont été flatten avant kill
"""
```

---

### Phase V3-P3 — Paper live testnet 3 mois (validation infrastructure)

---

#### TASK-V3-10 [MVP] — Wrapper paper live V3 sur infra V2

**Prérequis :** Gate V3-P2.
**Fichiers à modifier :** `src/paper/executor.py` (V2) → wrapper avec safety guard.
**Fichiers à créer :** `src/v3/live_executor.py` (variante live, hors scope V3-P3
mais structure préparée).

```python
# src/v3/paper_executor_v3.py (extension de V2)
class PaperExecutorV3(BinanceTestnetExecutor):
    """V2 testnet executor + V3 safety guard wrapping every order.
    Used for V3-P3 final paper validation."""

    def __init__(self, *args, safety_guard: OrderSafetyGuard, **kwargs):
        super().__init__(*args, **kwargs)
        self.safety_guard = safety_guard

    async def place_order(self, order: Order) -> OrderResult:
        validation = self.safety_guard.validate(order)
        if not validation.approved:
            self.audit_logger.log_rejection(order, validation.reason)
            return OrderResult(rejected=True, reason=validation.reason)
        return await super().place_order(order)
```

**Pas de tests stress nouveaux** : on réutilise les tests V3-P2 mais avec
infra paper V2.

---

### Phase V3-P4 — Capital allocator + scaling automatisé

---

#### TASK-V3-11 [MVP] — Live metrics calculator

**Prérequis :** Gate V3-P3.
**Fichiers à créer :** `src/v3/live_metrics.py`, `tests/v3/test_live_metrics.py`.

```python
# src/v3/live_metrics.py
@dataclass
class LiveMetrics:
    period_start: datetime
    period_end: datetime
    sharpe_ratio: float
    max_drawdown_pct: float
    total_return_pct: float
    n_trades: int
    win_rate: float
    profit_factor: float
    consecutive_losses_current: int
    days_since_last_kill_switch: int | None  # None if never triggered

class LiveMetricsCalculator:
    """Computes live performance metrics from persisted trade log.
    Operates on real data only — never on simulated backtests."""

    def compute_window(self, trades: list[Trade], equity_curve: pl.DataFrame,
                        window_days: int = 90) -> LiveMetrics: ...

    def compute_per_strategy(
        self, trades: list[Trade], window_days: int = 90,
    ) -> dict[str, LiveMetrics]: ...
```

**Tests :**
- `test_sharpe_calculation_matches_reference` : valeur Sharpe vs calcul manuel
- `test_max_dd_with_no_drawdown` : returns positifs only → DD = 0
- `test_window_trims_correctly` : window 90 jours respectée

---

#### TASK-V3-12 [MVP] — Capital allocator + scaling engine

**Prérequis :** TASK-V3-11.
**Fichiers à créer :** `src/v3/capital_allocator.py`, `src/v3/scaling_engine.py`,
`tests/v3/test_capital_allocator.py`, `tests/v3/test_scaling_engine.py`.

```python
# src/v3/capital_allocator.py
class CapitalState:
    """Persistent state of capital allocation. Backed by JSON file."""
    STATE_FILE: Path = Path("data/v3/live_state/capital.json")

    deployed_capital_eur: float
    last_scaling_date: datetime | None
    scaling_history: list[ScalingEvent]
    deployment_date: datetime

    def save(self) -> None: ...
    def load(self) -> "CapitalState": ...

# src/v3/scaling_engine.py
class CapitalScalingEngine:
    """Decides automatically when to scale capital up.
    No manual override possible without code modification."""

    def check_eligibility(self, capital_state: CapitalState,
                          metrics_90d: LiveMetrics,
                          kill_switch: KillSwitch) -> ScalingDecision:
        reasons_to_block: list[str] = []

        # 1. Time since last scaling
        last_event = capital_state.last_scaling_date or capital_state.deployment_date
        days_since = (datetime.utcnow() - last_event).days
        if days_since < SCALING_FREQ_DAYS:
            reasons_to_block.append(
                f"Only {days_since} days since last scaling (need {SCALING_FREQ_DAYS})"
            )

        # 2. Sharpe gate
        if metrics_90d.sharpe_ratio <= 1.0:
            reasons_to_block.append(
                f"Sharpe {metrics_90d.sharpe_ratio:.2f} <= 1.0 over last 90 days"
            )

        # 3. MaxDD gate
        if metrics_90d.max_drawdown_pct >= 15.0:
            reasons_to_block.append(
                f"MaxDD {metrics_90d.max_drawdown_pct:.1f}% >= 15% over last 90 days"
            )

        # 4. Kill-switch history
        if kill_switch.has_triggered_in_last_days(SCALING_FREQ_DAYS):
            reasons_to_block.append("Kill-switch triggered in last 90 days")

        # 5. Capital ceiling
        if capital_state.deployed_capital_eur + SCALING_INCREMENT_EUR > MAX_CAPITAL_FIRST_YEAR_EUR:
            reasons_to_block.append(
                f"Would exceed MAX_CAPITAL_FIRST_YEAR_EUR ({MAX_CAPITAL_FIRST_YEAR_EUR}€)"
            )

        return ScalingDecision(
            eligible=len(reasons_to_block) == 0,
            blocking_reasons=reasons_to_block,
            new_capital_eur=capital_state.deployed_capital_eur + SCALING_INCREMENT_EUR
                if not reasons_to_block else capital_state.deployed_capital_eur,
        )
```

**Tests :** 8+ scenarios couvrant chaque branche de blocage.

---

#### TASK-V3-13 [MVP] — CLI scaling eligibility

**Prérequis :** TASK-V3-12.
**Fichiers à créer :** `scripts/v3_check_scaling_eligibility.py`.

```python
# scripts/v3_check_scaling_eligibility.py
"""CLI tool: 'uv run python scripts/v3_check_scaling_eligibility.py'

Output:
  Current capital: 1000.00 EUR
  Days since last scaling: 87 / 90
  Sharpe (90d): 1.34 (gate: >1.0) ✓
  MaxDD (90d): 11.2% (gate: <15%) ✓
  Kill-switch in last 90d: NO ✓

  Eligibility: NOT YET (3 days remaining)
  Next check date: 2026-08-15
  If eligible at next check: capital → 1500.00 EUR
"""
```

---

### Phase V3-P5 — Live trading capital réel

---

#### TASK-V3-14 [MVP] — Live executor (capital réel)

**Prérequis :** Gate V3-P4.
**Fichiers à créer :** `src/v3/live_executor.py`, `tests/v3/test_live_executor.py`.

```python
# src/v3/live_executor.py
class BinanceLiveExecutor:
    """Real Binance live trading executor — DO NOT USE WITHOUT V3 GATES PASSED.

    Differences vs PaperExecutorV3:
    - Real API endpoints (api.binance.com vs testnet.binance.vision)
    - Real money at stake
    - Stricter retry policy
    - Full audit logging of every API call
    - Idempotent via clientOrderId derived from signal hash
    """

    def __init__(self, api_key: str, api_secret: str,
                 safety_guard: OrderSafetyGuard,
                 audit_logger: AuditLogger):
        # Verify hard_limits integrity at instantiation
        verify_hard_limits_integrity()
        # Verify engagement file exists and matches expected hash
        self._verify_engagement_signature()
        ...

    async def place_order(self, order: Order) -> OrderResult:
        validation = self.safety_guard.validate(order)
        if not validation.approved:
            self.audit_logger.log_rejection(order, validation.reason)
            return OrderResult(rejected=True, reason=validation.reason)

        client_order_id = self._derive_idempotent_id(order)
        result = await self._send_with_retry(order, client_order_id)
        self.audit_logger.log_fill(order, result)
        return result
```

**Tests :** mockés via httpx_mock, aucun vrai appel API en CI.
**Note :** lancement réel uniquement après validation manuelle de toutes les
gates V3-P0 à V3-P4 par le runbook.

---

#### TASK-V3-15 [MVP] — Reconciliation 30min

**Prérequis :** TASK-V3-14.
**Fichiers à créer :** `src/v3/reconciliation.py`,
`scripts/v3_reconcile_balance.py`, `tests/v3/test_reconciliation.py`.

```python
# src/v3/reconciliation.py
class BalanceReconciler:
    """Compares local Portfolio state vs Binance exchange state every 30 minutes.
    Triggers critical alert if divergence > 0.5%."""

    def reconcile(self) -> ReconciliationReport:
        local = self.portfolio.snapshot()
        exchange = await self.executor.fetch_balance_and_positions()
        diff = self._compute_diff(local, exchange)
        if diff.balance_pct > 0.5:
            self.alerter.send_critical(
                title="Balance désync",
                detail=f"Local {local.equity:.2f} vs Exchange {exchange.equity:.2f}",
            )
        return ReconciliationReport(...)
```

**Cron 30min :** `scripts/v3_reconcile_balance.py` lancé via cron / systemd.

---

#### TASK-V3-16 [MVP] — Run V3 live entry point

**Prérequis :** TASK-V3-15.
**Fichiers à créer :** `scripts/run_v3_live.py`, `scripts/v3_emergency_flatten.py`.

```python
# scripts/run_v3_live.py
"""Entry point pour le live trading V3.

Boot sequence:
1. verify_hard_limits_integrity()
2. Verify V3_ENGAGEMENT.md hash matches
3. Verify kill-switch state (.killed file)
4. If killed: refuse to start, print restart procedure
5. Load capital state, scaling state
6. Initialize: WS consumer, inference service, live executor, safety guard
7. Print startup summary (capital, leverage cap, gates state)
8. Wait for explicit user confirmation (prompt: "Type CONFIRM to proceed:")
9. Start main loop

Main loop:
- Daily bar close → run inference for all 3 strategies
- Aggregate via allocator
- Validate every order via safety_guard
- Submit approved orders via live_executor
- Update portfolio state
- Check daily/weekly DD limits
- Persist state every iteration
"""

# scripts/v3_emergency_flatten.py
"""Script urgence: ferme TOUTES les positions ouvertes au market.
Usage:
    python scripts/v3_emergency_flatten.py --confirm

Required confirmation prompt + 5s countdown.
Triggers post-emergency report."""
```

---

### Phase V3-P6 — Monitoring renforcé

---

#### TASK-V3-17 [MVP] — Heartbeat + slippage tracker + latency monitor

**Prérequis :** Gate V3-P4.
**Fichiers à créer :** `src/v3/monitoring/heartbeat.py`,
`src/v3/monitoring/slippage_tracker.py`, `src/v3/monitoring/latency_monitor.py`,
tests associés.

```python
# src/v3/monitoring/heartbeat.py
class HeartbeatMonitor:
    """Logs every 5 min that the system is alive.
    External cron checks heartbeat file age every 15 min.
    If age > 15 min → critical alert (email + Telegram)."""

    HEARTBEAT_FILE = Path("data/v3/live_state/.heartbeat")
    HEARTBEAT_INTERVAL_SEC = 300
    ALERT_AGE_THRESHOLD_SEC = 900

    async def loop(self) -> None: ...
    def check_external(self) -> HeartbeatStatus: ...

# src/v3/monitoring/slippage_tracker.py
class SlippageTracker:
    """For each fill, compute realized slippage:
        slippage = (fill_price - mid_price_at_signal) / mid_price_at_signal
    Stores per-trade in data/v3/slippage_log/.
    Alerts if individual trade slippage > 30 bps."""

    def track_fill(self, signal: Signal, fill: Fill, mid_at_signal: float) -> None: ...
    def aggregate_30d(self) -> SlippageStats: ...

# src/v3/monitoring/latency_monitor.py
class LatencyMonitor:
    """Measures end-to-end latency:
    - bar_close_to_inference_done
    - inference_done_to_order_submitted
    - order_submitted_to_filled
    Alerts if any segment > 30s."""
```

**Tests :** simulation ticks, vérification timings.

---

#### TASK-V3-18 [MVP] — Dashboard Streamlit V3 live + alertes critiques

**Prérequis :** TASK-V3-17.
**Fichiers à créer :** `src/v3/monitoring/dashboard_live.py`,
`src/v3/monitoring/alerts_critical.py`, tests associés.

**Dashboard pages :** cf. §V3-P6 du `execution_plan_v3.md`. Refresh 30s.
Lecture state files JSON + parquets live + MLflow.

```python
# src/v3/monitoring/alerts_critical.py
class CriticalAlerter:
    """Multi-channel critical alerts: Telegram + email (+ optional SMS via Twilio).

    Alert types:
    - kill_switch_triggered
    - balance_desync (> 1%)
    - api_error_spike (> 10 errors in 5 min)
    - heartbeat_silence (> 15 min)
    - latency_spike (> 30s)
    - slippage_anomaly (> 30 bps)

    Dedup: max 1 alert/hour/type for non-kill_switch.
    Kill_switch alerts: always sent immediately, no dedup."""

    async def send_critical(self, alert_type: str, title: str, detail: str) -> None: ...
```

**Tests :** envoi forcé de chaque type d'alerte, vérification dedup.

---

#### TASK-V3-19 [ENRICH] — Métriques Prometheus

**Prérequis :** TASK-V3-18.
**Fichiers à créer :** `src/v3/monitoring/prometheus_metrics.py`.

Métriques exposées sur port 9091 :
- `v3_capital_eur` (gauge)
- `v3_pnl_24h_eur` (gauge)
- `v3_open_positions` (gauge)
- `v3_orders_placed_total` (counter)
- `v3_orders_rejected_total{reason}` (counter)
- `v3_inference_latency_seconds` (histogram)
- `v3_slippage_bps` (histogram)

Optionnel : Grafana dashboard si VPS de secours déployé.

---

### Phase V3-P7 — Procédures opérationnelles + comptabilité

---

#### TASK-V3-20 [MVP] — Runbook + procédures incident + post-mortem template

**Prérequis :** Gate V3-P5 (premier mois live clôturé).
**Fichiers à créer :** `docs/V3_runbook.md`, `docs/V3_incident_response.md`,
`docs/V3_postmortem_template.md`.

**Contenu :** cf. §V3-P7 du `execution_plan_v3.md`. Chaque procédure :
- Précondition (qu'est-ce qui a déclenché ?)
- Étapes pas à pas
- Critère de succès
- Que faire en cas d'échec

---

#### TASK-V3-21 [MVP] — Export trades fiscal FR

**Prérequis :** TASK-V3-20.
**Fichiers à créer :** `scripts/v3_export_trades_for_tax.py`,
`docs/V3_taxes_FR.md`.

```python
# scripts/v3_export_trades_for_tax.py
"""Export annuel pour déclaration fiscale française.

CSV columns:
- date_iso
- type (open/close)
- strategy
- asset
- side (long/short)
- quantity
- entry_price_usdt
- exit_price_usdt
- entry_eur (converti taux jour ECB)
- exit_eur
- pnl_eur
- fees_eur
- funding_eur (perp only)
- net_pnl_eur
- holding_period_days

Aggregates:
- Total réalisé EUR
- Total non-réalisé EUR (positions ouvertes au 31/12)
- Taxable amount (PFU 30%)

Usage: python scripts/v3_export_trades_for_tax.py --year 2026
"""
```

**Tests :** export sur trades mockés, vérification colonnes + totaux.

---

#### TASK-V3-22 [ENRICH] — VPS de secours

**Prérequis :** TASK-V3-21.
**Fichiers à créer :** `docs/V3_vps_setup.md`, `scripts/v3_deploy_to_vps.sh`.

VPS Hetzner ARM ou équivalent (~5€/mois). Setup :
- Ubuntu 24.04 LTS
- uv + Python 3.11
- systemd services pour `run_v3_live`, `heartbeat`, `reconciliation`
- Secrets via .env chiffré (sops + age key)
- Backup quotidien des state files vers S3 / Backblaze (optionnel)

**Activation :** uniquement si machine locale pose problème opérationnel récurrent.
Sinon, local suffit pour D1.

---

## 4. Ordre exact d'implémentation V3

```
─── V2 DONE (gate V2-P6 passée) ───
TASK-V3-01  [MVP] Engagement écrit Git
TASK-V3-02  [MVP] Setup compte Binance + sécurité
─── Gate V3-P0 ───
TASK-V3-03  [MVP] Snapshot models V2
TASK-V3-04  [MVP] OOS replay engine
TASK-V3-05  [MVP] Run replay + rapport
─── Gate V3-P1 ───
TASK-V3-06  [MVP] Hard limits hardcodés
TASK-V3-07  [MVP] Kill-switch persistant
TASK-V3-08  [MVP] Safety guard
TASK-V3-09  [MVP] Tests stress E2E
─── Gate V3-P2 ───
TASK-V3-10  [MVP] Wrapper paper V3 sur infra V2
─── 3 mois paper live testnet (V3-P3 running) ───
─── Gate V3-P3 ───
TASK-V3-11  [MVP] Live metrics calculator
TASK-V3-12  [MVP] Capital allocator + scaling engine
TASK-V3-13  [MVP] CLI scaling eligibility
─── Gate V3-P4 ───
TASK-V3-14  [MVP] Live executor (capital réel)
TASK-V3-15  [MVP] Reconciliation 30min
TASK-V3-16  [MVP] Run V3 live + emergency flatten
─── DÉPLOIEMENT CAPITAL RÉEL 1000€ — V3-P5 START ───
TASK-V3-17  [MVP] Heartbeat + slippage + latency
TASK-V3-18  [MVP] Dashboard live + alertes critiques
TASK-V3-19  [ENRICH] Prometheus metrics
─── Gate V3-P6 ───
TASK-V3-20  [MVP] Runbook + procédures incident
TASK-V3-21  [MVP] Export trades fiscal FR
TASK-V3-22  [ENRICH] VPS de secours
─── Gate V3-P7 = V3 INFRASTRUCTURE DONE ───
─── 12 mois opération continue ───
```

**Total tâches MVP : 19. Total ENRICH : 3.**
**Total dev : 6-9 semaines.**

---

## 5. Commandes de validation V3

```bash
# Phase V3-P0
git log --oneline -- docs/V3_ENGAGEMENT.md   # vérifier commit signé
uv run python scripts/v3_setup_account.py    # wizard setup

# Phase V3-P1
uv run python scripts/v3_snapshot_models.py
uv run python scripts/run_oos_replay.py
make test-v3-replay                          # tests no-peek + integrity

# Phase V3-P2
make test-v3-hard-limits
uv run python scripts/test_kill_switch_dry_run.py

# Phase V3-P3 (paper live final)
uv run python scripts/run_paper_executor.py --use-v3-safety-guard

# Phase V3-P4
uv run python scripts/v3_check_scaling_eligibility.py

# Phase V3-P5 (LIVE)
uv run python scripts/run_v3_live.py
# En urgence:
uv run python scripts/v3_emergency_flatten.py --confirm

# Phase V3-P6
streamlit run src/v3/monitoring/dashboard_live.py

# Phase V3-P7
uv run python scripts/v3_export_trades_for_tax.py --year 2026
```

---

## 6. Critères de qualité code V3

Tous les critères V1+V2 s'appliquent. Ajouts V3 :

- **Tests obligatoires :** 100% des fichiers `src/v3/` ont tests unitaires
- **Coverage cible :** > 90% sur `src/v3/` (vs 80% V2). C'est du code qui touche
  le capital réel, niveau d'exigence supérieur.
- **Type hints strict :** mypy --strict obligatoire sur `src/v3/`
- **Pas de mutable defaults :** tout dataclass V3 a `frozen=True` quand possible
- **Loggers structurés :** tous les events V3 loggés en JSON via `loguru` avec
  champs standards (`ts`, `level`, `event_type`, `payload`)
- **Aucun secret en dur :** pre-commit hook `detect-secrets` activé
- **Audit Git :** commit modifiant `src/v3/hard_limits.py` requiert message > 200
  chars (hook `commit-msg` configuré)

```bash
make lint
make type      # mypy --strict on src/v3
make test      # target > 320 tests passing (V2: 280, V3: +40)
make test-cov  # coverage report
make audit-v3  # audit complet V3 (engagement hash + hard_limits hash + tests)
```

---

## 7. Hooks Git V3 (recommandés)

`.pre-commit-config.yaml` ajouts V3 :

```yaml
repos:
  - repo: local
    hooks:
      - id: v3-hard-limits-warning
        name: V3 hard limits modification warning
        entry: scripts/hooks/check_hard_limits_modification.sh
        language: script
        files: ^src/v3/hard_limits\.py$

      - id: v3-engagement-immutable
        name: V3 engagement file immutability check
        entry: scripts/hooks/check_engagement_unchanged.sh
        language: script
        files: ^docs/V3_ENGAGEMENT\.md$
```

Le premier hook affiche un avertissement clair quand `hard_limits.py` est modifié,
et exige un message de commit avec justification > 200 chars.

Le second hook bloque les modifications de `V3_ENGAGEMENT.md` sauf via un commit
spécifique nommé `V3-ENGAGEMENT-AMENDMENT`.

---

## 8. Récapitulatif V3 vs V2

| Aspect | V2 | V3 |
|---|---|---|
| Capital | 0 € (testnet) | 1000-3000 € réel |
| Modèles | Recherche, peuvent évoluer | Figés (snapshot signé) |
| Exécution | testnet.binance.vision | api.binance.com |
| Hard limits | Configs YAML modifiables | Constantes Python immuables |
| Kill-switch | Logique soft (DD halt) | Persistant fichier + post-mortem |
| Scaling capital | N/A | Auto, gates Sharpe + DD |
| Monitoring | Dashboard 60s + Telegram | + heartbeat + email + slippage + latency |
| Reconciliation | Quotidienne | 30 minutes |
| Procédures incident | Runbook V2 | Runbook V3 + post-mortem template |
| Comptabilité fiscale | N/A | Export PFU 30% annuel |
| Engagement écrit | N/A | Versionné Git, hash signé |
| Coverage code cible | 80% | 90% sur `src/v3/` |
| Mypy | strict V2 modules | strict + obligatoire sur `src/v3/` |
| Audit Git | Standard | Hooks pre-commit dédiés V3 |

**Bilan :** V3 = +22 tâches, +6-9 semaines de dev, +12 mois de running incompressible.
Aucun nouveau modèle ML/DL, aucune nouvelle stratégie. Tout l'effort est sur la
discipline opérationnelle, la sécurité, et l'audit trail.
