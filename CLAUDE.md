# CLAUDE.md

Tu travailles sur le projet `crypto-dl-trading`.

## Priorité absolue

La source de vérité principale est :

@docs/execution_plan_v1.md

Tu dois suivre ce plan d'exécution avant tout le reste.

## Référence technique

Quand tu implémentes une tâche, utilise aussi :

@docs/code_plan_v1.md

Le plan d'exécution décide **quoi faire et quand**.  
Le plan de code décide **comment le coder proprement**.

## État d'avancement

Lis toujours :

@CHANGELOG.md

Le `CHANGELOG.md` indique les tâches déjà terminées et la prochaine tâche à faire.

## V2 ignorée pour l'instant

Ignore totalement ces fichiers tant que toutes les gates V1 ne sont pas validées :

@docs/execution_plan_v2.md
@docs/code_plan_v2.md

Tu ne dois implémenter aucune tâche V2, aucune V1.5, aucun funding rate, aucun DVC, aucun on-chain, aucun macro, aucun TFT, aucun paper trading.

## Règles de travail

- Suivre strictement les phases et gates du plan d'exécution V1.
- Une seule tâche à la fois.
- Ne jamais passer à la phase suivante tant que la gate courante n'est pas validée.
- Ne jamais passer à la tâche suivante sans critères d'acceptation validés.
- Chaque tâche doit produire :
  - code ;
  - tests si concernés ;
  - commandes de validation exécutées ;
  - mise à jour `CHANGELOG.md`.
- Si une commande échoue, corriger avant de continuer.
- Ne jamais faire de scope creep.
- Ne jamais ajouter une brique V2 en V1.
- Toujours privilégier un pipeline simple, reproductible et testé à une architecture sophistiquée.

## Règles techniques non négociables

- Python 3.11.
- Gestion d'environnement avec `uv`.
- Qualité code : `ruff`, `mypy`, `pytest`.
- DataFrames : `polars` par défaut.
- Deep Learning : PyTorch / PyTorch Lightning.
- Tracking : MLflow.
- Logging : `loguru`, jamais de `print` dans le code projet.
- Type hints obligatoires sur les fonctions publiques.
- Docstrings Google sur les fonctions publiques.
- Pas de chemins en dur : utiliser `src/config/paths.py`.
- Pas de magic numbers : utiliser `src/config/constants.py`, `src/config/costs.py` ou des fichiers YAML.
- Timestamps UTC partout.
- Seed fixe via `DEFAULT_SEED = 42`.
- Toute normalisation doit être fit sur train uniquement, puis appliquée à val/test.
- Aucune feature à l'instant `t` ne doit utiliser de donnée future.

## Commandes qualité

À exécuter régulièrement :

```bash
make lint
make type
make test
```

Validation complète d'une gate selon le plan V1 :

```bash
make lint
make type
make test
make audit
```

Validation complète V1, quand les cibles existent :

```bash
make install
make lint
make type
make test
make dataset
make audit
make features
make report-final
```

## Gestion du CHANGELOG

À la fin de chaque tâche, ajouter une entrée dans `CHANGELOG.md` avec :

- identifiant de tâche ;
- résumé des fichiers créés/modifiés ;
- commandes exécutées ;
- résultat des validations ;
- éventuelles limites ou décisions techniques.

Si `CHANGELOG.md` n'existe pas, le créer.

## Première tâche

Commencer par la première tâche non terminée indiquée par `CHANGELOG.md`.

Si `CHANGELOG.md` est vide ou absent, commencer par :

`TASK-V1-01 — Initialisation du repo et de l'environnement uv`

## Comportement attendu au début de chaque tâche

Avant de coder, répondre brièvement avec :

1. phase V1 courante ;
2. tâche exacte ;
3. objectif ;
4. fichiers à créer ou modifier ;
5. critères d'acceptation ;
6. commandes de validation prévues.

Ensuite seulement, implémenter la tâche.

## Interdictions explicites en V1

Ne pas implémenter :

- funding rate ;
- DVC ;
- données dérivés avancées ;
- données on-chain ;
- données macro ;
- sentiment ;
- TFT ;
- auto-encodeur ;
- meta-labeling ;
- Optuna lourd ;
- Monte Carlo ;
- stress tests coûts avancés ;
- risk management avancé ;
- paper trading ;
- monitoring ;
- alerting Telegram ;
- retraining ;
- RL ;
- TimeGAN ;
- microstructure.

Ces sujets appartiennent à V1.5 ou V2, pas à la V1 stricte.

## Définition de terminé

Une tâche est terminée uniquement si :

- les fichiers prévus existent ;
- les tests prévus existent et passent ;
- les commandes de validation prévues passent ;
- `CHANGELOG.md` est mis à jour ;
- aucun scope creep n'a été introduit ;
- les critères d'acceptation de la tâche sont validés.
