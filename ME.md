# arxiv-agentic-watch

Assistant de veille scientifique basé sur des agents IA : il interroge un corpus d'articles arXiv
via une base vectorielle, un graphe de connaissances et une mémoire temporelle, avec une architecture
multi-agents, des serveurs MCP, une API sécurisée et une observabilité complète.

> Projet fil rouge d'un programme de montée en compétence de 10 semaines sur l'IA agentique.

## Sommaire
- [Objectifs](#objectifs)
- [Architecture](#architecture)
- [Stack technique](#stack-technique)
- [Structure du dépôt](#structure-du-dépôt)
- [Démarrage rapide](#démarrage-rapide)
- [Configuration](#configuration)
- [Utilisation](#utilisation)
- [Graphe de connaissances](#graphe-de-connaissances)
- [Serveurs MCP](#serveurs-mcp)
- [Sécurité](#sécurité)
- [Évaluation](#évaluation)
- [Observabilité et supervision](#observabilité-et-supervision)
- [Exemples de questions multi-sauts](#exemples-de-questions-multi-sauts)
- [Feuille de route](#feuille-de-route)
- [Journal d'échecs et leçons apprises](#journal-déchecs-et-leçons-apprises)
- [Licence](#licence)

## Objectifs
- Répondre à des questions complexes sur la littérature agents / MCP / GraphRAG / sécurité des LLM.
- Comparer RAG vectoriel, GraphRAG et approche hybride.
- Maintenir une mémoire temporelle : « qu'est-ce qui a changé depuis le mois dernier ? »
- Démontrer des pratiques de production : sécurité, évaluation continue, supervision.

## Architecture

```text
            ┌──────────────┐
 Utilisateur│  API FastAPI │  JWT, rate limiting, streaming SSE
            └──────┬───────┘
                   │
         ┌─────────▼──────────┐
         │ Superviseur        │  LangGraph (checkpoints, human-in-the-loop)
         └──┬──────┬───────┬──┘
            │      │       │
   ┌────────▼┐ ┌───▼────┐ ┌▼─────────┐
   │Recherche│ │ Graphe │ │ Synthèse │   agents workers
   └────┬────┘ └───┬────┘ └──────────┘
        │ MCP      │ MCP
 ┌──────▼─────┐ ┌──▼──────────────┐
 │ Serveur    │ │ Serveur MCP KG  │  lecture seule
 │ MCP arXiv  │ │ (Neo4j)         │
 └──────┬─────┘ └──┬──────────────┘
        │          │
   API arXiv   Neo4j + Graphiti + index vectoriel

 Traces, logs, métriques ──► LangSmith / OpenTelemetry ──► dashboards, alertes
```

TODO : remplacer ce schéma ASCII par un diagramme exporté (`docs/architecture.png`).

## Stack technique
| Couche | Technologies |
|---|---|
| Orchestration | LangChain, LangGraph |
| Agents et outils | Serveurs MCP (SDK Python) |
| Données | Neo4j (graphe + index vectoriel), Graphiti (mémoire temporelle) |
| API | FastAPI, Pydantic, JWT |
| Observabilité | LangSmith, OpenTelemetry, logs JSON |
| Qualité | pytest, évaluations LangSmith, CI |
| Déploiement | Docker, Docker Compose |

## Structure du dépôt
```text
.
├── api/              # API FastAPI (routes, auth, streaming)
├── agents/           # Graphes LangGraph, superviseur et workers
├── ingestion/        # Collecte arXiv, extraction d'entités, import Neo4j
├── mcp_servers/      # Serveurs MCP (arxiv, knowledge graph)
├── eval/             # Datasets, évaluateurs, tests de régression
├── security/         # Threat model, tests d'attaque, garde-fous
├── docs/             # Schémas, runbook, notes de conception
├── docker-compose.yml
├── requirements.txt
└── README.md
```

## Démarrage rapide

### Prérequis
- Python 3.11 ou supérieur
- Docker et Docker Compose
- Un compte LangSmith et une clé d'API de LLM

### Installation
```bash
git clone [https://github.com/](https://github.com/)<ton-user>/arxiv-agentic-watch.git
cd arxiv-agentic-watch
cp .env.example .env        # puis renseigner les variables
docker compose up -d        # API, Neo4j, collecteur de traces
```

### Ingestion du corpus
```bash
python -m ingestion.run --query "agentic AI OR model context protocol" --max-papers 500
```

## Configuration
| Variable | Description |
|---|---|
| `LLM_API_KEY` | Clé du fournisseur de LLM |
| `LANGSMITH_API_KEY` | Clé LangSmith (tracing et évaluation) |
| `LANGSMITH_TRACING` | `true` pour activer le tracing |
| `NEO4J_URI` / `NEO4J_USER` / `NEO4J_PASSWORD` | Connexion Neo4j (utilisateur en lecture seule pour les agents) |
| `JWT_SECRET` | Secret de signature des jetons |
| `INGESTION_BUDGET_USD` | Plafond de coût d'extraction par LLM |

Ne commite jamais le fichier `.env`.

## Utilisation
```bash
curl -N -X POST http://localhost:8000/chat \
  -H "Authorization: Bearer <token>" \
  -H "Content-Type: application/json" \
  -d '{"message": "Quelles méthodes de mémoire d'agent sont évaluées sur le même benchmark ?"}'
```

## Graphe de connaissances
- **Nœuds :** Article, Auteur, Méthode, Dataset, Benchmark, Modèle
- **Relations :** `CITE`, `UTILISE`, `ÉVALUE_SUR`, `PROPOSE`, `AMÉLIORE`

TODO : ajouter une capture du schéma (`docs/graph_schema.png`) et les statistiques du graphe (nombre de nœuds et de relations).

## Serveurs MCP
| Serveur | Outils exposés | Accès |
|---|---|---|
| `arxiv` | recherche, métadonnées, texte d'un article | lecture seule |
| `kg` | schéma, recherche d'entités, voisinage, Cypher validé | lecture seule |

## Sécurité
- Threat model : `security/threat_model.md`
- Mesures : moindre privilège sur Neo4j, validation des schémas d'outils, exécution Cypher en lecture seule, confirmation humaine pour les actions d'écriture, journaux d'audit, masquage des données sensibles dans les traces
- Tests d'attaque automatisés : injection indirecte via PDF, description d'outil piégée, injection Cypher

```bash
pytest security/
```

## Évaluation
- Dataset : `eval/dataset.jsonl` (30 à 50 questions avec réponses attendues)
- Évaluateurs : hors ligne (code, LLM-as-judge) et en ligne (sur les traces de production)
- La CI échoue si le score passe sous le seuil défini.

| Méthode | Exactitude | Latence P95 | Coût / requête |
|---|---|---|---|
| RAG vectoriel | TODO | TODO | TODO |
| GraphRAG | TODO | TODO | TODO |
| Hybride | TODO | TODO | TODO |

## Observabilité et supervision
- Traces : LangSmith, avec métadonnées (utilisateur, version, environnement)
- Logs structurés JSON avec identifiant de requête
- SLO : taux de réussite des tâches, latence P95, coût par requête
- Alertes : TODO (Slack ou e-mail)
- Runbook d'incident : `docs/runbook.md`

## Exemples de questions multi-sauts
1. Quelles méthodes de mémoire d'agent ont été évaluées sur le même benchmark que X ?
2. Quels auteurs relient les travaux sur la sécurité MCP et le tool poisoning ?
3. Qu'est-ce qui est apparu ce mois-ci sur les systèmes multi-agents ?

TODO : ajouter pour chacune la réponse du RAG classique et celle de GraphRAG.

## Feuille de route
- [ ] S1 : agent ReAct et tracing LangSmith
- [ ] S2 : API FastAPI en streaming
- [ ] S3 : graphe LangGraph avec checkpoints
- [ ] S4 : serveur MCP arXiv
- [ ] S5 : graphe de connaissances et GraphRAG
- [ ] S6 : mémoire temporelle et serveur MCP du graphe
- [ ] S7 : architecture multi-agents
- [ ] S8 : sécurité
- [ ] S9 : évaluation et supervision
- [ ] S10 : intégration et publication

## Journal d'échecs et leçons apprises
Voir `docs/failure_log.md` : boucles d'agent, hallucinations d'outils, injections, coûts inattendus.

## Licence
MIT (TODO : vérifier la compatibilité avec les licences des données et des dépendances).