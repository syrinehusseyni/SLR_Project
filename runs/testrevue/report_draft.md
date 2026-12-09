# Synthèse : Utilisation des grands modèles de langage (LLM) pour générer des tests unitaires de logiciels

## Flux PRISMA

| Phase | Nombre |
|---|---:|
| Notices identifiées (toutes sources) | 18 |
| Doublons retirés | 3 |
| Études uniques | 15 |
| Études examinées (titre/résumé) | 15 |
| Études exclues | 1 |
| Études incluses | 14 |
| Décisions de screening encore ouvertes | 0 |
| Rapports recherchés | 14 |
| Rapports obtenus | 3 |
| Rapports non obtenus | 11 |
| Textes extraits | 3 |
| Extractions en échec | 0 |
| Articles évalués en qualité | 3 |
| Évaluations terminées | 3 |
| En attente de revue G4 | 0 |
| Incomplètes ou rejetées | 0 |

## Caractéristiques des études

| Étude | F1 · Type d'étude | F2 · Jeu de données | F3 · Modèle LLM | F4 · Métrique de couverture | F5 · Méthode de génération | F6 · Résultats comparatifs | F7 · Taxonomie des échecs | F8 · Méthode d'évaluation de validité | F9 · Métriques de maintenabilité | F10 · Métrique de couverture fonctionnelle | F11 · Analyse des causes | F12 · Stratégies d'atténuation | F13 · Adaptation d'architecture | F14 · Augmentation de données | F15 · Stratégie de fine-tuning | F16 · Signal de renforcement | F17 · Protocole d'évaluation | F18 · Considérations de déploiement |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| W7150931570 | étude expérimentale comparative contrôlée [p. 2] | MBPP2, un jeu de données de tâches Python pour débutants [p. 3] | manquant | manquant | manquant | manquant | Les variations stochastiques et l’absence de tests statistiques explicites limitent l’interprétation des corr… [p. 10] | Le cadre est organisé comme un pipeline linéaire de cinq composants clés. [p. 3] | manquant | manquant | Les variations stochastiques et l’absence de tests statistiques explicites limitent l’interprétation des corr… [p. 10] | Le cadre est organisé comme un pipeline linéaire de cinq composants clés. [p. 3] | manquant | MBPP2, un jeu de données de tâches Python pour débutants [p. 3] | manquant | manquant | manquant | Le cadre est organisé comme un pipeline linéaire de cinq composants clés. [p. 3] |
| doi-10-62441-actainnovations-v63i-2527 | Expérience comparative évaluant un cadre de génération de tests assistée par LLM, optimisé par rétroaction de… [p. 5] | non rapporté | non rapporté | non rapporté | non rapporté | non rapporté | manquant | Le système accepte le code source, les exigences fonctionnelles et la documentation disponible, puis analyse… [p. 4] | non rapporté | non rapporté | manquant | Le système accepte le code source, les exigences fonctionnelles et la documentation disponible, puis analyse… [p. 4] | non rapporté | non rapporté | non rapporté | non rapporté | non rapporté | Le système accepte le code source, les exigences fonctionnelles et la documentation disponible, puis analyse… [p. 4] |
| s2-eb3c862758b11cad8da09cd1e73fc0543297ff4e | Étude expérimentale avec une méthodologie multi-couches intégrant LLMs dans le pipeline de vérification de pu… [p. 2] | Un jeu de données de vérification incluant des testbenches HDL, des fichiers d'assertion et des logs d'erreur… [p. 2] | instruction tuning via RLHF et contraintes de domaine dans le prompt [p. 3] | Réduction de 35,4 % du temps de vérification total et augmentation de 21,8 % de la couverture fonctionnelle l… [p. 3] | instruction tuning via RLHF et contraintes de domaine dans le prompt [p. 3] | Réduction de 35,4 % du temps de vérification total et augmentation de 21,8 % de la couverture fonctionnelle l… [p. 3] | manquant | Intégration des sorties LLM avec les outils EDA traditionnels pour former un cadre hybride. [p. 3] | Réduction de 35,4 % du temps de vérification total et augmentation de 21,8 % de la couverture fonctionnelle l… [p. 3] | Réduction de 35,4 % du temps de vérification total et augmentation de 21,8 % de la couverture fonctionnelle l… [p. 3] | manquant | Intégration des sorties LLM avec les outils EDA traditionnels pour former un cadre hybride. [p. 3] | instruction tuning via RLHF et contraintes de domaine dans le prompt [p. 3] | Un jeu de données de vérification incluant des testbenches HDL, des fichiers d'assertion et des logs d'erreur… [p. 2] | instruction tuning via RLHF et contraintes de domaine dans le prompt [p. 3] | instruction tuning via RLHF et contraintes de domaine dans le prompt [p. 3] | Réduction de 35,4 % du temps de vérification total et augmentation de 21,8 % de la couverture fonctionnelle l… [p. 3] | Intégration des sorties LLM avec les outils EDA traditionnels pour former un cadre hybride. [p. 3] |

## Synthèse narrative par question

### RQ1. Dans quelle mesure les grands modèles de langage peuvent-ils générer des tests unitaires couvrant efficacement les cas limites par rapport aux tests écrits par des développeurs humains ?

#### Conception et données

W7150931570 est une étude expérimentale comparative contrôlée évaluant sept stratégies de prompt sur trois modèles de langage quantifiés open-source. [W7150931570, p. 2] W7150931570 applique son cadre sur le jeu de données MBPP2, composé de tâches Python conçues pour être résolues par des programmeurs débutants. [W7150931570, p. 3] doi-10-62441-actainnovations-v63i-2527 est une expérience comparative évaluant un cadre de génération de tests assistée par LLM, optimisé par rétroaction de couverture, sur des programmes de référence et des méthodes de base. [doi-10-62441-actainnovations-v63i-2527, p. 5] s2-eb3c862758b11cad8da09cd1e73fc0543297ff4e adopte une méthodologie multi-couches intégrant des LLMs dans le pipeline de vérification de puces GPU. [s2-eb3c862758b11cad8da09cd1e73fc0543297ff4e, p. 2] s2-eb3c862758b11cad8da09cd1e73fc0543297ff4e utilise un jeu de données de vérification incluant des testbenches HDL, des fichiers d'assertion et des logs d'erreurs provenant de conceptions de puces GPU. [s2-eb3c862758b11cad8da09cd1e73fc0543297ff4e, p. 2]

#### Modèles et génération

Le modèle LLM a été ajusté par instruction tuning via RLHF et a inclus des contraintes de domaine dans le prompt. [s2-eb3c862758b11cad8da09cd1e73fc0543297ff4e, p. 3]

#### Mesure et résultats

Le flux de vérification augmenté par un LLM a entraîné une réduction de 35,4 % du temps de vérification total et une augmentation de 21,8 % de la couverture fonctionnelle lors du premier cycle de simulation. [s2-eb3c862758b11cad8da09cd1e73fc0543297ff4e, p. 3]

### RQ2. Quels sont les principaux points faibles et modes d’échec des tests unitaires générés par les LLM en termes de validité, de maintenabilité et de couverture fonctionnelle ?

#### Risques et causes

Les variations stochastiques et l’absence de tests statistiques explicites limitent l’interprétation des corrélations observées dans le travail W7150931570. [W7150931570, p. 10]

#### Évaluation et métriques

Le cadre d’évaluation de validité décrit dans l’étude W7150931570 est organisé comme un pipeline linéaire de cinq composants clés. [W7150931570, p. 3] Dans l’étude doi-10-62441-actainnovations-v63i-2527, le système accepte le code source, les exigences fonctionnelles et la documentation disponible, puis analyse les fonctions, paramètres, conditions de flux de contrôle, branches et dépendances pertinentes pour identifier les composants à tester. [doi-10-62441-actainnovations-v63i-2527, p. 4] L’étude s2-eb3c862758b11cad8da09cd1e73fc0543297ff4e rapporte que l’intégration des sorties LLM avec les outils EDA traditionnels a permis de réduire de 35,4 % le temps de vérification total et d’augmenter de 21,8 % la couverture fonctionnelle lors du premier cycle de simulation. [s2-eb3c862758b11cad8da09cd1e73fc0543297ff4e, p. 3]

#### Atténuation

Le cadre est organisé comme un pipeline linéaire de cinq composants clés. [W7150931570, p. 3] Le système accepte le code source, les exigences fonctionnelles et la documentation disponible, puis analyse les fonctions, paramètres, conditions de flux de contrôle, branches et dépendances pertinentes pour identifier les composants à tester. [doi-10-62441-actainnovations-v63i-2527, p. 4] Les sorties du LLM sont intégrées avec des outils EDA traditionnels pour former un cadre hybride. [s2-eb3c862758b11cad8da09cd1e73fc0543297ff4e, p. 3]

### RQ3. Quelles adaptations d’architecture ou de processus d’entraînement des LLM pourraient améliorer la qualité, la fiabilité et l’adaptabilité des tests unitaires qu’ils produisent ?

#### Architecture et données

Le cadre de travail de W7150931570 utilise le jeu de données MBPP2 (Mostly Basic Python Problems) qui comprend des tâches de programmation Python conçues pour être résolubles par des programmeurs débutants. [W7150931570, p. 3] s2-eb3c862758b11cad8da09cd1e73fc0543297ff4e a appliqué un réglage d’instruction via Reinforcement Learning from Human Feedback (RLHF) et a inclus des contraintes de domaine dans le prompt afin de maintenir l’intégrité du contexte et de réduire les hallucinations. [s2-eb3c862758b11cad8da09cd1e73fc0543297ff4e, p. 3] s2-eb3c862758b11cad8da09cd1e73fc0543297ff4e a également créé un jeu de données de vérification comprenant des testbenches HDL, des fichiers d’assertion et des logs d’erreurs provenant de conceptions de puces GPU. [s2-eb3c862758b11cad8da09cd1e73fc0543297ff4e, p. 2]

#### Fine-tuning et renforcement

Dans l’étude s2-eb3c862758b11cad8da09cd1e73fc0543297ff4e, l’architecture a été adaptée par instruction tuning via Reinforcement Learning from Human Feedback (RLHF) et l’inclusion de contraintes de domaine dans le prompt afin de maintenir l’intégrité du contexte et de réduire les hallucinations. [s2-eb3c862758b11cad8da09cd1e73fc0543297ff4e, p. 3]

#### Évaluation et déploiement

Le cadre est organisé comme un pipeline linéaire de cinq composants clés. [W7150931570, p. 3] Le système accepte le code source, les exigences fonctionnelles et la documentation disponible, puis analyse les fonctions, paramètres, conditions de flux de contrôle, branches et dépendances pertinentes pour identifier les composants à tester. [doi-10-62441-actainnovations-v63i-2527, p. 4] L’intégration des sorties LLM avec les outils EDA traditionnels permet de créer un cadre hybride. [s2-eb3c862758b11cad8da09cd1e73fc0543297ff4e, p. 3] Le flux de vérification augmenté par le LLM a réduit de 35,4 % le temps de vérification total et augmenté de 21,8 % la couverture fonctionnelle lors du premier cycle de simulation. [s2-eb3c862758b11cad8da09cd1e73fc0543297ff4e, p. 3]

## Hétérogénéité et limites

- Preuves utilisées : 28 trouvées, 12 « non rapportées », 0 contradictoires. « Non rapporté » veut dire absent des extraits retenus, pas absent de l'article.
- Les études diffèrent par leurs jeux de données, leurs métriques et leurs contextes : les résultats sont décrits séparément, jamais moyennés ni additionnés, et aucune méta-analyse n'est faite.
- Le contrôle automatique vérifie que les preuves citées existent, que les nombres et les études nommées y figurent ; il ne juge ni le raisonnement ni la vérité des résultats : la relecture humaine G6 reste nécessaire.
- La grille qualité est propre au projet : elle décrit le reporting, elle n'est pas un outil validé de risque de biais.
- Profil qualité utilisable pour 3 études sur 3.

## Profil qualité du reporting

| Étude | Statut | Q1 | Q2 | Q3 | Q4 | Q5 | Q6 |
|---|---|---|---|---|---|---|---|
| W7150931570 | complete | oui | oui | partiel | non rapporté | partiel | oui |
| doi-10-62441-actainnovations-v63i-2527 | complete | oui | non rapporté | partiel | non rapporté | partiel | non rapporté |
| s2-eb3c862758b11cad8da09cd1e73fc0543297ff4e | complete | oui | oui | partiel | oui | partiel | non rapporté |

Les notes ne sont pas additionnées : la grille décrit le reporting, elle ne classe pas les études.

## Références (études citées)

- [W7150931570] Pragati Kumari, Novarun Deb (2026). Sustainability Analysis of Prompt Strategies for SLM-based Automated Test Generation. arXiv. https://doi.org/10.48550/arxiv.2604.02761
- [doi-10-62441-actainnovations-v63i-2527] Auteur inconnu (2026). LARGE LANGUAGE MODEL-ASSISTED SOFTWARE TESTING WITH AUTOMATED TEST GENERATION AND COVERAGE OPTIMISATION. Acta Innovations. https://doi.org/10.62441/actainnovations.v63i.2527
- [s2-eb3c862758b11cad8da09cd1e73fc0543297ff4e] Nilesh Patel (2025). AI-Driven Design Verification of Semiconductor ICs for Graphics Processing Unit Using LLMs. International Journal of Intelligent Systems and Applications in Engineering. https://www.semanticscholar.org/paper/eb3c862758b11cad8da09cd1e73fc0543297ff4e
