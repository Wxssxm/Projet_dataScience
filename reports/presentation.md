# Système Intelligent Multi-Modèles pour la Rétention Client

**Présentation Soutenance — Projet Data Science M2**

Format : 17 slides — chaque slide est séparée par `---`
Placeholders figures : `![Figure: nom](nom-figure.png)` à remplacer dans Claude Design
Notes orateur : sous chaque slide en italique

---

## Slide 1 — Page de garde

**Système Intelligent Multi-Modèles pour la Rétention Client et l'Évaluation du Risque de Revenus**

Projet Data Science M2 — EFREI Paris
Module : Data Engineering & AI — Bloc 4 RNCP36739
Enseignante : Sarah Malaeb | Année 2025-2026

Auteur : Wassim Fayala

![Figure: logo-efrei + visuel-churn-hero](slide01-cover.png)

*Notes orateur : présenter le contexte, le module et le bloc de compétences validé.*

---

## Slide 2 — Contexte business & enjeu financier

**Le churn = menace économique #1 pour les entreprises SaaS/Télécom**

- Acquérir un client coûte **5 à 7×** plus cher que le fidéliser
- Impact direct sur le **MRR** (Monthly Recurring Revenue)
- Sur notre dataset (10 000 clients, 34,93 €/mois) :
  - **10,2 % de churn** = 1 021 clients à risque
  - **~428 000 € de revenu annuel à risque**
  - Récupérer 30 % via rétention ciblée = **~128 000 €/an préservés**

![Figure: schema-impact-financier-churn](slide02-financial-impact.png)

*Notes orateur : ancrer immédiatement le projet dans une logique business chiffrée. Le jury opérationnel doit voir le ROI dès la slide 2.*

---

## Slide 3 — Objectifs du projet

**Concevoir un MVP complet d'IA pour la rétention client**

| Brique | Livrable |
|---|---|
| Data Science | Pipeline preprocessing + EDA documentée |
| Modélisation | 4 modèles classification + 3 régression |
| Interprétabilité | SHAP local + global |
| Décisionnel | Dashboard Streamlit 4 pages |
| Industrialisation | API REST FastAPI (bonus) |

**2 tâches prédictives complémentaires** (1 seule était obligatoire) :
- Classification binaire du **churn**
- Régression de la **CLV** (Customer Lifetime Value)

![Figure: schema-architecture-globale](slide03-architecture.png)

*Notes orateur : annoncer dès le départ que vous avez fait plus que le minimum requis (2 tâches au lieu d'une, API au lieu de juste dashboard).*

---

## Slide 4 — Dataset & analyse exploratoire

**Customer Churn Prediction Business Dataset (Kaggle)**

- **10 000 clients × 32 variables** (19 numériques, 12 catégorielles)
- Variables clés : `tenure_months`, `monthly_fee`, `csat_score`, `nps_score`, `payment_failures`, `support_tickets`
- Pas de valeurs manquantes
- **Déséquilibre marqué : 10,2 % de churners** (1 021 sur 10 000)

**Top corrélations avec churn :**
- ↓ `csat_score` → ↑ churn
- ↓ `tenure_months` → ↑ churn
- ↑ `payment_failures` → ↑ churn

![Figure: heatmap-correlation-churn + distribution-churn-pie](slide04-eda.png)

*Notes orateur : insister sur le déséquilibre 10 %/90 % qui justifie nos choix méthodologiques (class_weight balanced, scale_pos_weight, métriques Recall/F1 plutôt qu'Accuracy).*

---

## Slide 5 — Architecture technique

**Stack complet du brut au déployé**

```
CSV brut (10K clients)
    ↓
Pipeline sklearn ColumnTransformer
    ├─ Numérique : SimpleImputer + StandardScaler
    └─ Catégoriel : OneHotEncoder (56 features)
    ↓
4 modèles classification + 3 modèles régression
    ↓
XGBoost (sérialisé .joblib)
    ↓
    ├─→ Dashboard Streamlit (4 pages)
    └─→ API REST FastAPI (4 endpoints)
```

**Stack** : Python 3.12 · scikit-learn · XGBoost · TensorFlow/Keras · SHAP · Streamlit · FastAPI · Pydantic v2

![Figure: schema-pipeline-bout-en-bout](slide05-stack.png)

*Notes orateur : montrer la séparation modèle/interface, point demandé par le sujet (page 4 : "Séparation modèle / interface, Sérialisation du modèle, Structuration d'un service IA").*

---

## Slide 6 — Pipeline de préparation des données

**Principe anti-data-leakage strict**

- `train_test_split(stratify=y, test_size=0.2, random_state=42)` → 8 000 train / 2 000 test
- **Le preprocessor est `fit` uniquement sur le train set**, puis `transform` appliqué au test
- Stratification respectée : 10,2 % de churn dans train ET test

**ColumnTransformer (sklearn) :**
- Pipeline numérique : `SimpleImputer(median) → StandardScaler`
- Pipeline catégoriel : `SimpleImputer(most_frequent) → OneHotEncoder(handle_unknown='ignore')`
- Résultat : **vecteur de 56 features** prêtes pour le ML

**Gestion du déséquilibre :**
- `class_weight='balanced'` (Logistic, RF, MLP)
- `scale_pos_weight=8.79` (XGBoost — ratio neg/pos)

![Figure: schema-pipeline-preprocessing](slide06-preprocessing.png)

*Notes orateur : c'est la slide où on désamorce la question piège du data leakage que le jury va probablement poser.*

---

## Slide 7 — Modèles testés

**4 algorithmes de classification + 3 de régression**

| Famille | Modèle | Hypothèse |
|---|---|---|
| Linéaire | Logistic Regression | Baseline interprétable |
| Ensemble (bagging) | Random Forest | Capture non-linéarités |
| Ensemble (boosting) | **XGBoost** | Optimisation séquentielle, régularisation L1/L2 |
| Deep Learning | MLP Keras (128→64→32→1) | Interactions complexes |

**Régression CLV :** Ridge, Random Forest Regressor, MLP Regressor

**Stratégie d'optimisation :**
- `RandomizedSearchCV(n_iter=20, cv=5, scoring='roc_auc')` pour RF & XGBoost
- `EarlyStopping(patience=10) + ReduceLROnPlateau` pour les MLP

![Figure: schema-comparaison-familles-modeles](slide07-models.png)

*Notes orateur : insister sur la progression baseline → complexe (recommandation explicite du sujet page 12).*

---

## Slide 8 — Résultats Classification

**Comparaison rigoureuse des 4 modèles**

| Modèle | Accuracy | Precision | **Recall** | F1 | **ROC-AUC** | Temps |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.666 | 0.185 | 0.667 | 0.289 | 0.724 | <1s |
| Random Forest | 0.754 | 0.265 | 0.794 | 0.397 | 0.819 | 16s |
| **XGBoost** | 0.718 | 0.243 | **0.838** | 0.377 | **0.820** | 4s |
| MLP | 0.755 | 0.220 | 0.554 | 0.315 | 0.733 | 9s |

→ **XGBoost retenu** : meilleur ROC-AUC + meilleur Recall (84 % des churners détectés)

![Figure: roc-curves + metrics-comparison](slide08-classification-results.png)

*Notes orateur : le Recall est la métrique business ici (un faux négatif = client perdu = coût élevé ; un faux positif = email retention = coût faible).*

---

## Slide 9 — Résultats Régression CLV

**3 modèles pour estimer `total_revenue`**

| Modèle | MAE (€) | RMSE (€) | R² | MAPE |
|---|---|---|---|---|
| Ridge Regression | 286 | 401 | 0.852 | 131 % |
| **Random Forest** | **251** | 398 | 0.854 | 74 % |
| MLP Regressor | 36 | 54 | **0.997** | 13 % |

**Analyse critique du R²=0.997 du MLP :**
- Relation quasi-déterministe captée : `total_revenue ≈ tenure_months × monthly_fee`
- → Le MLP a appris une formule arithmétique, pas une vraie capacité de généralisation
- → **Random Forest retenu en production** : R²=0.854 plus représentatif

![Figure: regression-predictions-vs-actual + residuals](slide09-regression-results.png)

*Notes orateur : LA slide qui montre votre maturité scientifique. Le jury va apprécier que vous rejetiez le meilleur score brut au profit du modèle le plus honnête.*

---

## Slide 10 — Choix du modèle final

**XGBoost retenu sur 5 dimensions**

| Critère | Logistic | RF | **XGBoost** | MLP |
|---|---|---|---|---|
| ROC-AUC | 0.724 | 0.819 | **0.820** | 0.733 |
| Recall | 0.667 | 0.794 | **0.838** | 0.554 |
| Interprétabilité | Haute | Moyenne | **Haute (SHAP)** | Faible |
| Vitesse | Très rapide | Modérée | **Rapide** | Lente |
| Déployabilité | Facile | Facile | **Facile** | Complexe |

**Matrice de confusion XGBoost (test set, 2 000 clients) :**

|  | Prédit No Churn | Prédit Churn |
|---|---|---|
| Réel No Churn | 1 286 | 510 (FP coût faible) |
| Réel Churn | 33 (FN coût élevé) | 171 (TP) |

→ **Recall 84 %** : on détecte 171 churners sur 204

![Figure: confusion-matrix-xgboost](slide10-confusion-matrix.png)

*Notes orateur : justifier que le meilleur modèle n'est pas forcément celui qui a le meilleur score brut, mais le meilleur compromis (recommandation explicite du sujet page 12).*

---

## Slide 11 — Interprétabilité globale (SHAP Summary)

**Quelles variables pilotent le modèle ?**

**Top 6 features (impact moyen sur la prédiction) :**

1. `csat_score` — satisfaction client
2. `tenure_months` — ancienneté (effet protecteur)
3. `monthly_logins` — engagement
4. `last_login_days_ago` — inactivité récente
5. `payment_failures` — incidents de paiement
6. `nps_score` — propension à recommander

**Lecture du graphique :**
- Bleu = valeur faible | Rouge = valeur élevée
- Position positive = pousse vers le churn
- Cohérent avec la théorie de la rétention : la **satisfaction et l'engagement sont les meilleurs prédicteurs**

![Figure: shap-summary-plot](slide11-shap-global.png)

*Notes orateur : faire le pont entre la statistique (Shapley values) et le métier (les variables font sens).*

---

## Slide 12 — Interprétabilité locale (SHAP Waterfall)

**Pourquoi CE client précis a 82 % de risque de churn ?**

Décomposition feature par feature de la prédiction :

- **Probabilité de base** (moyenne du dataset) : 10,2 %
- **+0.23** : `csat_score = 1` (très insatisfait)
- **+0.18** : `last_login_days_ago = 45` (inactif)
- **+0.15** : `payment_failures = 3`
- **+0.09** : `tenure_months = 8` (récent)
- **−0.04** : `monthly_fee` élevé (effet protecteur léger)
- **= Probabilité finale : 82 %**

**→ Action recommandée :** appel proactif Customer Success + résolution paiement

![Figure: shap-waterfall-client](slide12-shap-local.png)

*Notes orateur : c'est la slide qui transforme un modèle statistique en outil décisionnel. Le sujet mentionne explicitement page 13 : "Pourquoi ce client est-il classé à haut risque ?".*

---

## Slide 13 — Recommandations business actionnables

**De la prédiction à l'action : 6 signaux → 6 actions**

| Signal détecté par SHAP | Action recommandée |
|---|---|
| `csat_score < 3` | Appel proactif service client + offre personnalisée |
| `last_login_days_ago > 14` | Email de réengagement + nouvelles fonctionnalités |
| `payment_failures ≥ 2` | Contact préventif + facilité de paiement |
| `tenure_months < 6` | Programme onboarding renforcé |
| `nps_score < 0` | Enquête approfondie + escalade Customer Success Manager |
| `support_tickets ≥ 3 + temps long` | Priorité résolution + escalade managériale |

**Priorisation financière :**

`Score_priorité = P(churn) × monthly_fee`

→ Concentrer les efforts sur clients à **haut risque ET haute valeur**

![Figure: matrice-prioritisation-clients](slide13-actions.png)

*Notes orateur : le sujet demande explicitement page 13 "Quelle action concrète peut être mise en place pour réduire ce risque ?". Cette slide y répond.*

---

## Slide 14 — Dashboard décisionnel (Streamlit)

**4 pages orientées utilisateur métier**

1. **Vue d'ensemble / KPIs**
   - Total clients, taux de churn, revenu mensuel à risque
   - Distribution des probabilités, scatter Fee × Tenure

2. **Analyse des facteurs de risque**
   - Feature importance + boxplots interactifs
   - Top 10 clients à risque (filtrable, exportable)

3. **Comparaison des modèles**
   - Tableau stylé + radar chart Plotly
   - Sélecteur de matrice de confusion

4. **Simulateur client**
   - Formulaire 30 champs → jauge probabilité
   - Top 3 facteurs SHAP de la prédiction
   - Toggle : prédiction locale OU appel API REST

![Figure: dashboard-screenshots-4-pages](slide14-dashboard.png)

*Notes orateur : insister sur la distinction explicite faite par le sujet entre visualisations EDA (rapport) et dashboard (utilisateur métier). Le toggle API montre l'architecture Front/API/Modèle réaliste.*

---

## Slide 15 — Industrialisation API REST (FastAPI)

**Service d'inférence prêt pour intégration CRM/marketing**

**Architecture :**
```
Client (CRM / Dashboard / cURL)
    ↓ HTTP POST /predict
FastAPI + Pydantic v2 (validation)
    ↓ transform via preprocessor.joblib
XGBoost (best_model.joblib)
    ↓ predict_proba
Réponse JSON
```

**4 endpoints :**
- `POST /predict` (single)
- `POST /predict/batch` (≤1 000 clients)
- `GET /health`
- `GET /model-info`

**Validation Pydantic :** `age ∈ [18,100]`, `csat_score ∈ [0,5]`, `nps_score ∈ [0,100]`
**Documentation :** Swagger auto-générée à `/docs`

![Figure: schema-api-architecture + swagger-screenshot](slide15-api.png)

*Notes orateur : rappeler que l'API était optionnelle dans le sujet — c'est un bonus. Le dashboard peut l'appeler (toggle) pour reproduire l'architecture pro recommandée page 16 du sujet.*

---

## Slide 16 — Limites & perspectives

**Honnêteté académique sur les limites identifiées**

**Limites :**
- Volume 10 K limite l'avantage du Deep Learning (XGBoost > MLP ici)
- Pas de **features temporelles** (trend usage 3 mois)
- **Concept drift** non monitoré (à ajouter en prod : Evidently/MLflow)
- Régression CLV biaisée par relation `revenue ≈ tenure × fee`
- Seuil de décision fixe à 0.5 (ajustement coût FP/FN possible)

**Perspectives d'amélioration :**
- LightGBM, CatBoost (gestion native catégorielles)
- Modèles de survie (temps jusqu'au churn)
- MLOps : MLflow tracking + A/B testing stratégies
- Cloud : BigQuery / Cloud Run / Streamlit Cloud
- Segmentation par clustering (K-Means / DBSCAN)

![Figure: roadmap-evolutions-mlops](slide16-perspectives.png)

*Notes orateur : montrer que vous savez ce qu'il manque pour une vraie mise en production. Critère de maturité.*

---

## Slide 17 — Conclusion & Q&A

**Ce que ce projet démontre**

✅ **Pipeline data science complet** : données brutes → modèle → décision business
✅ **Multi-modèles** : 4 classification + 3 régression, comparaison rigoureuse
✅ **Anti-data-leakage** : preprocessor fit train uniquement
✅ **Interprétabilité** : SHAP local + global, recommandations actionnables
✅ **Dashboard métier** orienté décideur (4 pages)
✅ **API REST** industrielle (bonus)
✅ **Rapport technique** 35 pages

**Métriques finales :**
- XGBoost : **ROC-AUC 0.820, Recall 0.838**
- RF Regressor : **R² 0.854, MAE 251 €**

**Code & rapport :** github.com/Wxssxm/Projet_dataScience

**Merci de votre attention — Questions ?**

![Figure: visuel-conclusion-+-stack-icons](slide17-conclusion.png)

*Notes orateur : finir sur les chiffres clés. Ne pas survendre — laisser le jury poser les questions.*

---

## Annexe — Index des figures à générer

| Slide | Placeholder | Description |
|---|---|---|
| 1 | `slide01-cover.png` | Page de garde EFREI + visuel data/IA |
| 2 | `slide02-financial-impact.png` | Schéma chiffré 428k€/an, 128k€ récup |
| 3 | `slide03-architecture.png` | Diagramme architecture globale |
| 4 | `slide04-eda.png` | Heatmap corrélation + pie churn 10/90 |
| 5 | `slide05-stack.png` | Pipeline visuel CSV → modèle → API/dashboard |
| 6 | `slide06-preprocessing.png` | Schéma ColumnTransformer + train/test split |
| 7 | `slide07-models.png` | 4 cases visuelles : Logistic, RF, XGBoost, MLP |
| 8 | `slide08-classification-results.png` | Courbes ROC superposées + barplot métriques |
| 9 | `slide09-regression-results.png` | Predictions vs Actual + résidus |
| 10 | `slide10-confusion-matrix.png` | Matrice de confusion XGBoost |
| 11 | `slide11-shap-global.png` | SHAP summary plot |
| 12 | `slide12-shap-local.png` | SHAP waterfall plot client |
| 13 | `slide13-actions.png` | Matrice priorisation P(churn) × valeur |
| 14 | `slide14-dashboard.png` | 4 captures écran dashboard juxtaposées |
| 15 | `slide15-api.png` | Schéma API + capture Swagger |
| 16 | `slide16-perspectives.png` | Roadmap visuel évolutions |
| 17 | `slide17-conclusion.png` | Stack icons + visuel synthèse |

**Figures déjà générées disponibles dans `reports/figures/` :**
- `roc_curves.png`, `confusion_matrix_xgboost.png`, `metrics_comparison.png`
- `shap_summary.png`, `shap_waterfall.png`
- `feature_importance_xgboost.png`, `feature_importance_rf_regressor.png`
- `precision_recall_curves.png`
- `regression_predictions_vs_actual.png`, `residuals_mlp_regressor.png`
- `regression_metrics_comparison.png`, `mlp_learning_curves_regression.png`
- `shap_summary_regression.png`

→ Pour les slides 8, 9, 10, 11, 12 : utiliser directement les figures existantes
→ Pour les slides 1-7, 13-17 : à générer avec Claude Design (schémas, mockups, visuels conceptuels)
