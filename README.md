# Predicció de la despesa turística (`GASTOFI_TOTAL`)

**Mètodes Estadístics per a la Mineria de Dades** (UPC–UB), curs 2025-2026
**Grup 5** · **Integrants:** Martí Casals Anglada, Ernest Juncosa Padrós, David Fornons Mateu, Daniela Mary Pertegás Herrera i Joel Filella Santamaría

Competició de Kaggle de regressió: predir la despesa total d'un viatge (en euros)
a partir de les característiques del viatge i del viatger. La mètrica és l'**RMSE**.

---

## ⭐ El més important (per als professors)

| Què | On |
|---|---|
| 🏆 **Model final** | [`Scripts/12_filtre_extrems.R`](Scripts/12_filtre_extrems.R) (aplica el filtre sobre el boosting de [`11_boosting_superlearner.R`](Scripts/11_boosting_superlearner.R)) |
| 📤 **Submission final** | [`submissions/submission_filtre_extrems.csv`](Dades%20i%20explicacions/submissions/submission_filtre_extrems.csv) · públic **154,82** |
| 🎤 **Presentació de la defensa** | [`presentacio/presentacio_defensa.html`](Dades%20i%20explicacions/presentacio/presentacio_defensa.html) (s'obre amb el navegador; tecla **G** = guió, **I** = índex) |
| 📄 **Informe complet** | [`informe_models/informe_models.pdf`](Dades%20i%20explicacions/informe_models/informe_models.pdf) |
| 📊 **Taula de tots els models** | [`resultats_models/resum_models.csv`](Dades%20i%20explicacions/resultats_models/resum_models.csv) |
| ▶️ **Executar-ho tot** | `cd Scripts && Rscript executar_tot.R` (scripts 01 → 14, en ordre) |

---

## Resultats

**Model final:** SuperLearner de boosting amb un filtre per als viatges extrems (`12_filtre_extrems.R`).
Leaderboard públic de Kaggle: **154,82**.

| Model | Script | Mitjana RMSE | Variància | RMSE CV | Públic |
|---|---|---:|---:|---:|---:|
| **Boosting + filtre (model final)** | `12_filtre_extrems.R` | 153,7 | 661 | 155,6 | **154,82** |
| **Boosting + SVR (alternativa per mesures internes)** | `11_boosting_superlearner.R` | **150,7** | 574 | **152,3** | 182,43 |
| SuperLearner | `09_superlearner.R` | 152,9 | 513 | 154,2 | 184,84 |
| Ensemble NNLS | `07_ensemble.R` | 154,5 | 616 | 156,0 | 187,58 * |
| XGBoost | `05_xgboost.R` | 158,3 | 632 | 159,9 | – |
| GBM | `06_gbm.R` | 161,5 | 627 | 162,9 | 184,65 * |
| Random Forest | `04_random_forest.R` | 176,1 | 860 | 178,0 | – |
| Bagging | `04_random_forest.R` | 185,6 | 898 | 187,3 | – |
| KNN ponderat | `02_knn.R` | 216,6 | 1.267 | 219,2 | – |
| Arbre de decisió (CART) | `03_cart.R` | 230,7 | 753 | 231,7 | – |

\* Puntuació d'una versió anterior del mateix script.

- **Mitjana i variància:** de l'RMSE en 10 grups de viatges, amb prediccions fora de fold (`13_resum_final.R`).
- **El filtre** té un factor real: els 19 viatges de train amb aquest perfil són tots outliers (|z| > 3), i al
  conjunt només ho és el 2%. La idea va sortir de mirar on discrepen més els models (`14_desacord_models.R`). La CV
  empitjora una mica, i per això presentem també el model sense filtre (el que triaríem per a viatges nous).

La taula completa (amb el train intern, la CV interna i el $R^2$) la genera
l'script 07 a `Dades i explicacions/resultats_models/resum_models.csv`.

---

## Estructura del repositori

```
.
├── README.md
├── Scripts/                       # tot el codi, en ordre d'execució
│   ├── executar_tot.R             # executa del 01 al 14 en ordre
│   ├── 00_funcions_comunes.R      # funcions compartides i protocol de validació
│   ├── 01_preprocessing.R         # EDA, neteja, missings, outliers, FE, particions
│   ├── 02_knn.R                   # KNN (bàsic del lab + KNN ponderat)
│   ├── 03_cart.R                  # arbre de decisió (rpart, poda per cp)
│   ├── 04_random_forest.R         # bagging i Random Forest (ranger)
│   ├── 05_xgboost.R               # XGBoost (5 variants del target)
│   ├── 06_gbm.R                   # GBM (paquet gbm)
│   ├── 07_ensemble.R              # comparació de models i primer ensemble
│   ├── 08_figures_informe.R       # figures i taules de l'informe LaTeX
│   ├── 09_superlearner.R          # SuperLearner amb famílies diferents
│   ├── 10_mescla_final.R          # mitjana de 07 i 09
│   ├── 11_boosting_superlearner.R # boosting optimitzat + SVR (alternativa)
│   ├── 12_filtre_extrems.R        # MODEL FINAL: 11 + filtre de viatges extrems
│   ├── 13_resum_final.R           # mitjana i variància de l'RMSE de cada model
│   └── 14_desacord_models.R       # on discrepen els models: d'on surt el filtre
└── Dades i explicacions/
    ├── train.csv, test.csv        # dades de Kaggle (originals)
    ├── dades_preprocessades.rds   # sortida de 01 (entrada de 02-08)
    ├── train_preprocessat.csv, test_preprocessat.csv
    ├── metadata_preprocessat.csv  # metadades de la base de dades final
    ├── informe_preprocessing.pdf  # gràfics del preprocessament (EDA, missings, outliers)
    ├── explicacions/              # documents per entendre el projecte
    │   ├── teoria_models.pdf      # teoria dels models, paràmetres i folds
    │   ├── millores_possibles.pdf # millores provades i com fer-les
    │   └── enunciat/              # instruccions de la defensa i descripció de Kaggle
    ├── resultats_models/          # .rds i *_grafics.pdf de cada model + resum_models.csv
    ├── submissions/               # sub_<model>.csv: un per model base
    │                              # submission_<model>.csv: models combinats
    │                              # ⭐ FINAL: submission_filtre_extrems.csv
    ├── informe_models/            # ⭐ informe LaTeX (.tex, .pdf, figures/, taules/)
    └── presentacio/               # ⭐ presentacio_defensa.html
```

---

## Com reproduir-ho

**Requisits:** R ≥ 4.5 i aquests paquets (versions utilitzades a l'informe):

```r
install.packages(c("DataExplorer", "naniar", "VIM", "mice", "EnvStats", "Rlof",
                   "caret", "vcd", "corrplot", "e1071", "fastDummies", "ranger",
                   "rpart", "rpart.plot", "xgboost", "gbm", "nnls", "kernlab",
                   "glmnet", "rstudioapi"))
```

Els scripts estan fets per a **xgboost 3.x**, que canvia alguns arguments
respecte de la 1.x.

**Execució:** des de la carpeta `Scripts`, o tot de cop:

```bash
cd Scripts
Rscript executar_tot.R
```

o un per un, en ordre (01 → 14). Cada script llegeix el que ha deixat l'anterior.

| Script | Temps aproximat* |
|---|---|
| 01_preprocessing.R | 1,5 min |
| 02_knn.R, 03_cart.R | 1 min cadascun |
| 04_random_forest.R | 4 min |
| 05_xgboost.R | 25 min |
| 06_gbm.R | 20 min |
| 07_ensemble.R, 08_figures_informe.R | segons |
| 09_superlearner.R | 16 min |
| 11_boosting_superlearner.R, 12_filtre_extrems.R | 1–2 min cadascun |
| 10_mescla_final.R, 13_resum_final.R, 14_desacord_models.R | segons |

\* Portàtil de 12 nuclis. Totes les llavors estan fixades (`SEED = 123`), així
que els resultats es reprodueixen exactament.

**Informe:** després del 08, compilar
`Dades i explicacions/informe_models/informe_models.tex` amb `pdflatex`. Els gràfics
de cada model es llegeixen directament de `resultats_models/` (per a Overleaf, cal
pujar tota la carpeta `Dades i explicacions/`).

---

## Metodologia

Hem seguit el cicle **CRISP-DM** i només hem fet servir mètodes vistos a
l'assignatura.

1. **Preprocessament** (`01`)
   - La majoria de missings són **estructurals** (preguntes del qüestionari que
     no s'apliquen: estrelles si no és hotel, low cost si no és avió...). Es
     codifiquen com a `"No aplica"`, sense imputar-los.
   - Missings genuïns: el test de Little rebutja MCAR i el mecanisme és MAR.
     S'imputen amb **MICE** (model ajustat només amb train) i es guarda un
     indicador de missing.
   - Tipografies corregides. Els duplicats es mantenen: són viatges repetits
     reals.
   - Outliers detectats (IQR, Hampel, Rosner, Mahalanobis, LOF) i conservats,
     perquè són despeses plausibles.
   - Enginyeria de variables: agregats, indicadors, ordinals i agrupació de
     categories rares.
2. **Validació** (`00`, `01`): hold-out 80/20 (test intern) i 10-fold CV.
   Tots els models fan servir les mateixes particions.
3. **Models** (`02`–`06`): KNN, CART, Bagging, Random Forest, XGBoost i GBM.
   Els hiperparàmetres es trien per CV i l'RMSE sempre es mesura en euros.
4. **Models combinats** (`07`, `09`–`11`): SuperLearners amb pesos no negatius (NNLS),
   avaluats amb CV niada, més una regla de viatges bessons.
5. **Model final** (`12`): el boosting de `11`, i un GBM en log per als viatges a Amèrica en
   avió, de 14 nits o més i amb allotjament de pagament. El perfil surt de mirar on discrepen
   més els models (`14`).

**Sense fuites de dades:** els models s'entrenen només amb `train.csv`. L'única
decisió presa mirant el test és el perfil del filtre de `12`, explicada a dalt. Tot el
que s'aprèn de les dades (imputació, categories, escalat, pesos de l'ensemble)
s'estima només amb train.

Explicació completa, amb gràfics i referències a la teoria de classe:
[`Dades i explicacions/informe_models/informe_models.pdf`](Dades%20i%20explicacions/informe_models/informe_models.pdf)

Teoria dels models (què fan, com es calculen, paràmetres i folds) i millores possibles:
[`teoria_models.pdf`](Dades%20i%20explicacions/explicacions/teoria_models.pdf) ·
[`millores_possibles.pdf`](Dades%20i%20explicacions/explicacions/millores_possibles.pdf)

Presentació de la defensa (HTML interactiu, versió clara i fosca; s'obre amb el navegador):
[`Dades i explicacions/presentacio/presentacio_defensa.html`](Dades%20i%20explicacions/presentacio/presentacio_defensa.html)

---

## Declaració d'ús de la IA

Hem emprat un assistent d'IA generativa (Claude, d'Anthropic) únicament com a eina de suport tècnic per adaptar els scripts de classe al nostre problema, organitzar i gestionar el repositori de GitHub, depurar codi en R, generar figures i ajudar en la revisió i redacció del nostre informe i de l'HTML de la presentació. Tots els resultats es poden reproduir executant `Scripts/executar_tot.R.`
