# Predicció de la despesa turística (`GASTOFI_TOTAL`)

**Mètodes Estadístics per a la Mineria de Dades** (UPC–UB), curs 2025-2026
**Grup 5** · **Integrants:** Martí Casals Anglada, Ernest Juncosa Padrós, David Fornons Mateu, Daniela Mary Pertegás Herrera i Joel Filella Santamaría

Competició de Kaggle de regressió: predir la despesa total d'un viatge (en euros)
a partir de les característiques del viatge i del viatger. La mètrica és l'**RMSE**.

---

## Resultats

| Model | Script | RMSE test intern | RMSE OOF (10-fold) |
|---|---|---:|---:|
| **Ensemble final (NNLS + regla de duplicats)** | `07_ensemble.R` | **146,7** | **157,6** |
| GBM | `06_gbm.R` | 152,0 | 163,0 |
| XGBoost ($\sqrt{y}$) | `05_xgboost.R` | 150,6 | 163,4 |
| XGBoost ($\log y$) | `05_xgboost.R` | 156,8 | 164,4 |
| XGBoost (objectiu gamma) | `05_xgboost.R` | 152,6 | 164,6 |
| XGBoost ($y$) | `05_xgboost.R` | 154,4 | 165,2 |
| Random Forest | `04_random_forest.R` | 161,6 | 177,7 |
| XGBoost (despesa per nit) | `05_xgboost.R` | 166,3 | 180,6 |
| Bagging | `04_random_forest.R` | 167,7 | 186,6 |
| KNN ponderat | `02_knn.R` | 205,4 | 221,1 |
| Arbre de decisió (CART) | `03_cart.R` | 211,4 | 230,2 |

- **Test intern:** el 20% del train que reservem i que el model no veu mai.
- **OOF:** validació creuada 10-fold sobre tot el train (cada viatge el prediu
  un model que no l'ha vist). És la nostra estimació principal de l'error.
- **Leaderboard públic de Kaggle:** ensemble 187,58 · GBM 184,65. Kaggle el calcula amb
  ~50% del test (uns 755 viatges); la classificació final usa l'altre 50%. Amb aquesta mida,
  l'interval del 95% esperat és aproximadament 124–205, així que els valors hi caben.
  Està explicat a la secció 7 de l'informe.

La taula completa (amb el train intern, la CV interna i el $R^2$) la genera
l'script 07 a `Dades i explicacions/resultats_models/resum_models.csv`.

---

## Estructura del repositori

```
.
├── README.md
├── Scripts/                       # tot el codi, en ordre d'execució
│   ├── executar_tot.R             # executa del 01 al 08 en ordre
│   ├── 00_funcions_comunes.R      # funcions compartides i protocol de validació
│   ├── 01_preprocessing.R         # EDA, neteja, missings, outliers, FE, particions
│   ├── 02_knn.R                   # KNN (bàsic del lab + KNN ponderat)
│   ├── 03_cart.R                  # arbre de decisió (rpart, poda per cp)
│   ├── 04_random_forest.R         # bagging i Random Forest (ranger)
│   ├── 05_xgboost.R               # XGBoost (5 variants del target)
│   ├── 06_gbm.R                   # GBM (paquet gbm)
│   ├── 07_ensemble.R              # comparació de models i MODEL GUANYADOR
│   └── 08_figures_informe.R       # figures i taules de l'informe LaTeX
└── Dades i explicacions/
    ├── train.csv, test.csv        # dades de Kaggle (originals)
    ├── dades_preprocessades.rds   # sortida de 01 (entrada de 02-08)
    ├── train_preprocessat.csv, test_preprocessat.csv
    ├── metadata_preprocessat.csv  # metadades de la base de dades final
    ├── informe_preprocessing.pdf  # gràfics del preprocessament
    ├── explicacions/              # documents per entendre el projecte
    │   ├── teoria_models.pdf      # teoria dels models, paràmetres i folds
    │   ├── millores_possibles.pdf # millores provades i com fer-les
    │   ├── organitzacio_github.txt
    │   └── enunciat/              # instruccions de la defensa i descripció de Kaggle
    ├── resultats_models/          # .rds i gràfics de cada model + resum_models.csv
    ├── submissions/               # un CSV per model + submission_final.csv
    ├── informe_models/            # informe LaTeX (.tex, .pdf, figures/, taules/)
    └── presentacio/               # presentació de la defensa (HTML)
```

---

## Com reproduir-ho

**Requisits:** R ≥ 4.5 i aquests paquets (versions utilitzades a l'informe):

```r
install.packages(c("DataExplorer", "naniar", "VIM", "mice", "EnvStats", "Rlof",
                   "caret", "vcd", "corrplot", "e1071", "fastDummies", "ranger",
                   "rpart", "rpart.plot", "xgboost", "gbm", "nnls", "rstudioapi"))
```

Els scripts estan fets per a **xgboost 3.x**, que canvia alguns arguments
respecte de la 1.x.

**Execució:** des de la carpeta `Scripts`, o tot de cop:

```bash
cd Scripts
Rscript executar_tot.R
```

o un per un, en ordre (01 → 08). Cada script llegeix el que ha deixat l'anterior.

| Script | Temps aproximat* |
|---|---|
| 01_preprocessing.R | 1,5 min |
| 02_knn.R, 03_cart.R | 1 min cadascun |
| 04_random_forest.R | 4 min |
| 05_xgboost.R | 25 min |
| 06_gbm.R | 20 min |
| 07_ensemble.R, 08_figures_informe.R | segons |

\* Portàtil de 12 nuclis. Totes les llavors estan fixades (`SEED = 123`), així
que els resultats es reprodueixen exactament.

**Informe:** després del 08, compilar
`Dades i explicacions/informe_models/informe_models.tex` amb `pdflatex` (o pujar
la carpeta `informe_models/` a Overleaf).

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
4. **Model guanyador** (`07`): combinació dels models amb pesos no negatius
   (NNLS, el metamodel del SuperLearner), avaluada amb CV niada, més una regla
   de duplicats exactes (1-NN a distància 0).

**Sense fuites de dades:** només es fan servir `train.csv` i `test.csv`. Tot el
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
