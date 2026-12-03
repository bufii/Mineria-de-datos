# ==============================================================================
#  05_xgboost.R  -  Gradient Boosting amb XGBoost
# ------------------------------------------------------------------------------
#  D'on surt: Tema 8 (Intro-Ensemble-Methods, General-Summary), el document
#  Tips-Bagging-Boosting (paràmetres de xgboost) i el lab Boosting.R.
#
#  El boosting fa el contrari que el bagging: ajusta arbres petits un darrere
#  l'altre i cadascun aprèn dels errors dels anteriors. Així redueix el biaix
#  (Intro-Ensemble-Methods). Té més risc de sobreajust, i per això cal anar amb
#  compte amb la taxa d'aprenentatge (eta) i el nombre d'iteracions.
#
#  Per ajustar-lo hem seguit pas a pas la diapositiva "Gradient Boosting:
#  estrategia de ajuste de hiperparámetros" (General-Summary):
#   1. Taxa d'aprenentatge inicial alta: 0.1.
#   2. Nombre òptim d'arbres (nrounds) per a aquesta taxa.
#   3. Paràmetres de l'arbre (max_depth, min_child_weight), mostreig (subsample,
#      colsample_bytree, el "Stochastic Gradient Boosting" dels Tips) i lambda.
#   4. Reduir la taxa d'aprenentatge (0.02) i tornar a buscar nrounds.
#   5. Tot amb validació creuada.
#
#  A més, com que el target és tan asimètric, hem provat diverses escales o
#  funcions objectiu: y, sqrt(y), log(y), l'objectiu gamma (com un GLM gamma amb
#  enllaç log) i la despesa per nit (y/NPERNOC ponderada per NPERNOC^2, que en
#  euros és equivalent). L'RMSE de selecció sempre es calcula en euros. Desem les
#  5 variants perquè, encara que s'assemblin, l'ensemble (07) en pot treure profit.
#  Entrada: dades_preprocessades.rds (versió numèrica one-hot).
# ==============================================================================

rm(list = ls()); invisible(gc())
local({
  a <- grep("^--file=", commandArgs(FALSE), value = TRUE)
  d <- if (length(a)) dirname(normalizePath(gsub("~+~", " ", sub("^--file=", "", a[1]), fixed = TRUE))) else
    if (requireNamespace("rstudioapi", quietly = TRUE) && rstudioapi::isAvailable())
      dirname(rstudioapi::getActiveDocumentContext()$path) else getwd()
  assign("DIR_SCRIPTS", d, envir = globalenv())
})
source(file.path(DIR_SCRIPTS, "00_funcions_comunes.R"), encoding = "UTF-8")
suppressPackageStartupMessages(library(xgboost))

D <- carregar_dades(); y <- D$y
X <- as.matrix(D$train_num); Xtest <- as.matrix(D$test_num)
Xi <- X[D$it, ]; yi <- y[D$it]; folds_i <- D$particions$folds_intern
pdf(file.path(DIR_RES, "xgboost_grafics.pdf"), width = 10, height = 6)

# Variant "taxa": es modela la despesa per nit (y / NPERNOC) amb pes NPERNOC^2, de
# manera que la pèrdua continua sent l'error quadràtic en euros: sum (y - NPERNOC*taxa)^2.
VARIANTS <- list(brut  = list(transf = "brut",  objective = "reg:squarederror", taxa = FALSE),
                 arrel = list(transf = "arrel", objective = "reg:squarederror", taxa = FALSE),
                 log   = list(transf = "log",   objective = "reg:squarederror", taxa = FALSE),
                 gamma = list(transf = "brut",  objective = "reg:gamma",        taxa = FALSE),
                 taxa  = list(transf = "brut",  objective = "reg:squarederror", taxa = TRUE))
nits <- function(Xm) Xm[, "NPERNOC"]
# La variant taxa multiplica la despesa per nit per les nits, i això és lineal
# en les nits: fora del rang de train (màxim NITS_MAX) extrapolaria sense control
# (al test hi ha viatges de 110 i 174 nits). Seguint la idea d'estimació robusta
# dels outliers (apunts 3.4), al predir limitem les nits al rang observat a train.
NITS_MAX <- max(nits(X))
cat("Nits màximes a train:", NITS_MAX, "| viatges de test per sobre:", sum(nits(Xtest) > NITS_MAX), "\n")

ajusta_xgb <- function(Xtr, ytr, params, variant, nrounds, seed = SEED) {
  v <- VARIANTS[[variant]]; set.seed(seed)
  if (v$taxa) { lab <- ytr / nits(Xtr); w <- nits(Xtr)^2 } else { lab <- TRANSF[[v$transf]]$f(ytr); w <- NULL }
  xgb.train(params = c(params, list(objective = v$objective, nthread = N_CORES)),
            data = xgb.DMatrix(Xtr, label = lab, weight = w), nrounds = nrounds, verbose = 0)
}
# Prediccions en euros (opcionalment amb només les primeres 'iter' iteracions)
prediu_xgb <- function(m, Xnou, variant, dn = xgb.DMatrix(Xnou), iter = NULL) {
  v <- VARIANTS[[variant]]
  p <- if (is.null(iter)) predict(m, dn) else predict(m, dn, iterationrange = c(1, iter))
  # La despesa per nit no pot ser negativa (regla de consistència del domini).
  if (v$taxa) pmax(p, 0) * pmin(nits(Xnou), NITS_MAX) else TRANSF[[v$transf]]$inv(p)
}

# CV en euros avaluant moltes iteracions amb un sol ajust per fold. Amb
# iterationrange podem predir amb els primers 100, 200, ... arbres del mateix
# model, i així trobem el nrounds òptim sense reentrenar (com fa xgb.cv, però
# mesurant l'error en euros i no en l'escala transformada).
cv_xgb <- function(params, variant = "brut", nmax = 800, pas = 25, seeds = SEED) {
  checks <- seq(pas, nmax, by = pas)
  P <- matrix(0, length(yi), length(checks))
  for (k in seq_along(folds_i)) {
    tr <- folds_i[[k]]; te <- setdiff(seq_along(yi), tr); dte <- xgb.DMatrix(Xi[te, ])
    for (s in seeds) {
      m <- ajusta_xgb(Xi[tr, ], yi[tr], params, variant, nmax, s)
      P[te, ] <- P[te, ] + sapply(checks, function(c)
        prediu_xgb(m, Xi[te, ], variant, dte, iter = c)) / length(seeds)
    }
  }
  r <- apply(P, 2, function(p) rmse(yi, p))
  list(rmse = min(r), nrounds = checks[which.min(r)], corba = data.frame(nrounds = checks, rmse = r))
}
graella_xgb <- function(base, graella, ...) {
  t0 <- Sys.time()
  out <- do.call(rbind, lapply(seq_len(nrow(graella)), function(i) {
    r <- cv_xgb(modifyList(base, as.list(graella[i, , drop = FALSE])), ...)
    data.frame(graella[i, , drop = FALSE], nrounds = r$nrounds, rmse = r$rmse)
  }))
  cat(sprintf("  (%d configuracions en %.0f s)\n", nrow(graella), as.numeric(difftime(Sys.time(), t0, units = "secs"))))
  out[order(out$rmse), ]
}


# PAS 1-2: eta = 0.1 i nombre d'arbres ==========================================
titol("PAS 1-2: eta = 0.1 i nombre òptim d'iteracions (paràmetres per defecte)")
params <- list(eta = 0.1, max_depth = 6, min_child_weight = 1, subsample = 0.8,
               colsample_bytree = 0.8, lambda = 1)
r1 <- cv_xgb(params, "brut", nmax = 1000)
cat(sprintf("RMSE CV = %.2f amb nrounds = %d\n", r1$rmse, r1$nrounds))
plot(r1$corba, type = "l", lwd = 2, main = "XGBoost (eta = 0.1): RMSE CV vs nrounds", ylab = "RMSE CV")

# PAS 3a: paràmetres de l'arbre ===================================================
titol("PAS 3a: max_depth x min_child_weight (eta = 0.1)")
g <- graella_xgb(params, expand.grid(max_depth = c(3, 4, 5, 6, 8), min_child_weight = c(3, 6, 10, 15, 25, 40)))
print(head(g, 10), row.names = FALSE)
params <- modifyList(params, as.list(g[1, c("max_depth", "min_child_weight")]))

# PAS 3b: mostreig de files i columnes (stochastic gradient boosting) ==============
titol("PAS 3b: subsample x colsample_bytree (eta = 0.1)")
g2 <- graella_xgb(params, expand.grid(subsample = c(0.6, 0.8, 1), colsample_bytree = c(0.3, 0.5, 0.7, 0.9)))
print(head(g2, 8), row.names = FALSE)
params <- modifyList(params, as.list(g2[1, c("subsample", "colsample_bytree")]))

# PAS 3c: regularització L2 (lambda) ===============================================
titol("PAS 3c: regularització lambda (eta = 0.1)")
g3 <- graella_xgb(params, data.frame(lambda = c(0.1, 1, 5, 20)))
print(g3, row.names = FALSE)
params <- modifyList(params, list(lambda = g3$lambda[1]))

# PAS 3d: paràmetres propis de la variant "taxa" ===================================
# Amb pesos NPERNOC^2 la suma de pesos (hessiana) per node és molt més gran:
# min_child_weight i la profunditat s'han de tornar a ajustar per a aquesta variant.
titol("PAS 3d: max_depth x min_child_weight per a la variant 'taxa' (eta = 0.1)")
g_taxa <- graella_xgb(modifyList(params, list(subsample = 0.8, colsample_bytree = 0.5)),
                      expand.grid(max_depth = c(2, 3, 4), min_child_weight = c(300, 1500, 4000, 10000)),
                      variant = "taxa", nmax = 1500, pas = 50)
print(head(g_taxa, 6), row.names = FALSE)
params_var <- setNames(rep(list(params), length(VARIANTS)), names(VARIANTS))
params_var$taxa <- modifyList(params, c(list(subsample = 0.8, colsample_bytree = 0.5),
                                        as.list(g_taxa[1, c("max_depth", "min_child_weight")])))

# PAS 4: reduir la taxa d'aprenentatge i escala del target ========================
titol("PAS 4: eta = 0.02, nombre d'iteracions per a cada escala del target / objectiu")
params_var <- lapply(params_var, modifyList, list(eta = 0.02))
params <- params_var$brut
cat("Hiperparàmetres de l'arbre (variants brut/arrel/log/gamma):\n"); str(params)
r4 <- lapply(names(VARIANTS), function(vn)   # la variant taxa (arbres poc profunds) necessita més iteracions
  cv_xgb(params_var[[vn]], vn, nmax = ifelse(vn == "taxa", 10000, 5000), pas = 100))
names(r4) <- names(VARIANTS)
tv <- data.frame(variant = names(r4), nrounds = sapply(r4, `[[`, "nrounds"), rmse_cv = sapply(r4, `[[`, "rmse"))
print(tv, row.names = FALSE)
plot(NA, xlim = c(0, 5000), ylim = c(min(tv$rmse_cv) - 2, min(tv$rmse_cv) + 40), xlab = "nrounds",
     ylab = "RMSE CV (euros)", main = "XGBoost (eta = 0.02): RMSE CV vs nrounds per variant")
for (j in seq_along(r4)) lines(r4[[j]]$corba, col = j, lwd = 2)
legend("topright", names(r4), col = seq_along(r4), lwd = 2)


# PAS 5: AVALUACIÓ FINAL (mitjana de 3 llavors per reduir variància) ============
# Amb subsample/colsample cada execució dona un model una mica diferent. Fem la
# mitjana de 3 llavors: és la mateixa idea del bagging (fer la mitjana redueix
# la variància) aplicada al boosting.
titol("PAS 5: AVALUACIÓ FINAL DE TOTES LES VARIANTS (3 llavors per model)")
LLAVORS <- SEED + 0:2
resultats <- list()
for (vn in names(VARIANTS)) {
  nr <- tv$nrounds[tv$variant == vn]
  pv <- params_var[[vn]]
  ajusta <- function(Xtr, ytr) lapply(LLAVORS, function(s) ajusta_xgb(Xtr, ytr, pv, vn, nr, s))
  prediu <- function(ms, Xnou) { dn <- xgb.DMatrix(Xnou)
    rowMeans(sapply(ms, function(m) prediu_xgb(m, Xnou, vn, dn))) }
  resultats[[vn]] <- avaluacio_final(paste0("xgb_", vn), ajusta, prediu, X, Xtest, D,
                                     params = c(pv, list(variant = vn, nrounds = nr)),
                                     taula_tuning = list(pas3a = g, pas3b = g2, pas3c = g3, pas3d_taxa = g_taxa, pas4 = tv),
                                     rmse_cv_intern = tv$rmse_cv[tv$variant == vn])
}

# Importància de variables (variant amb millor OOF)
millor <- names(resultats)[which.min(sapply(resultats, `[[`, "rmse_oof"))]
m_imp <- ajusta_xgb(X, y, params_var[[millor]], millor, tv$nrounds[tv$variant == millor])
imp <- xgb.importance(model = m_imp)
cat("\nImportància (Gain) - variant", millor, "- top 20:\n"); print(head(imp[, c("Feature", "Gain")], 20))
par(mar = c(4, 14, 3, 1))
barplot(rev(head(imp$Gain, 25)), names.arg = rev(head(imp$Feature, 25)), horiz = TRUE, las = 1,
        cex.names = .6, col = "skyblue", main = paste("XGBoost", millor, ": importància (Gain)"))
par(mar = c(5, 4, 4, 2) + .1)
grafic_obs_pred(y[D$ho], resultats[[millor]]$pred_holdout, paste("XGBoost", millor, "- test intern"))
invisible(dev.off())
