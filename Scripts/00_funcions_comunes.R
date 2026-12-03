# ==============================================================================
#  00_funcions_comunes.R
# ------------------------------------------------------------------------------
#  Funcions que fan servir tots els scripts de models (02_knn.R ... 08).
#  No s'executa sol: cada script el carrega amb source() al principi.
#
#  Per què un fitxer comú? Volíem que tots els models s'avaluessin exactament
#  igual, i així no repetim codi. El protocol de validació (Tema 3; apunts,
#  seccions 2.2 i 2.5) és sempre aquest:
#    1. Triar hiperparàmetres amb 10-fold CV sobre el TRAIN INTERN (80%). Els
#       folds es fixen a 01_preprocessing.R, així tots els models fan servir els
#       mateixos.
#    2. Mirar si hi ha overfitting: entrenem amb el train intern i comparem
#       l'RMSE al train intern amb el del TEST INTERN (20% que el model no veu).
#    3. Prediccions fora de fold (OOF) amb 10-fold sobre TOT el train: cada viatge
#       el prediu un model que no l'ha vist. És la nostra millor estimació de
#       l'RMSE i el que fem servir per combinar models a 07_ensemble.R.
#    4. Model final amb tot el train -> prediccions del test per a Kaggle.
#  Totes les particions són per grups: els viatges idèntics de train van sempre
#  al mateix costat (vegeu 01, secció 10), perquè la validació sigui independent.
#  L'RMSE el calculem sempre a mà i en euros, encara que el model treballi amb
#  log(y) o sqrt(y), perquè és la mètrica de la competició.
# ==============================================================================

suppressPackageStartupMessages(library(parallel))

## Rutes ------------------------------------------------------------------------
if (!exists("DIR_SCRIPTS")) DIR_SCRIPTS <- getwd()
DIR_DADES <- file.path(dirname(DIR_SCRIPTS), "Dades i explicacions")
DIR_RES   <- file.path(DIR_DADES, "resultats_models")   # resultats (.rds) i gràfics (.pdf)
DIR_SUB   <- file.path(DIR_DADES, "submissions")        # fitxers per pujar a Kaggle
for (d in c(DIR_RES, DIR_SUB)) dir.create(d, showWarnings = FALSE, recursive = TRUE)

SEED    <- 123
N_CORES <- max(1L, parallel::detectCores() - 2L)

titol <- function(txt) cat("\n", strrep("=", 78), "\n ", txt, "\n", strrep("=", 78), "\n", sep = "")

## Dades ------------------------------------------------------------------------
carregar_dades <- function() {
  f <- file.path(DIR_DADES, "dades_preprocessades.rds")
  if (!file.exists(f)) stop("Cal executar primer 01_preprocessing.R")
  D <- readRDS(f)
  D$n  <- length(D$y)
  D$it <- D$particions$idx_train_intern               # train intern (80%)
  D$ho <- setdiff(seq_len(D$n), D$it)                 # test intern / hold-out (20%)
  D$vars_x <- setdiff(names(D$train), "GASTOFI_TOTAL")
  D
}

## Mètriques (calculades a mà) ----------------------------------------------------
# RMSE = sqrt( mitjana dels errors al quadrat ). Apunts, mètode 2.8: penalitza
# molt els errors grans i té les mateixes unitats que y (euros).
rmse <- function(obs, pred) sqrt(mean((obs - pred)^2))

# KPIs de regressió: funció 'accuracy' dels laboratoris (CART-Regr.R i RF.R)
accuracy <- function(pred, obs, tol = sqrt(.Machine$double.eps)) {
  err  <- obs - pred
  perr <- 100 * err / pmax(obs, tol)
  c(me = mean(err), rmse = sqrt(mean(err^2)), mae = mean(abs(err)),
    mpe = mean(perr), mape = mean(abs(perr)),
    r.squared = 1 - sum(err^2) / sum((obs - mean(obs))^2))
}

## Transformacions del target (hiperparàmetre, Tema 2: transformació log) -------
# Com que el target és molt asimètric, provem d'entrenar els models amb y, sqrt(y)
# i log(y), i deixem que la CV decideixi. El model aprèn f(y) i la predicció es
# torna a euros amb inv() abans de calcular l'RMSE.
TRANSF <- list(
  brut  = list(f = function(y) y, inv = function(z) z),
  arrel = list(f = sqrt,          inv = function(z) pmax(z, 0)^2),
  log   = list(f = log,           inv = exp))

## Validació creuada genèrica -------------------------------------------------------
# K-fold CV fet a mà (apunts, mètode 2.2): per a cada fold entrenem amb els
# altres k-1 i predim el que queda fora. Al final cada fila té una predicció
# "fora de fold".
# folds: llista d'índexs d'ENTRENAMENT (format caret, returnTrain = TRUE).
# ajusta(Xtr, ytr) -> model ; prediu(model, Xnou) -> vector de prediccions (euros)
prediccions_oof <- function(ajusta, prediu, X, y, folds, paral = FALSE) {
  n <- length(y)
  una <- function(k) {
    tr <- folds[[k]]; te <- setdiff(seq_len(n), tr)
    m <- ajusta(X[tr, , drop = FALSE], y[tr])
    list(te = te, p = prediu(m, X[te, , drop = FALSE]))
  }
  res <- if (paral) parallel::mclapply(seq_along(folds), una, mc.cores = min(N_CORES, length(folds)))
         else lapply(seq_along(folds), una)
  p <- rep(NA_real_, n)
  for (r in res) { if (inherits(r, "try-error")) stop(r); p[r$te] <- r$p }
  stopifnot(!anyNA(p))
  p
}

## Avaluació final estàndard (passos 2, 3 i 4 del protocol) -----------------------
# Un cop cada script ha triat els seus hiperparàmetres, crida aquesta funció. Fa
# la comparació train intern / test intern, les OOF i el model final, i ho desa
# tot (resultats en .rds i submission en .csv).
avaluacio_final <- function(nom, ajusta, prediu, X, Xtest, D, params, taula_tuning = NULL,
                            rmse_cv_intern = NA_real_, paral = FALSE, extra = list()) {
  t0 <- Sys.time(); y <- D$y
  cat("\n[", nom, "] Verificació train intern vs test intern...\n", sep = "")
  m_int <- ajusta(X[D$it, , drop = FALSE], y[D$it])
  p_tr  <- prediu(m_int, X[D$it, , drop = FALSE])
  p_ho  <- prediu(m_int, X[D$ho, , drop = FALSE])
  cat("[", nom, "] Prediccions OOF 10-fold sobre tot el train...\n", sep = "")
  oof <- prediccions_oof(ajusta, prediu, X, y, D$particions$folds_complet, paral)
  cat("[", nom, "] Model final amb tot el train -> test...\n", sep = "")
  m_fin  <- ajusta(X, y)
  p_test <- prediu(m_fin, Xtest)
  stopifnot(length(p_test) == length(D$id_test), !anyNA(p_test))

  res <- list(nom = nom, params = params, taula_tuning = taula_tuning,
              rmse_cv_intern = rmse_cv_intern,
              rmse_train_intern = rmse(y[D$it], p_tr),
              rmse_holdout = rmse(y[D$ho], p_ho), kpis_holdout = accuracy(p_ho, y[D$ho]),
              pred_holdout = p_ho,
              oof = oof, rmse_oof = rmse(y, oof), kpis_oof = accuracy(oof, y),
              rmse_oof_folds = sapply(D$particions$folds_complet, function(tr) {
                te <- setdiff(seq_len(D$n), tr); rmse(y[te], oof[te]) }),
              pred_test = p_test, extra = extra,
              temps_s = as.numeric(difftime(Sys.time(), t0, units = "secs")))
  saveRDS(res, file.path(DIR_RES, paste0(nom, ".rds")))
  escriure_submission(D$id_test, p_test, paste0("sub_", nom, ".csv"))
  resum_model(res)
  invisible(res)
}

resum_model <- function(res) {
  cat(sprintf(paste0("\n  >> %-16s RMSE CV intern: %7.2f | train intern: %7.2f | test intern: %7.2f",
                     " | OOF 10-fold: %7.2f (sd folds %.1f)\n"),
              res$nom, res$rmse_cv_intern, res$rmse_train_intern, res$rmse_holdout,
              res$rmse_oof, sd(res$rmse_oof_folds)))
  cat("     KPIs test intern:\n"); print(round(res$kpis_holdout, 3))
}

## Submission Kaggle ---------------------------------------------------------------
escriure_submission <- function(id, pred, fitxer) {
  stopifnot(length(id) == length(pred), !anyNA(pred))
  sub <- data.frame(ID = id, GASTOFI_TOTAL = round(pmax(pred, 0), 2))
  write.csv(sub, file.path(DIR_SUB, fitxer), row.names = FALSE, quote = FALSE)
  cat("  Submission desada:", fitxer, "\n")
}

## Gràfics comuns -----------------------------------------------------------------
grafic_obs_pred <- function(obs, pred, titol_g) {
  lim <- range(c(obs, pred))
  plot(pred, obs, pch = 16, cex = .4, col = rgb(0, 0, 1, .3), xlim = lim, ylim = lim,
       xlab = "Predicció (euros)", ylab = "Observat (euros)", main = titol_g)
  abline(0, 1, col = "red", lwd = 2)
  plot(pred, obs - pred, pch = 16, cex = .4, col = rgb(0, 0, 1, .3),
       xlab = "Predicció (euros)", ylab = "Residu", main = paste("Residus -", titol_g))
  abline(h = 0, col = "red", lwd = 2)
}
