# ==============================================================================
#  07_ensemble.R  -  Comparació de models, RMSE "a mà" i model combinat
# ------------------------------------------------------------------------------
#  Aquest és l'script del model final (el nostre "Frankenstein").
#
#  1. Llegim les prediccions fora de fold (OOF) de tots els models (02-06) i en
#     calculem l'RMSE a mà contra el target original de train.csv. Així surt la
#     taula resum de tots els models que demanen a la Secció 5 de la defensa.
#  2. Combinem els models. La idea surt del Tema 8 (Intro-Ensemble-Methods: un
#     ensemble "combina múltiples modelos en uno nuevo" per equilibrar biaix i
#     variància) i dels enllaços de SuperLearner del document
#     Tips-Bagging-Boosting. Provem:
#       - el millor model sol i la mitjana dels tres millors;
#       - pesos no negatius amb NNLS (el metamodel que fa servir el SuperLearner);
#       - stacking amb una regressió lineal (Tema 1, mètode 1.6).
#     Perquè no ens enganyem, cada combinació s'avalua amb validació creuada
#     NIADA: els pesos s'estimen sense el fold que després avaluem.
#  3. Dues regles finals, també validades:
#       - duplicats exactes: si un viatge de test és idèntic (dades sense preprocessar) a
#         un o més de train, li posem la mitjana del seu target. És un KNN amb
#         k = 1 i distància 0. A 01 vam veure que els duplicats de train tenen
#         sempre el mateix target. Com que els folds són per grups, la regla es
#         valida deixant-ne un fora dins de cada grup de bessons;
#       - límit inferior: cap predicció per sota de la despesa mínima de train.
#  4. Escrivim la submission final.
#  Com a tots els scripts, només es fan servir train.csv i test.csv.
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
suppressPackageStartupMessages(library(nnls))

D <- carregar_dades(); n <- D$n
folds <- D$particions$folds_complet
pdf(file.path(DIR_RES, "ensemble_grafics.pdf"), width = 10, height = 6)


# 1. RMSE A MÀ AMB LES DADES SENSE PREPROCESSAR ===============================
titol("1. RMSE CALCULAT A MÀ AMB EL TARGET ORIGINAL (train.csv)")
tr0 <- read.csv(file.path(DIR_DADES, "train.csv"), stringsAsFactors = FALSE, fileEncoding = "UTF-8")
te0 <- read.csv(file.path(DIR_DADES, "test.csv"),  stringsAsFactors = FALSE, fileEncoding = "UTF-8")
stopifnot(identical(tr0$ID, D$id_train), identical(te0$ID, D$id_test))
y <- tr0$GASTOFI_TOTAL

fitxers <- setdiff(list.files(DIR_RES, pattern = "[.]rds$"), "ensemble.rds")
M <- lapply(file.path(DIR_RES, fitxers), readRDS)
names(M) <- sapply(M, `[[`, "nom")
rmse_ma <- function(obs, pred) sqrt(sum((obs - pred)^2) / length(obs))   # definició de la competició
resum <- do.call(rbind, lapply(M, function(m) data.frame(
  model = m$nom,
  rmse_cv_intern = m$rmse_cv_intern,
  rmse_train_intern = m$rmse_train_intern,
  rmse_test_intern = m$rmse_holdout,
  rmse_oof = rmse_ma(y, m$oof),
  sd_folds = sd(m$rmse_oof_folds),
  mae_oof = mean(abs(y - m$oof)),
  r2_oof = 1 - sum((y - m$oof)^2) / sum((y - mean(y))^2))))
resum <- resum[order(resum$rmse_oof), ]; rownames(resum) <- NULL
options(width = 160)
print(data.frame(model = resum$model, round(resum[, -1], 2)), row.names = FALSE)
write.csv(resum, file.path(DIR_RES, "resum_models.csv"), row.names = FALSE)

O  <- sapply(M, `[[`, "oof")            # prediccions OOF (n x models)
Tt <- sapply(M, `[[`, "pred_test")      # prediccions test (1509 x models)
H  <- sapply(M, `[[`, "pred_holdout")   # prediccions test intern (models entrenats amb train intern)
O <- O[, resum$model]; Tt <- Tt[, resum$model]; H <- H[, resum$model]
# Regla de consistència abans de combinar: cap model pot proposar una despesa
# per sota de la mínima observada a train (una despesa negativa no té sentit).
# Comprovat amb CV: no canvia l'RMSE, però evita valors absurds al test.
y_min <- min(y)
cat(sprintf("Prediccions per sota del mínim de train (%.2f): OOF %d | test %d -> es retallen\n",
            y_min, sum(O < y_min), sum(Tt < y_min)))
O <- pmax(O, y_min); Tt <- pmax(Tt, y_min); H <- pmax(H, y_min)
cat("\nCorrelació entre prediccions OOF:\n"); print(round(cor(O), 3))


# 2. COMBINACIÓ DE MODELS (validació creuada niada) ===========================
titol("2. COMBINACIÓ DE MODELS (CV niada sobre les prediccions OOF)")
# Cada "combinador" rep les prediccions OOF (una columna per model) i el target,
# i retorna un intercept b0 i uns pesos w. La predicció combinada és b0 + P %*% w.
combinadors <- list(
  millor_individual = function(Otr, ytr) { w <- rep(0, ncol(Otr))
    w[which.min(apply(Otr, 2, function(p) rmse(ytr, p)))] <- 1; list(b0 = 0, w = w) },
  mitjana_top3 = function(Otr, ytr) { w <- rep(0, ncol(Otr))
    w[order(apply(Otr, 2, function(p) rmse(ytr, p)))[1:3]] <- 1 / 3; list(b0 = 0, w = w) },
  nnls_suma1 = function(Otr, ytr) { w <- nnls::nnls(Otr, ytr)$x; list(b0 = 0, w = w / sum(w)) },
  nnls = function(Otr, ytr) list(b0 = 0, w = nnls::nnls(Otr, ytr)$x),
  regressio_lineal = function(Otr, ytr) { b <- lm.fit(cbind(1, Otr), ytr)$coefficients
    b[is.na(b)] <- 0; list(b0 = b[1], w = b[-1]) })
aplica_comb <- function(cmb, P) as.vector(cmb$b0 + P %*% cmb$w)
cv_niada <- function(fun, P = O) {
  p <- numeric(n)
  for (k in seq_along(folds)) { tr <- folds[[k]]; te <- setdiff(seq_len(n), tr)
    p[te] <- aplica_comb(fun(P[tr, , drop = FALSE], y[tr]), P[te, , drop = FALSE]) }
  p
}
pred_comb <- lapply(combinadors, cv_niada)
tc <- data.frame(metode = names(pred_comb), rmse_cv_niada = sapply(pred_comb, function(p) rmse(y, p)))
# Mateix protocol al test intern: pesos estimats amb les OOF del train intern
tc$rmse_test_intern <- sapply(combinadors, function(f)
  rmse(y[D$ho], aplica_comb(f(O[D$it, ], y[D$it]), H)))       # H: files del test intern
tc <- tc[order(tc$rmse_cv_niada), ]; print(tc, row.names = FALSE)
metode <- tc$metode[1]
comb_final <- combinadors[[metode]](O, y)
cat(sprintf("\nMètode escollit: %s | pesos (amb totes les OOF):\n", metode))
print(round(setNames(comb_final$w, colnames(O)), 3)); cat("Intercept:", round(comb_final$b0, 2), "\n")


# 3. REGLES DE POSTPROCÉS ======================================================
titol("3. REGLES DE POSTPROCÉS (validades amb les mateixes particions)")
## 3.1 Duplicats exactes (dades sense preprocessar): 1-NN a distància 0 --------------------
# Els folds són per grups (01, secció 10): un viatge i els seus bessons sempre
# cauen al mateix fold, i per tant les OOF dels models ja tracten cada viatge com
# si fos nou. La regla la validem a part deixant-ne un fora dins de cada grup
# (leave-one-out): a cada viatge amb bessons li posem la mitjana del target dels
# ALTRES viatges idèntics, que és el que passarà amb els viatges de test que
# tenen un bessó a train. Així el vector final barreja, com al test, viatges
# nous (predits pels models) i viatges repetits (predits per la regla).
cols <- setdiff(names(te0), "ID")
clau_tr <- do.call(paste, c(tr0[, cols], sep = "\r"))
clau_te <- do.call(paste, c(te0[, cols], sep = "\r"))
dup_oof <- rep(NA_real_, n)                 # leave-one-out dins de cada grup de bessons
for (g in split(seq_len(n), clau_tr)) if (length(g) > 1) for (i in g) dup_oof[i] <- mean(y[setdiff(g, i)])
dup_test <- unname(tapply(y, clau_tr, mean)[clau_te])
cat(sprintf("Files de train amb algun bessó: %d (%.1f%%) | files de test amb bessó a train: %d (%.1f%%)\n",
            sum(!is.na(dup_oof)), 100 * mean(!is.na(dup_oof)), sum(!is.na(dup_test)), 100 * mean(!is.na(dup_test))))
cat(sprintf("Regla a les files amb bessó: error absolut mitjà %.2f euros | RMSE %.2f (el model combinat hi fa %.2f)\n",
            mean(abs(dup_oof - y), na.rm = TRUE), rmse(y[!is.na(dup_oof)], dup_oof[!is.na(dup_oof)]),
            rmse(y[!is.na(dup_oof)], pred_comb[[metode]][!is.na(dup_oof)])))
regla_dup <- function(p, dup) ifelse(is.na(dup), p, dup)

## 3.2 Límit inferior -----------------------------------------------------------
y_min <- min(y)
regla_min <- function(p) pmax(p, y_min)

p0 <- pred_comb[[metode]]
etapes <- data.frame(
  etapa = c("Millor model individual", paste("Combinació:", metode), "+ regla duplicats exactes",
            "+ límit inferior"),
  rmse_oof = c(min(resum$rmse_oof), rmse(y, p0), rmse(y, regla_dup(p0, dup_oof)),
               rmse(y, regla_min(regla_dup(p0, dup_oof)))))
print(etapes, row.names = FALSE)
usa_dup <- etapes$rmse_oof[3] <= etapes$rmse_oof[2]
usa_min <- etapes$rmse_oof[4] <= etapes$rmse_oof[3]
p_final_oof <- p0
if (usa_dup) p_final_oof <- regla_dup(p_final_oof, dup_oof)
if (usa_min) p_final_oof <- regla_min(p_final_oof)
cat(sprintf("Regla duplicats: %s | límit inferior: %s\n", ifelse(usa_dup, "SÍ", "NO"), ifelse(usa_min, "SÍ", "NO")))

## 3.3 Diagnòstic per trams del target -----------------------------------------
tram <- cut(y, c(0, 350, 1000, 3000, Inf), labels = c("<350", "350-1000", "1000-3000", ">3000"))
diag <- data.frame(n = as.vector(table(tram)),
                   rmse = tapply((y - p_final_oof)^2, tram, function(z) sqrt(mean(z))),
                   biaix = tapply(y - p_final_oof, tram, mean),
                   pct_mse = 100 * tapply((y - p_final_oof)^2, tram, sum) / sum((y - p_final_oof)^2))
cat("\nError per trams del target (OOF final):\n"); print(round(diag, 1))
grafic_obs_pred(y, p_final_oof, "Ensemble final (OOF)")


# 4. SUBMISSION FINAL ==========================================================
titol("4. SUBMISSION FINAL")
p_test <- aplica_comb(comb_final, Tt)
if (usa_dup) p_test <- regla_dup(p_test, dup_test)
if (usa_min) p_test <- regla_min(p_test)
stopifnot(length(p_test) == nrow(te0), !anyNA(p_test))
cat("Resum de les prediccions de test:\n"); print(summary(p_test))
cat("Resum del target de train:\n"); print(summary(y))
escriure_submission(te0$ID, p_test, "submission_ensemble.csv")
saveRDS(list(resum_models = resum, combinacions = tc, metode = metode, pesos = setNames(comb_final$w, colnames(O)),
             intercept = comb_final$b0, etapes = etapes, usa_dup = usa_dup, usa_min = usa_min,
             regla_dup = list(n_train = sum(!is.na(dup_oof)), n_grups = sum(table(clau_tr) > 1),
                              n_test = sum(!is.na(dup_test)), mae = mean(abs(dup_oof - y), na.rm = TRUE)),
             oof_final = p_final_oof, rmse_oof_final = rmse(y, p_final_oof), pred_test = p_test,
             diagnostic_trams = diag),
        file.path(DIR_RES, "ensemble.rds"))
cat(sprintf("\n>>> RMSE estimat (OOF, CV niada) del model final: %.2f euros\n", rmse(y, p_final_oof)))
# Kaggle calcula el leaderboard públic amb ~50% del test i la classificació final
# amb l'altre ~50%: cada puntuació es basa només en uns 755 viatges.
n_lb <- ceiling(nrow(te0) / 2)
cat(sprintf(">>> Interval orientatiu per a cada meitat del test (%d files, bootstrap de l'error OOF): ", n_lb))
set.seed(SEED); e2 <- (y - p_final_oof)^2
b <- replicate(2000, sqrt(mean(sample(e2, n_lb, replace = TRUE))))
cat(sprintf("[%.1f, %.1f]\n", quantile(b, .025), quantile(b, .975)))
invisible(dev.off())
