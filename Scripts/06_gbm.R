# ==============================================================================
#  06_gbm.R  -  Gradient Boosting Machine (paquet gbm)
# ------------------------------------------------------------------------------
#  D'on surt: lab Boosting.R (és el primer exemple que hi ha, amb el paquet
#  gbm) i les diapositives de Gradient Boosting de General-Summary (Tema 8).
#
#  És el mateix tipus de model que XGBoost (gradient boosting amb arbres), però
#  amb una altra implementació. Ens interessava per dos motius:
#   * Treballa directament amb les variables categòriques (factors), sense
#     passar-les a 0/1, i això fa que "vegi" les dades d'una altra manera.
#   * Si s'equivoca diferent que XGBoost, combinar-los (07_ensemble.R) ajuda.
#
#  Hiperparàmetres (lab: gbm(formula, distribution = "gaussian", n.trees,
#  interaction.depth, n.minobsinnode, shrinkage, bag.fraction)) i valors que
#  recomanen les diapositives: shrinkage efectiu entre 0.05 i 0.2, profunditat
#  entre 3 i 8, i entre 5 i 15 observacions mínimes per node. Amb bag.fraction
#  < 1 és "Stochastic Gradient Boosting". Seguim la mateixa estratègia que a
#  XGBoost: shrinkage inicial -> nombre d'arbres per CV -> paràmetres de l'arbre
#  -> baixar la shrinkage. Al final també desem GBM en les altres escales del
#  target (y, sqrt(y), log y), perquè a l'ensemble aporten diversitat.
#  Entrada: dades_preprocessades.rds (versió amb factors).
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
suppressPackageStartupMessages(library(gbm))

D <- carregar_dades(); y <- D$y
X <- D$train[, D$vars_x]; Xtest <- D$test[, D$vars_x]
Xi <- X[D$it, ]; yi <- y[D$it]; folds_i <- D$particions$folds_intern
pdf(file.path(DIR_RES, "gbm_grafics.pdf"), width = 10, height = 6)

ajusta_gbm <- function(Xtr, ytr, depth, mns, transf, ntrees, shrinkage, seed = SEED) {
  set.seed(seed)
  suppressWarnings(gbm(.y ~ ., data = data.frame(Xtr, .y = TRANSF[[transf]]$f(ytr)),
                       distribution = "gaussian", n.trees = ntrees, interaction.depth = depth,
                       shrinkage = shrinkage, n.minobsinnode = mns, bag.fraction = 0.8,
                       train.fraction = 1, keep.data = FALSE, verbose = FALSE))
}
# CV en euros: un ajust per fold (en paral·lel, perquè gbm va amb un sol nucli)
# i predicció amb diversos nombres d'arbres. predict(..., n.trees = vector)
# retorna una columna per cada valor, així no cal reentrenar.
cv_gbm <- function(depth, mns, transf = "brut", shrinkage = 0.05, ntmax = 3000, pas = 100) {
  checks <- seq(pas, ntmax, by = pas)
  res <- parallel::mclapply(seq_along(folds_i), function(k) {
    tr <- folds_i[[k]]; te <- setdiff(seq_along(yi), tr)
    m <- ajusta_gbm(Xi[tr, ], yi[tr], depth, mns, transf, ntmax, shrinkage)
    list(te = te, p = TRANSF[[transf]]$inv(predict(m, Xi[te, ], n.trees = checks)))
  }, mc.cores = min(N_CORES, length(folds_i)))
  P <- matrix(NA, length(yi), length(checks)); for (r in res) P[r$te, ] <- r$p
  rr <- apply(P, 2, function(p) rmse(yi, p))
  list(rmse = min(rr), n.trees = checks[which.min(rr)], corba = data.frame(n.trees = checks, rmse = rr))
}


# 0. REFERÈNCIA: valors per defecte del laboratori ==============================
# Al lab es fa gbm(quality ~ ., data = train) amb els valors per defecte. Ho
# repetim per veure quant guanyem després d'ajustar-lo.
titol("0. GBM AMB ELS VALORS PER DEFECTE (lab: 100 arbres, profunditat 1, shrinkage 0.1)")
r0 <- cv_gbm(depth = 1, mns = 10, shrinkage = 0.1, ntmax = 100, pas = 100)
cat(sprintf("RMSE CV = %.2f\n", r0$rmse))


# 1. PARÀMETRES DE L'ARBRE (shrinkage = 0.05) ===================================
titol("1. interaction.depth x n.minobsinnode (shrinkage = 0.05, fins a 3000 arbres)")
t0 <- Sys.time()
# n.minobsinnode va de 3 a 40: si el millor valor queda a la vora de la graella,
# vol dir que l'òptim podria ser fora i cal ampliar-la.
graella <- expand.grid(interaction.depth = c(3, 5, 7, 9), n.minobsinnode = c(3, 5, 10, 20, 40))
rs <- mapply(function(d, m) cv_gbm(d, m), graella$interaction.depth, graella$n.minobsinnode, SIMPLIFY = FALSE)
graella$n.trees <- sapply(rs, `[[`, "n.trees"); graella$rmse <- sapply(rs, `[[`, "rmse")
cat(sprintf("%d configuracions en %.0f s\n", nrow(graella), as.numeric(difftime(Sys.time(), t0, units = "secs"))))
graella <- graella[order(graella$rmse), ]; print(graella, row.names = FALSE)
best <- as.list(graella[1, c("interaction.depth", "n.minobsinnode")])
plot(NA, xlim = c(0, 3000), ylim = range(sapply(rs, function(r) range(r$corba$rmse[r$corba$n.trees >= 500]))),
     xlab = "n.trees", ylab = "RMSE CV", main = "GBM (shrinkage 0.05): RMSE CV vs nombre d'arbres")
for (j in seq_along(rs)) lines(rs[[j]]$corba, col = j)


# 2. ESCALA DEL TARGET ===========================================================
titol("2. TRANSFORMACIÓ DEL TARGET")
rt <- lapply(names(TRANSF), function(tf) cv_gbm(best$interaction.depth, best$n.minobsinnode, tf))
tt <- data.frame(transf = names(TRANSF), n.trees = sapply(rt, `[[`, "n.trees"), rmse = sapply(rt, `[[`, "rmse"))
print(tt, row.names = FALSE)
best$transf <- tt$transf[which.min(tt$rmse)]


# 3. REDUIR LA TAXA D'APRENENTATGE ===============================================
titol("3. REDUIR LA TAXA D'APRENENTATGE (shrinkage 0.02)")
r3 <- cv_gbm(best$interaction.depth, best$n.minobsinnode, best$transf, shrinkage = 0.02, ntmax = 6000, pas = 200)
ts <- data.frame(shrinkage = c(0.05, 0.02),
                 n.trees = c(tt$n.trees[tt$transf == best$transf], r3$n.trees),
                 rmse = c(min(tt$rmse), r3$rmse))
print(ts, row.names = FALSE)
best$shrinkage <- ts$shrinkage[which.min(ts$rmse)]; best$n.trees <- ts$n.trees[which.min(ts$rmse)]
cat("Hiperparàmetres finals:\n"); str(best)


# 4. AVALUACIÓ FINAL ===========================================================
titol("4. AVALUACIÓ FINAL DEL MILLOR GBM (mitjana de 3 llavors)")
# Com a XGBoost: amb bag.fraction = 0.8 cada llavor dona un model una mica
# diferent, i fer la mitjana de 3 en redueix la variància (la idea del bagging).
LLAVORS <- SEED + 0:2
ajusta <- function(Xtr, ytr) lapply(LLAVORS, function(s)
  ajusta_gbm(Xtr, ytr, best$interaction.depth, best$n.minobsinnode, best$transf, best$n.trees,
             best$shrinkage, seed = s))
prediu <- function(ms, Xnou) rowMeans(sapply(ms, function(m)
  TRANSF[[best$transf]]$inv(predict(m, Xnou, n.trees = best$n.trees))))
res <- avaluacio_final("gbm", ajusta, prediu, X, Xtest, D, params = best,
                       taula_tuning = list(graella = graella, transf = tt, shrinkage = ts),
                       rmse_cv_intern = min(ts$rmse), paral = TRUE,
                       extra = list(rmse_defecte_lab = r0$rmse))
m_fin <- ajusta_gbm(X, y, best$interaction.depth, best$n.minobsinnode, best$transf,
                    best$n.trees, best$shrinkage)
inf <- summary(m_fin, plotit = FALSE)
cat("Influència relativa (top 15, %):\n"); print(head(inf, 15), row.names = FALSE)
par(mar = c(4, 11, 3, 1))
barplot(rev(head(inf$rel.inf, 25)), names.arg = rev(head(as.character(inf$var), 25)), horiz = TRUE, las = 1,
        cex.names = .7, col = "skyblue", main = "GBM: influència relativa (top 25)", xlab = "%")
par(mar = c(5, 4, 4, 2) + .1)
grafic_obs_pred(y[D$ho], res$pred_holdout, "GBM - test intern")


# 5. GBM EN LES ALTRES ESCALES DEL TARGET (per a l'ensemble) ===================
# El GBM és el model amb més pes a l'ensemble. Un GBM entrenat en una altra
# escala del target s'equivoca de manera diferent (amb y dona més pes als viatges
# cars; amb log y, als barats). Tema 8: un ensemble guanya quan els models que
# combina no cometen els mateixos errors. Fem servir els mateixos paràmetres de
# l'arbre i la mateixa shrinkage; només tornem a triar el nombre d'arbres per CV.
titol("5. GBM EN LES ALTRES ESCALES DEL TARGET (diversitat per a l'ensemble)")
for (tf in setdiff(names(TRANSF), best$transf)) {
  r_tf <- cv_gbm(best$interaction.depth, best$n.minobsinnode, tf, shrinkage = best$shrinkage,
                 ntmax = 8000, pas = 200)
  nt <- r_tf$n.trees
  cat(sprintf("  Escala %s: n.trees = %d | RMSE CV intern = %.2f\n", tf, nt, r_tf$rmse))
  aj <- function(Xtr, ytr) lapply(LLAVORS, function(s)
    ajusta_gbm(Xtr, ytr, best$interaction.depth, best$n.minobsinnode, tf, nt, best$shrinkage, seed = s))
  pr <- function(ms, Xnou) rowMeans(sapply(ms, function(m) TRANSF[[tf]]$inv(predict(m, Xnou, n.trees = nt))))
  avaluacio_final(paste0("gbm_", tf), aj, pr, X, Xtest, D,
                  params = modifyList(best, list(transf = tf, n.trees = nt)),
                  rmse_cv_intern = r_tf$rmse, paral = TRUE)
}
invisible(dev.off())
