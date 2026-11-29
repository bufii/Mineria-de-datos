# ==============================================================================
#  02_knn.R  -  Model K-Nearest Neighbours (regressió)
# ------------------------------------------------------------------------------
#  D'on surt: Tema 5 (MEMDA-Clase 7-KNN i KNN-Intro), apunts secció 4.1 i el
#  lab kNN-Completo.R (part "KNN REGRESSION" amb caret).
#
#  La idea del KNN en regressió: per predir un viatge busquem els k viatges de
#  train més semblants (distància euclidiana) i en fem la mitjana del target.
#  De la teoria ens hem quedat amb quatre coses:
#   * Depèn de l'escala de les variables -> les estandarditzem (z-score) amb la
#     mitjana i la desviació típica de train.
#   * "kNN is fooled when irrelevant features" (diapositiva "Problems with
#     irrelevant features"): amb 251 columnes 0/1 la distància la dominen
#     variables que no importen. La solució de la teoria és donar un pes z_j a
#     cada variable i triar-lo per validació creuada (z_j = 0 elimina la variable).
#   * k es tria per validació creuada (diapositiva "How to select k?" i apunts,
#     mètode 4.2): k petit dona més variància; k gran, més biaix.
#   * "Distance Weighted kNN" (apunts, mètode 4.3): els veïns més propers pesen
#     més, amb w_i = 1/d_i.
#
#  Què hem fet:
#   1. El KNN bàsic tal com el vam fer al lab (caret, totes les variables), com a
#      punt de partida.
#   2. Un KNN ponderat programat a mà amb les idees d'abans: ordenem les variables
#      per |correlació de Spearman| amb el target (dins de cada fold, per no fer
#      trampa), ens quedem amb les p primeres, les ponderem amb rho^a i provem
#      diferents k, nucli (uniforme o 1/d) i escala del target. Tot per CV.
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
suppressPackageStartupMessages(library(caret))

D <- carregar_dades(); y <- D$y
X <- as.matrix(D$train_num); Xtest <- as.matrix(D$test_num)
pdf(file.path(DIR_RES, "knn_grafics.pdf"), width = 10, height = 6)


# 1. KNN BÀSIC (com al laboratori) =============================================
titol("1. KNN BÀSIC (caret, totes les variables estandarditzades)")
# Igual que al lab (model_grid amb method = 'knn' i preProcess center/scale),
# però amb els nostres folds. "zv" treu les columnes constants dins de cada fold.
set.seed(SEED)
knn_caret <- caret::train(
  x = data.frame(X[D$it, ]), y = y[D$it], method = "knn",
  preProcess = c("zv", "center", "scale"),
  tuneGrid = expand.grid(k = c(3, 5, 7, 10, 15, 20, 30)),
  trControl = caret::trainControl(method = "cv", index = D$particions$folds_intern),
  metric = "RMSE")
print(knn_caret$results[, c("k", "RMSE", "Rsquared", "MAE")])
plot(knn_caret$results$k, knn_caret$results$RMSE, type = "b", pch = 16,
     xlab = "k", ylab = "RMSE CV (train intern)", main = "KNN bàsic (caret): RMSE vs k")
rmse_knn_basic <- min(knn_caret$results$RMSE)
cat(sprintf("KNN bàsic: millor k = %d, RMSE CV = %.2f\n", knn_caret$bestTune$k, rmse_knn_basic))


# 2. KNN PONDERAT (implementació pròpia) =======================================
titol("2. KNN PONDERAT: selecció de variables, pesos, k i nucli per CV")

# Tot el que es calcula aquí (mitjanes, desviacions i correlació de cada variable
# amb el target) surt NOMÉS de la part d'entrenament de cada fold.
prep_knn <- function(Xtr, ytr) {
  mu <- colMeans(Xtr); s <- apply(Xtr, 2, sd); ok <- s > 0
  rho <- rep(0, ncol(Xtr))
  rho[ok] <- abs(suppressWarnings(cor(Xtr[, ok], ytr, method = "spearman")))
  rho[is.na(rho)] <- 0
  list(mu = mu, s = ifelse(ok, s, 1), rho = rho, ordre = order(-rho))
}
# Matriu escalada i ponderada amb les p variables més rellevants (pes = rho^a)
escala <- function(Xm, prep, p, a) {
  sel <- prep$ordre[seq_len(p)]
  Z <- sweep(sweep(Xm[, sel, drop = FALSE], 2, prep$mu[sel], "-"), 2, prep$s[sel], "/")
  sweep(Z, 2, prep$rho[sel]^a, "*")
}
# k veïns més propers (distància euclidiana, apunts definició 4.2) de cada fila de
# A dins de B. Fem servir ||a-b||^2 = ||a||^2 + ||b||^2 - 2ab perquè va molt més
# ràpid que calcular les distàncies una a una.
veins <- function(A, B, kmax) {
  d2 <- outer(rowSums(A^2), rowSums(B^2), "+") - 2 * tcrossprod(A, B)
  d2[d2 < 0] <- 0
  idx <- t(apply(d2, 1, function(r) order(r)[seq_len(kmax)]))
  dd  <- matrix(sqrt(d2[cbind(rep(seq_len(nrow(A)), times = kmax), as.vector(idx))]), nrow(A), kmax)
  list(idx = idx, d = dd)
}
# Predicció: f = sum(w_i * y_i) / sum(w_i), la fórmula de "Distance Weighted kNN".
# Amb el nucli uniforme tots els w_i valen 1 (és el KNN normal).
predir_veins <- function(v, ytr, k, nucli, transf) {
  Y <- matrix(TRANSF[[transf]]$f(ytr)[v$idx[, seq_len(k), drop = FALSE]], ncol = k)
  W <- if (nucli == "uniforme") matrix(1, nrow(Y), k) else 1 / (v$d[, seq_len(k), drop = FALSE] + 1e-3)
  TRANSF[[transf]]$inv(rowSums(W * Y) / rowSums(W))
}

# Graella d'hiperparàmetres. Les distàncies només depenen de (p, a), així que
# per cada fold les calculem una vegada i després provem tots els k i nuclis.
# (Primer la vam provar més petita; com que el millor queia a la vora, la vam
# ampliar fins que l'òptim va quedar a dins.)
G_P      <- c(20, 45, 90, 130, 180, 250)       # nombre de variables (filtre Spearman)
G_A      <- c(0, 1, 2, 3, 4)                    # pesos de variable rho^a (0 = sense pesos)
G_K      <- c(1, 2, 3, 5, 7, 10, 15, 20, 30, 40)
G_NUCLI  <- c("uniforme", "invdist")
G_TRANSF <- c("brut", "log")
KMAX <- max(G_K)

Xi <- X[D$it, ]; yi <- y[D$it]; folds <- D$particions$folds_intern
t0 <- Sys.time()
per_fold <- parallel::mclapply(seq_along(folds), function(f) {
  tr <- folds[[f]]; te <- setdiff(seq_along(yi), tr)
  prep <- prep_knn(Xi[tr, ], yi[tr]); out <- list()
  for (p in G_P) for (a in G_A) {
    v <- veins(escala(Xi[te, ], prep, p, a), escala(Xi[tr, ], prep, p, a), KMAX)
    for (k in G_K) for (nu in G_NUCLI) for (tf in G_TRANSF)
      out[[paste(p, a, k, nu, tf)]] <- predir_veins(v, yi[tr], k, nu, tf)
  }
  list(te = te, out = out)
}, mc.cores = min(N_CORES, length(folds)))
claus <- names(per_fold[[1]]$out)
taula <- do.call(rbind, lapply(claus, function(cl) {
  p <- numeric(length(yi)); for (r in per_fold) p[r$te] <- r$out[[cl]]
  s <- strsplit(cl, " ")[[1]]
  data.frame(p = as.integer(s[1]), a = as.numeric(s[2]), k = as.integer(s[3]),
             nucli = s[4], transf = s[5], rmse = rmse(yi, p))
}))
taula <- taula[order(taula$rmse), ]
cat(sprintf("Graella de %d combinacions avaluada en %.0f s\n", nrow(taula),
            as.numeric(difftime(Sys.time(), t0, units = "secs"))))
cat("Top 10 configuracions (RMSE CV, train intern):\n"); print(head(taula, 10), row.names = FALSE)
best <- taula[1, ]

# Gràfics de l'ajust: RMSE vs k i RMSE vs nombre de variables
sub <- taula[taula$p == best$p & taula$a == best$a & taula$transf == best$transf, ]
plot(NA, xlim = range(G_K), ylim = range(sub$rmse), xlab = "k", ylab = "RMSE CV",
     main = sprintf("KNN ponderat: RMSE vs k (p=%d, a=%g, %s)", best$p, best$a, best$transf))
for (nu in G_NUCLI) { s <- sub[sub$nucli == nu, ]; s <- s[order(s$k), ]
  lines(s$k, s$rmse, type = "b", pch = 16, col = ifelse(nu == "uniforme", "grey40", "blue")) }
legend("topright", G_NUCLI, col = c("grey40", "blue"), lwd = 2)
mp <- aggregate(rmse ~ p + a, data = taula, FUN = min)
plot(NA, xlim = range(G_P), ylim = range(mp$rmse), xlab = "Nombre de variables (p)", ylab = "Millor RMSE CV",
     main = "KNN ponderat: selecció de variables")
for (a in G_A) { s <- mp[mp$a == a, ]; lines(s$p, s$rmse, type = "b", pch = 16, col = a + 1) }
legend("topright", paste("pesos rho^", G_A), col = G_A + 1, lwd = 2)


# 3. AVALUACIÓ FINAL DEL MILLOR KNN ============================================
titol("3. AVALUACIÓ FINAL (train intern vs test intern, OOF i test)")
# El KNN és un mètode "mandrós" (lazy learning, apunts 4.1): "entrenar" vol dir
# només guardar les dades. Tota la feina es fa en el moment de predir.
ajusta_knn <- function(Xtr, ytr) list(Xtr = Xtr, ytr = ytr, prep = prep_knn(Xtr, ytr))
prediu_knn <- function(m, Xnou) {
  B <- escala(m$Xtr, m$prep, best$p, best$a)
  blocs <- split(seq_len(nrow(Xnou)), ceiling(seq_len(nrow(Xnou)) / 1000))   # per memòria
  unlist(lapply(blocs, function(b) {
    v <- veins(escala(Xnou[b, , drop = FALSE], m$prep, best$p, best$a), B, best$k)
    predir_veins(v, m$ytr, best$k, best$nucli, best$transf)
  }), use.names = FALSE)
}
res <- avaluacio_final("knn", ajusta_knn, prediu_knn, X, Xtest, D,
                       params = as.list(best[, c("p", "a", "k", "nucli", "transf")]),
                       taula_tuning = taula, rmse_cv_intern = best$rmse,
                       extra = list(rmse_knn_basic_caret = rmse_knn_basic,
                                    k_knn_basic_caret = knn_caret$bestTune$k))
cat("\nNota: amb el nucli 1/d el train intern es prediu gairebé perfectament (cada punt és el seu\n",
    "propi veí a distància 0); l'overfitting es valora amb el test intern i l'OOF.\n")
grafic_obs_pred(y[D$ho], res$pred_holdout, "KNN - test intern")
invisible(dev.off())
