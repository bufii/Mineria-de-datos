# ==============================================================================
#  04_random_forest.R  -  Bagging i Random Forest (paquet ranger)
# ------------------------------------------------------------------------------
#  D'on surt: Tema 8 (Intro-Ensemble-Methods, RF-Summary, General-Summary), el
#  lab RF.R (part de regressió amb ranger) i el document Tips-Bagging-Boosting.
#
#  Un arbre sol té poc biaix però molta variància: canvia molt si canvien una mica
#  les dades (CART no podat). Els mètodes d'ensemble ho arreglen fent la mitjana
#  de molts arbres:
#   * Bagging (PAS 1-3 de la diapositiva): B mostres bootstrap, un arbre sense
#     podar per a cadascuna i, com a predicció, la mitjana de totes.
#   * Random Forest: com el bagging, però a cada partició només es poden fer
#     servir mtry predictors triats a l'atzar. Així els arbres s'assemblen menys
#     entre ells i la mitjana redueix més la variància. Per a regressió la teoria
#     recomana mtry ~ p/3, i si mtry = p tornem a tenir el bagging.
#   * Els Tips diuen que el millor mtry "es busca amb l'out-of-bag error o amb
#     validació creuada", i que ranger no fa CV sol: cal un bucle sobre una
#     graella (com al RF.R de classe). És el que fem aquí, amb els folds comuns.
#   * Nombre d'arbres (RF-Summary, "Regla General"): com a mínim 10 vegades el
#     nombre de predictors, i comprovar que l'error s'estabilitza.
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
suppressPackageStartupMessages(library(ranger))

D <- carregar_dades(); y <- D$y
X <- D$train[, D$vars_x]; Xtest <- D$test[, D$vars_x]
P <- ncol(X)
pdf(file.path(DIR_RES, "random_forest_grafics.pdf"), width = 10, height = 6)

# respect.unordered.factors = "order": a cada partició els nivells d'un factor
# s'ordenen per la mitjana de la resposta (partició òptima per a regressió).
ajusta_rf <- function(Xtr, ytr, mtry, min.node.size, transf = "brut", num.trees = 500,
                      importance = "none") {
  ranger(x = Xtr, y = TRANSF[[transf]]$f(ytr), num.trees = num.trees, mtry = mtry,
         min.node.size = min.node.size, respect.unordered.factors = "order",
         importance = importance, seed = SEED, num.threads = N_CORES)
}
prediu_rf <- function(m, Xnou, transf = "brut")
  TRANSF[[transf]]$inv(predict(m, Xnou, num.threads = N_CORES)$predictions)

Xi <- X[D$it, ]; yi <- y[D$it]; folds <- D$particions$folds_intern
cv_rf <- function(mtry, mns, transf, num.trees) {
  p <- prediccions_oof(function(Xtr, ytr) ajusta_rf(Xtr, ytr, mtry, mns, transf, num.trees),
                       function(m, Xn) prediu_rf(m, Xn, transf), Xi, yi, folds)
  rmse(yi, p)
}


# 1. GRAELLA mtry x min.node.size (incloent el bagging, mtry = p) ===============
titol("1. GRAELLA mtry x min.node.size (CV 10-fold al train intern, 300 arbres)")
# Per anar ràpid, a la graella fem servir 300 arbres: per comparar configuracions
# n'hi ha prou. min.node.size és el mínim d'observacions per node (Tips: per
# defecte 5 en regressió). Incloem mtry = p per veure el bagging a la mateixa
# gràfica.
G_MTRY <- sort(unique(c(10, 20, round(P / 3), 50, 70, P)))
G_MNS  <- c(1, 3, 5, 10)
t0 <- Sys.time()
graella <- expand.grid(mtry = G_MTRY, min.node.size = G_MNS)
graella$rmse <- mapply(function(m, n) cv_rf(m, n, "brut", 300), graella$mtry, graella$min.node.size)
graella <- graella[order(graella$rmse), ]
cat(sprintf("%d combinacions en %.0f s\n", nrow(graella), as.numeric(difftime(Sys.time(), t0, units = "secs"))))
print(graella, row.names = FALSE)
cat(sprintf("Bagging (mtry = p = %d): millor RMSE CV = %.2f | Random Forest: millor RMSE CV = %.2f\n",
            P, min(graella$rmse[graella$mtry == P]), min(graella$rmse[graella$mtry < P])))
plot(NA, xlim = range(G_MTRY), ylim = range(graella$rmse), xlab = "mtry", ylab = "RMSE CV",
     main = "Random Forest: RMSE CV vs mtry (mtry = p és bagging)")
for (j in seq_along(G_MNS)) { s <- graella[graella$min.node.size == G_MNS[j], ]; s <- s[order(s$mtry), ]
  lines(s$mtry, s$rmse, type = "b", pch = 16, col = j) }
legend("topright", paste("min.node.size =", G_MNS), col = seq_along(G_MNS), lwd = 2)
best <- graella[1, c("mtry", "min.node.size")]


# 2. ESCALA DEL TARGET ===========================================================
titol("2. TRANSFORMACIÓ DEL TARGET (amb el millor mtry i min.node.size)")
tr_tab <- data.frame(transf = names(TRANSF))
tr_tab$rmse <- sapply(tr_tab$transf, function(tf) cv_rf(best$mtry, best$min.node.size, tf, 500))
print(tr_tab, row.names = FALSE)
best$transf <- tr_tab$transf[which.min(tr_tab$rmse)]


# 3. NOMBRE D'ARBRES (estabilitat de l'error OOB) ================================
titol("3. NOMBRE D'ARBRES: error OOB vs num.trees (train intern)")
# "Evaluar la estabilidad del error con un gráfico de tasa de error vs. número de
# árboles" (RF-Summary). L'error OOB surt gratis: cada arbre es valida amb les
# observacions que no han entrat a la seva mostra bootstrap.
G_NT <- c(100, 250, 500, 1000, 2000)
oob <- sapply(G_NT, function(nt) {
  m <- ajusta_rf(Xi, yi, best$mtry, best$min.node.size, best$transf, nt)
  if (best$transf == "brut") sqrt(m$prediction.error) else rmse(yi, TRANSF[[best$transf]]$inv(m$predictions))
})
print(data.frame(num.trees = G_NT, rmse_oob = round(oob, 2)))
plot(G_NT, oob, type = "b", pch = 16, log = "x", xlab = "num.trees", ylab = "RMSE OOB",
     main = "Random Forest: estabilitat de l'error vs nombre d'arbres")
best$num.trees <- 1000      # >= 10 x p i error OOB estabilitzat
cat("Hiperparàmetres finals:\n"); print(best)


# 4. AVALUACIÓ FINAL ===========================================================
titol("4. AVALUACIÓ FINAL DEL MILLOR RANDOM FOREST")
ajusta <- function(Xtr, ytr) ajusta_rf(Xtr, ytr, best$mtry, best$min.node.size, best$transf, best$num.trees)
prediu <- function(m, Xnou) prediu_rf(m, Xnou, best$transf)
m_imp <- ajusta_rf(X, y, best$mtry, best$min.node.size, best$transf, best$num.trees, importance = "impurity")
imp <- sort(m_imp$variable.importance, decreasing = TRUE); imp <- round(100 * imp / sum(imp), 2)
res <- avaluacio_final("random_forest", ajusta, prediu, X, Xtest, D, params = as.list(best),
                       taula_tuning = list(graella = graella, transf = tr_tab, arbres = data.frame(G_NT, oob)),
                       rmse_cv_intern = min(tr_tab$rmse), extra = list(importancia = imp))
cat("Importància de variables (top 15, %):\n"); print(head(imp, 15))
par(mar = c(4, 11, 3, 1))
barplot(rev(head(imp, 25)), horiz = TRUE, las = 1, cex.names = .7, col = "skyblue",
        main = "Random Forest: importància (impuresa) - top 25", xlab = "%")
par(mar = c(5, 4, 4, 2) + .1)
grafic_obs_pred(y[D$ho], res$pred_holdout, "Random Forest - test intern")


# 5. BAGGING (mtry = p) COM A MODEL DE REFERÈNCIA ================================
titol("5. BAGGING (mtry = p) - model de referència per a l'ensemble")
# Guardem també el bagging "pur" per poder ensenyar a la defensa que el Random
# Forest el millora, tal com diu la teoria.
mns_bag <- graella$min.node.size[graella$mtry == P][1]
res_bag <- avaluacio_final("bagging", function(Xtr, ytr) ajusta_rf(Xtr, ytr, P, mns_bag, best$transf, 500),
                           function(m, Xn) prediu_rf(m, Xn, best$transf), X, Xtest, D,
                           params = list(mtry = P, min.node.size = mns_bag, transf = best$transf, num.trees = 500),
                           rmse_cv_intern = min(graella$rmse[graella$mtry == P]))
invisible(dev.off())
