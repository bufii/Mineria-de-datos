# ==============================================================================
#  03_cart.R  -  Arbre de decisió de regressió (CART, paquet rpart)
# ------------------------------------------------------------------------------
#  D'on surt: Tema 7 (CART Parte I i II, DecisionTrees-Lectura-Introductoria),
#  la pràctica LABORATORIO-Pruning i els labs CART-Regr.R i CART-Class.R.
#
#  Com funciona: l'arbre parteix les dades amb preguntes del tipus "NPERNOC < 6?"
#  i a cada pas tria la partició que més redueix la suma de quadrats dels residus,
#  RSS = sum((observat - predit)^2) (diapositiva "Choosing the trees split points").
#  La predicció d'una fulla és la mitjana del target dels viatges que hi cauen.
#  Si deixem créixer l'arbre fins al final, sobreajusta. La mida es controla amb
#  el paràmetre de complexitat cp: com més petit, més gran és l'arbre.
#
#  Què hem fet:
#   1. L'estratègia del lab ("Best strategy for tree fitting"): arbre màxim amb
#      cp = 0 i poda mirant l'error de validació creuada (xerror) de printcp().
#      Triem el cp amb l'xerror mínim i també el de la regla d'1 desviació
#      estàndard que s'explica a LABORATORIO-Pruning.
#   2. caret::train(method = "rpart", tuneLength = 20), també com al lab.
#   3. Una cerca més completa amb els nostres folds: cp x minbucket x escala
#      del target (y, sqrt(y) o log(y)).
#  Entrada: dades_preprocessades.rds (versió amb factors: rpart els fa servir
#  directament).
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
suppressPackageStartupMessages({ library(rpart); library(rpart.plot); library(caret) })

D <- carregar_dades(); y <- D$y
X <- D$train[, D$vars_x]; Xtest <- D$test[, D$vars_x]
pdf(file.path(DIR_RES, "cart_grafics.pdf"), width = 11, height = 7)

# method = "anova" és l'arbre de regressió (diapositiva de rpart, CART Parte II).
# minbucket = mínim de viatges per fulla; xval = 0 perquè la CV la fem nosaltres.
ajusta_rpart <- function(Xtr, ytr, transf = "brut", cp = 0, minbucket = 7) {
  df <- data.frame(Xtr, .y = TRANSF[[transf]]$f(ytr))
  rpart(.y ~ ., data = df, method = "anova",
        control = rpart.control(cp = cp, minbucket = minbucket, minsplit = 2 * minbucket, xval = 0))
}


# 1. ESTRATÈGIA DEL LABORATORI: ARBRE MÀXIM + PODA (xerror mínim i 1-SE) ========
titol("1. ARBRE MÀXIM (cp = 0) I PODA PER VALIDACIÓ CREUADA (rpart)")
set.seed(SEED)
arbre0 <- rpart(.y ~ ., data = data.frame(X[D$it, ], .y = y[D$it]), method = "anova",
                control = rpart.control(cp = 0, minbucket = 7, minsplit = 14, xval = 10))
# cptable: per a cada cp, el nombre de particions, l'error relatiu, l'error de
# validació creuada (xerror) i la seva desviació (xstd). És el que es llegeix
# amb printcp() al lab.
cpt <- arbre0$cptable
cat("Arbre màxim:", nrow(cpt), "valors de cp; fulles màximes:", max(cpt[, "nsplit"]) + 1, "\n")
# Regla 1-SE (LABORATORIO-Pruning): agafem el mínim d'xerror, hi sumem una xstd
# i ens quedem amb l'arbre més petit que quedi per sota d'aquest llindar.
i_min <- which.min(cpt[, "xerror"])
llindar_1se <- cpt[i_min, "xerror"] + cpt[i_min, "xstd"]
i_1se <- which(cpt[, "xerror"] <= llindar_1se)[1]
cp_min <- cpt[i_min, "CP"]; cp_1se <- cpt[i_1se, "CP"]
cat(sprintf("cp xerror mínim = %.2e (%d particions) | cp regla 1-SE = %.2e (%d particions)\n",
            cp_min, cpt[i_min, "nsplit"], cp_1se, cpt[i_1se, "nsplit"]))
plotcp(arbre0, main = "CP vs error relatiu de validació creuada")
ho_rmse <- function(m, transf = "brut") rmse(y[D$ho], TRANSF[[transf]]$inv(predict(m, X[D$ho, ])))
cat(sprintf("RMSE test intern: arbre màxim %.2f | podat xerror mínim %.2f | podat 1-SE %.2f\n",
            ho_rmse(arbre0), ho_rmse(prune(arbre0, cp = cp_min)), ho_rmse(prune(arbre0, cp = cp_1se))))
arbre_1se <- prune(arbre0, cp = cp_1se)


# 2. LABORATORI: caret::train(method = "rpart") ================================
titol("2. CARET: train(method = 'rpart', tuneLength = 20)")
set.seed(SEED)
caret_rpart <- caret::train(x = X[D$it, ], y = y[D$it], method = "rpart", tuneLength = 20,
                            trControl = caret::trainControl(method = "cv", index = D$particions$folds_intern),
                            metric = "RMSE")
print(head(caret_rpart$results[order(caret_rpart$results$RMSE), c("cp", "RMSE", "Rsquared")], 5))
rmse_caret_rpart <- min(caret_rpart$results$RMSE)


# 3. AJUST PER CV: cp x minbucket x escala del target ===========================
titol("3. AJUST PER CV (folds comuns): cp x minbucket x transformació del target")
# Truc per anar ràpid: per cada fold fem créixer un sol arbre gran i després el
# podem amb prune() a tots els cp de la graella (podar no cal reentrenar).
G_MINBUCKET <- c(3, 5, 7, 10, 20, 40)
G_TRANSF    <- c("brut", "arrel", "log")
G_CP        <- 10^seq(-5, -1.5, by = 0.25)
Xi <- X[D$it, ]; yi <- y[D$it]; folds <- D$particions$folds_intern
t0 <- Sys.time()
per_fold <- parallel::mclapply(seq_along(folds), function(f) {
  tr <- folds[[f]]; te <- setdiff(seq_along(yi), tr); out <- list()
  for (mb in G_MINBUCKET) for (tf in G_TRANSF) {
    m <- ajusta_rpart(Xi[tr, ], yi[tr], tf, cp = min(G_CP), minbucket = mb)
    for (cp in G_CP) out[[paste(mb, tf, cp)]] <- TRANSF[[tf]]$inv(predict(prune(m, cp = cp), Xi[te, ]))
  }
  list(te = te, out = out)
}, mc.cores = min(N_CORES, length(folds)))
taula <- do.call(rbind, lapply(names(per_fold[[1]]$out), function(cl) {
  p <- numeric(length(yi)); for (r in per_fold) p[r$te] <- r$out[[cl]]
  s <- strsplit(cl, " ")[[1]]
  data.frame(minbucket = as.integer(s[1]), transf = s[2], cp = as.numeric(s[3]), rmse = rmse(yi, p))
}))
taula <- taula[order(taula$rmse), ]
cat(sprintf("%d combinacions avaluades en %.0f s\n", nrow(taula), as.numeric(difftime(Sys.time(), t0, units = "secs"))))
cat("Top 10 configuracions:\n"); print(head(taula, 10), row.names = FALSE)
best <- taula[1, ]
sub <- taula[taula$minbucket == best$minbucket, ]
plot(NA, xlim = range(log10(G_CP)), ylim = range(sub$rmse[sub$rmse < 400]), xlab = "log10(cp)", ylab = "RMSE CV",
     main = sprintf("CART: RMSE CV vs cp (minbucket = %d)", best$minbucket))
for (j in seq_along(G_TRANSF)) { s <- sub[sub$transf == G_TRANSF[j], ]; s <- s[order(s$cp), ]
  lines(log10(s$cp), s$rmse, type = "b", pch = 16, col = j) }
legend("topright", G_TRANSF, col = seq_along(G_TRANSF), lwd = 2)


# 4. AVALUACIÓ FINAL ===========================================================
titol("4. AVALUACIÓ FINAL DEL MILLOR CART")
ajusta <- function(Xtr, ytr) ajusta_rpart(Xtr, ytr, best$transf, cp = best$cp, minbucket = best$minbucket)
prediu <- function(m, Xnou) TRANSF[[best$transf]]$inv(predict(m, Xnou))
res <- avaluacio_final("cart", ajusta, prediu, X, Xtest, D,
                       params = as.list(best[, c("cp", "minbucket", "transf")]),
                       taula_tuning = taula, rmse_cv_intern = best$rmse, paral = TRUE,
                       extra = list(rmse_caret_rpart = rmse_caret_rpart, cp_1se = cp_1se, cp_min = cp_min))

# Interpretació: l'avantatge dels arbres és que s'entenen ("Easy Interpretation",
# CART Parte II). Traiem la importància de les variables (variable.importance,
# com al lab) i dibuixem l'arbre podat amb 1-SE, que és més petit i es llegeix bé.
m_fin <- ajusta(X, y)
imp <- sort(m_fin$variable.importance, decreasing = TRUE)
imp <- round(100 * imp / sum(imp), 1)
cat("Importància de variables (top 15, %):\n"); print(head(imp, 15))
par(mar = c(4, 11, 3, 1))
barplot(rev(head(imp, 20)), horiz = TRUE, las = 1, cex.names = .7, col = "skyblue",
        main = "CART: importància de variables (top 20)", xlab = "%")
par(mar = c(5, 4, 4, 2) + .1)
cat(sprintf("Arbre final: %d fulles\n", sum(m_fin$frame$var == "<leaf>")))
rpart.plot(arbre_1se, type = 2, extra = 101, cex = .55, box.palette = "Blues",
           main = sprintf("Arbre podat amb la regla 1-SE (%d fulles) - interpretació", sum(arbre_1se$frame$var == "<leaf>")))
grafic_obs_pred(y[D$ho], res$pred_holdout, "CART - test intern")
invisible(dev.off())
