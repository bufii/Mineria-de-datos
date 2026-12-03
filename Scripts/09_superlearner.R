# ==============================================================================
#  09_superlearner.R  -  SuperLearner final: famílies diferents, SVR i filtres
#                        de valors extrems
# ------------------------------------------------------------------------------
#  D'on surt: lab nou del Tema 8 (SuperLearners.R, 1 de desembre) i
#  Boosting-Mejorado.R. El lab diu que la "regla d'or" d'un SuperLearner és la
#  diversitat: barrejar famílies d'algorismes diferents perquè compensin els
#  errors dels altres. Per a regressió proposa SL.lm, SL.glmnet, SL.ranger,
#  SL.gbm, SL.earth i SL.ksvm, entrenats sobre log(y) i tornant a l'escala real
#  per calcular l'RMSE.
#
#  Aquí fem el mateix a mà (el metamodel de SuperLearner és un NNLS, com a 07):
#   * XGBoost en sqrt(y) i log(y), amb la regularització del lab (subsample,
#     colsample, lambda; Boosting-Mejorado.R).
#   * GBM en sqrt(y), log(y) i y (paquet gbm, com SL.gbm).
#   * Random Forest (ranger, com SL.ranger).
#   * Elastic Net (glmnet, com SL.glmnet) sobre log(y), amb les variables 0/1 i
#     les seves interaccions amb log(nits): la despesa és més o menys
#     "nits x despesa per nit", que en logaritmes és una suma.
#   * SVR amb nucli gaussià (kernlab::ksvm, com SL.ksvm; apunts, capítol 8). C i
#     sigma es trien per CV; els candidats de sigma surten de kernlab::sigest.
#     Les columnes 0/1 no s'estandarditzen: una dummy rara estandarditzada pot
#     valer 20 i dominaria tota la distància del nucli.
#
#  Filtres de valors extrems (el professor ens va demanar provar-ne). Són les
#  regles del lab deteccioOutliers.R (Preprocessing): regla IQR (aquí sobre
#  log(y), perquè la despesa és molt asimètrica) i |z| > 3. Tractament segons la
#  matriu causa/acció de l'Informe Tècnic: "substituir" (portar el valor al
#  llindar) o "eliminar". El filtre es calcula i s'aplica NOMÉS a les y
#  d'entrenament de cada fold; l'RMSE sempre es mesura amb la y real.
#
#  Validació: 5 folds per grups (els viatges idèntics sempre junts, com a 01),
#  pesos NNLS avaluats amb CV niada, i les mateixes regles finals que a 07
#  (duplicats exactes i límit inferior). L'ensemble final és el que té menys
#  RMSE de CV entre: un SuperLearner per a cada filtre i un amb tot junt.
#  Sortida: submissions/submission_superlearner_final.csv i
#           resultats_models/superlearner/ (rds, taula de preus i figura)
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
suppressPackageStartupMessages({ library(xgboost); library(gbm); library(ranger); library(glmnet)
  library(kernlab); library(nnls); library(caret) })
NFIL <- as.integer(Sys.getenv("NFIL", N_CORES))     # fils per a xgboost / folds en paral·lel
t_inici <- Sys.time()
DIR_SL <- file.path(DIR_RES, "superlearner"); dir.create(DIR_SL, showWarnings = FALSE)

D <- carregar_dades(); y <- D$y; n <- length(y)
Xn <- as.matrix(D$train_num); Xn_te <- as.matrix(D$test_num)          # one-hot
Xf <- D$train[, D$vars_x];    Xf_te <- D$test[, D$vars_x]             # amb factors
set.seed(SEED); folds <- groupKFold(D$particions$grup_dup, k = 5)     # 5 folds per grups (com el lab, V = 5)
par_cores <- function(l, f) parallel::mclapply(l, f, mc.cores = min(5, NFIL))

## 0. Rang de preus, mitjana i variabilitat de la despesa (train) ------------------
descriu <- function(v) c(n = length(v), minim = min(v), p01 = unname(quantile(v, .01)),
  Q1 = unname(quantile(v, .25)), mediana = median(v), mitjana = mean(v), Q3 = unname(quantile(v, .75)),
  p99 = unname(quantile(v, .99)), maxim = max(v), desv_tipica = sd(v), IQR = IQR(v), CV_pct = 100 * sd(v) / mean(v))
estranger <- D$train$CCAADEST == "Extranjero"
taula_preus <- rbind("Tots els viatges" = descriu(y), "Destí a Espanya" = descriu(y[!estranger]),
                     "Destí a l'estranger" = descriu(y[estranger]), "Despesa per nit" = descriu(y / D$train$NPERNOC))
cat("Rang, mitjana i variabilitat de GASTOFI_TOTAL (EUR, train):\n"); print(round(taula_preus, 1))

## 1. Filtres de valors extrems (només amb la y d'entrenament) ---------------------
filtra <- function(f, yy) {
  if (f == "sense") return(list(i = seq_along(yy), y = yy, lim = c(-Inf, Inf)))
  l <- log(yy)
  lim <- switch(f,
    iqr_log = unname(exp(quantile(l, c(.25, .75)) + c(-1.5, 1.5) * IQR(l))),   # regla IQR en log(y)
    z3_subst = c(-Inf, mean(yy) + 3 * sd(yy)),                                  # |z| > 3 -> al llindar
    z3_elim  = c(-Inf, mean(yy) + 3 * sd(yy)))                                  # |z| > 3 -> fora
  if (f == "z3_elim") { i <- which(yy <= lim[2]); return(list(i = i, y = yy[i], lim = lim)) }
  list(i = seq_along(yy), y = pmin(pmax(yy, lim[1]), lim[2]), lim = lim)
}
FILTRES <- c("sense", "iqr_log", "z3_subst", "z3_elim")
cat("\nEfecte de cada filtre sobre la despesa de train:\n")
for (f in FILTRES[-1]) { F <- filtra(f, y)
  cat(sprintf("  %-9s llindars [%.0f, %.0f] EUR -> viatges afectats: %d\n", f, max(F$lim[1], 0), F$lim[2],
              sum(y < F$lim[1] | y > F$lim[2])))
  taula_preus <- rbind(taula_preus, descriu(F$y)); rownames(taula_preus)[nrow(taula_preus)] <- paste("Filtre", f) }
print(round(taula_preus[grep("Tots|Filtre", rownames(taula_preus)), c("n", "minim", "mitjana", "mediana", "maxim", "desv_tipica", "CV_pct")], 1))

## Punt de control: les seccions 2-4 (SVR i els 8 models x 4 filtres) triguen uns
## 20 minuts. Es desen, i amb REUSA_OOF=1 es poden reutilitzar per refer només 5-7.
F_OOF <- file.path(DIR_SL, "oof_filtres.rds")
REUSA <- Sys.getenv("REUSA_OOF") == "1" && file.exists(F_OOF)
y_min <- min(y)
if (!REUSA) {

## 2. SVR: ajust de C i sigma per CV per grups (sense filtre) ------------------------
es_bin <- apply(Xn, 2, function(v) all(v %in% 0:1))
escala <- function(Xa) { mu <- colMeans(Xa); s <- apply(Xa, 2, sd); s[s == 0 | es_bin] <- 1; mu[es_bin] <- 0; list(mu = mu, s = s) }
svr_fit <- function(Xa, yy, C, sigma) { e <- escala(Xa)
  list(e = e, m = ksvm(scale(Xa, e$mu, e$s), log(yy), type = "eps-svr", kernel = "rbfdot", kpar = list(sigma = sigma),
                       C = C, epsilon = 0.1, scaled = FALSE)) }
svr_pred <- function(o, Xa) exp(as.vector(predict(o$m, scale(Xa, o$e$mu, o$e$s))))
e0 <- escala(Xn); set.seed(SEED); sig <- sort(unname(kernlab::sigest(scale(Xn, e0$mu, e0$s), scaled = FALSE)))
# Una primera graella (sigest x C = 1, 4, 16) va donar el millor a la sigma més petita i C = 4
# (179,8; C = 16 empitjorava), així que baixem la sigma i afinem C al voltant de 4.
graella_svr <- expand.grid(sigma = c(sig[1] / 4, sig[1] / 2, sig[1:2]), C = c(2, 4, 8))
cat("\nSVR: ajust de C i sigma (5 folds per grups, log(y))\n")
graella_svr$rmse <- mapply(function(sg, C) { o <- numeric(n)
  for (r in par_cores(folds, function(tr) { te <- setdiff(seq_len(n), tr)
    list(te = te, p = svr_pred(svr_fit(Xn[tr, ], y[tr], C, sg), Xn[te, ])) })) o[r$te] <- r$p
  v <- rmse(y, pmax(o, min(y))); cat(sprintf("  sigma = %.4f  C = %2d  RMSE = %.2f\n", sg, C, v)); v },
  graella_svr$sigma, graella_svr$C)
svr_best <- graella_svr[which.min(graella_svr$rmse), ]

## 3. Base learners: cada un és list(ajusta = f(X, y), prediu = f(m, X)) en euros ----
xgb_l <- function(transf, nr, p = list(eta = 0.03, max_depth = 5, min_child_weight = 10, subsample = 0.8,
                                       colsample_bytree = 0.7, lambda = 1, gamma = 0)) list(
  dades = "num", paral = FALSE,
  ajusta = function(X, yy) lapply(SEED + 0:1, function(s) { set.seed(s)
    xgb.train(params = c(p, objective = "reg:squarederror", nthread = NFIL),
              data = xgb.DMatrix(X, label = TRANSF[[transf]]$f(yy)), nrounds = nr, verbose = 0) }),
  prediu = function(ms, X) rowMeans(sapply(ms, function(m) TRANSF[[transf]]$inv(predict(m, xgb.DMatrix(X))))))
gbm_l <- function(transf, nt, depth = 7, mns = 5) list(
  dades = "fac", paral = TRUE,
  ajusta = function(X, yy) { set.seed(SEED)
    suppressWarnings(gbm(.y ~ ., data = data.frame(X, .y = TRANSF[[transf]]$f(yy)), distribution = "gaussian",
                         n.trees = nt, interaction.depth = depth, shrinkage = 0.05, n.minobsinnode = mns,
                         bag.fraction = 0.8, keep.data = FALSE, verbose = FALSE)) },
  prediu = function(m, X) TRANSF[[transf]]$inv(predict(m, X, n.trees = nt)))
rf_l <- list(dades = "fac", paral = FALSE,
  ajusta = function(X, yy) ranger(x = X, y = yy, num.trees = 500, mtry = 33, min.node.size = 5,
                                 respect.unordered.factors = "order", num.threads = NFIL, seed = SEED),
  prediu = function(m, X) predict(m, X, num.threads = NFIL)$predictions)
amb_int <- function(X) { ln <- X[, "LOG_NPERNOC"]; Z <- X * ln; colnames(Z) <- paste0(colnames(X), "_xLN"); cbind(X, Z) }
enet_l <- list(dades = "num", paral = FALSE,
  ajusta = function(X, yy) { set.seed(SEED); cv.glmnet(amb_int(X), log(yy), alpha = 0.5, nfolds = 5) },
  prediu = function(m, X) exp(as.vector(predict(m, amb_int(X), s = "lambda.min"))))
svr_l <- list(dades = "num", paral = TRUE,
  ajusta = function(X, yy) svr_fit(X, yy, svr_best$C, svr_best$sigma), prediu = svr_pred)

LEARNERS <- list(xgb_arrel = xgb_l("arrel", 1100), xgb_log = xgb_l("log", 1000),
                 gbm_arrel = gbm_l("arrel", 1700), gbm_log = gbm_l("log", 2000), gbm_brut = gbm_l("brut", 1500),
                 rf = rf_l, enet_log = enet_l, svr_log = svr_l)

## 4. OOF (5 folds per grups) i test, per a cada filtre ---------------------------------
noms <- as.vector(outer(names(LEARNERS), FILTRES, paste, sep = "."))
O  <- matrix(NA, n, length(noms), dimnames = list(NULL, noms))
Tt <- matrix(NA, nrow(Xn_te), length(noms), dimnames = list(NULL, noms))
for (f in FILTRES) {
  cat(sprintf("\n-- Filtre: %s --\n", f))
  for (nm in names(LEARNERS)) {
    L <- LEARNERS[[nm]]; col <- paste(nm, f, sep = "."); t0 <- Sys.time()
    X <- if (L$dades == "num") Xn else Xf; Xte <- if (L$dades == "num") Xn_te else Xf_te
    una <- function(tr) { te <- setdiff(seq_len(n), tr); F <- filtra(f, y[tr]); i <- tr[F$i]
      list(te = te, p = L$prediu(L$ajusta(X[i, , drop = FALSE], F$y), X[te, , drop = FALSE])) }
    res <- if (L$paral) par_cores(folds, una) else lapply(folds, una)
    for (r in res) { if (inherits(r, "try-error")) stop(r); O[r$te, col] <- r$p }
    F <- filtra(f, y); Tt[, col] <- L$prediu(L$ajusta(X[F$i, , drop = FALSE], F$y), Xte)
    cat(sprintf("%-10s RMSE OOF: %7.2f  [%.0f s]\n", nm, rmse(y, O[, col]), as.numeric(difftime(Sys.time(), t0, units = "secs"))))
  }
}
O <- pmax(O, y_min); Tt <- pmax(Tt, y_min)
saveRDS(list(O = O, Tt = Tt, graella_svr = graella_svr, svr_best = svr_best), F_OOF)
} else {
  k <- readRDS(F_OOF); O <- k$O; Tt <- k$Tt; graella_svr <- k$graella_svr; svr_best <- k$svr_best
  cat("\nOOF i prediccions de test reutilitzats de", F_OOF, "\n")
}
noms <- colnames(O)

## 5. SuperLearners (NNLS amb CV niada) i regles finals ----------------------------------
tr0 <- read.csv(file.path(DIR_DADES, "train.csv"), stringsAsFactors = FALSE, fileEncoding = "UTF-8")
te0 <- read.csv(file.path(DIR_DADES, "test.csv"),  stringsAsFactors = FALSE, fileEncoding = "UTF-8")
cols0 <- setdiff(names(te0), "ID")
clau_tr <- do.call(paste, c(tr0[, cols0], sep = "\r")); clau_te <- do.call(paste, c(te0[, cols0], sep = "\r"))
dup_oof <- rep(NA_real_, n)                         # regla de duplicats validada leave-one-out dins de cada grup
for (g in split(seq_len(n), clau_tr)) if (length(g) > 1) for (i in g) dup_oof[i] <- mean(y[setdiff(g, i)])
dup_test <- unname(tapply(y, clau_tr, mean)[clau_te])
regles <- function(p, dup) pmax(ifelse(is.na(dup), p, dup), y_min)

sl_cv <- function(cols) { p <- numeric(n)
  for (tr in folds) { te <- setdiff(seq_len(n), tr); w <- nnls::nnls(O[tr, cols, drop = FALSE], y[tr])$x
    p[te] <- O[te, cols, drop = FALSE] %*% w }
  regles(p, dup_oof) }
extrems <- y > quantile(y, .99)                     # l'1% de viatges més cars del train
candidats <- c(setNames(lapply(FILTRES, function(f) grep(paste0("[.]", f, "$"), noms, value = TRUE)), paste("SL filtre", FILTRES)),
               list("SL sense filtre ni SVR" = setdiff(grep("[.]sense$", noms, value = TRUE), "svr_log.sense"),
                    "SL amb tot (tots els filtres)" = noms))
P_sl <- sapply(candidats, sl_cv)
comp <- data.frame(ensemble = names(candidats), columnes = lengths(candidats),
                   rmse_cv = apply(P_sl, 2, rmse, obs = y),
                   rmse_1pct_mes_cars = apply(P_sl, 2, function(p) rmse(y[extrems], p[extrems])),
                   rmse_resta = apply(P_sl, 2, function(p) rmse(y[!extrems], p[!extrems])), row.names = NULL)
cat("\nSuperLearners (CV niada, amb regla de duplicats i límit inferior):\n")
print(data.frame(comp[1:2], round(comp[-(1:2)], 2)), row.names = FALSE)
millor <- comp$ensemble[which.min(comp$rmse_cv)]
cols <- candidats[[millor]]
w <- setNames(nnls::nnls(O[, cols, drop = FALSE], y)$x, cols)
cat(sprintf("\nEnsemble final: %s (RMSE CV %.2f). Pesos:\n", millor, min(comp$rmse_cv))); print(round(w[w > 0], 3))
p_oof_final <- P_sl[, millor]
p_test <- regles(as.vector(Tt[, cols, drop = FALSE] %*% w), dup_test)

## 6. Rang, mitjana i variabilitat: real vs predit ------------------------------------------
taula_preus <- rbind(taula_preus, "Predit OOF (ensemble final)" = descriu(p_oof_final),
                     "Predit test (ensemble final)" = descriu(p_test))
cat("\nRang, mitjana i variabilitat: despesa real (train) vs prediccions de l'ensemble final:\n")
print(round(taula_preus[c("Tots els viatges", "Predit OOF (ensemble final)", "Predit test (ensemble final)"), ], 1))
write.csv(round(taula_preus, 2), file.path(DIR_SL, "rang_preus.csv"))
png(file.path(DIR_SL, "rang_preus.png"), width = 1500, height = 800, res = 130)
par(mfrow = c(1, 2), mar = c(4.5, 4.5, 3, 1))
br <- seq(log10(min(c(y, p_test)) * .95), log10(max(c(y, p_test)) * 1.05), length.out = 50)
hist(log10(y), breaks = br, freq = FALSE, col = adjustcolor("#08519c", .45), border = "white", xaxt = "n",
     xlab = "Despesa (EUR, escala log)", ylab = "Densitat", main = "Despesa real (train) vs predita (test)")
hist(log10(p_test), breaks = br, freq = FALSE, col = adjustcolor("#cb181d", .4), border = "white", add = TRUE)
axis(1, log10(c(10, 30, 100, 300, 1000, 3000)), c("10", "30", "100", "300", "1.000", "3.000"))
abline(v = log10(c(mean(y), median(y))), lty = c(1, 2), lwd = 2, col = "#08519c")
legend("topleft", c("real (train)", "predit (test)", "mitjana real", "mediana real"), bty = "n", cex = .85,
       fill = c(adjustcolor("#08519c", .45), adjustcolor("#cb181d", .4), NA, NA), border = NA,
       lty = c(NA, NA, 1, 2), lwd = 2, col = c(NA, NA, "#08519c", "#08519c"))
boxplot(list("Real (train)" = y, "Predit OOF" = p_oof_final, "Predit test" = p_test), log = "y",
        col = c("#9ecae1", "#fcbba1", "#fcbba1"), ylab = "EUR (escala log)", main = "Rang i variabilitat")
points(1:3, c(mean(y), mean(p_oof_final), mean(p_test)), pch = 18, cex = 1.6, col = "black")
invisible(dev.off())

## 7. Sortides -------------------------------------------------------------------------------
cat("\nResum de les prediccions de test:\n"); print(summary(p_test))
escriure_submission(te0$ID, p_test, "submission_superlearner_final.csv")
saveRDS(list(taula_preus = taula_preus, filtres = FILTRES, graella_svr = graella_svr, svr_best = svr_best,
             oof = O, test = Tt, comparacio = comp, ensemble_final = millor, pesos = w,
             rmse_final = rmse(y, p_oof_final), oof_final = p_oof_final, pred_test = p_test),
        file.path(DIR_SL, "superlearner_final.rds"))
cat(sprintf("\nTemps total: %.1f min\n", as.numeric(difftime(Sys.time(), t_inici, units = "mins"))))
