# ==============================================================================
#  11_boosting_superlearner.R  -  Boosting optimitzat + SuperLearner (tot en un)
# ------------------------------------------------------------------------------
#  Aquest script va sol: no cal executar 02-10. Només llegeix train.csv, test.csv
#  i les dades preprocessades de 01 (si no hi són, executa 01 ell mateix) i escriu
#  directament la submission.
#
#  1. Variables noves: ingressos, freqüències, mitjana de la despesa per categoria
#     i despesa dels viatges més semblants (KNN, Tema 5). Les que fan servir la
#     despesa es calculen DINS de cada fold, sense veure els viatges que s'avaluen.
#  2. Boosting (Tema 8, Boosting-Mejorado.R): XGBoost amb la despesa en brut,
#     arrel, arrel cúbica i log (3 configuracions cadascun) i un GBM. Els
#     hiperparàmetres surten d'una cerca aleatòria de 150 configuracions per CV.
#  3. SuperLearner (Tema 8, SuperLearners.R): combinem els boostings amb una SVR
#     (apunts, capítol 8), que s'equivoca en viatges diferents que els arbres. Els
#     pesos surten d'un NNLS i s'avaluen amb CV niada.
#  4. Regles finals: viatges bessons i límit inferior.
#  5. Viatges de perfil extrem: provem si un segon model, ajustat només amb els
#     viatges més cars i capaç d'extrapolar, els prediu millor.
#
#  Validació: 5 folds per grups, amb una partició que no s'ha fet servir per triar
#  els hiperparàmetres. Com a tots els scripts, només es fan servir train i test.
#  Sortida: submissions/submission_boosting.csv i resultats_models/boosting_sl.rds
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
suppressPackageStartupMessages({ library(parallel); library(nnls) })
t_inici <- Sys.time()

# Model de viatges extrems: "auto" = només s'aplica si la CV demostra que millora;
# "si" = s'aplica sempre; "no" = no s'aplica mai.
APLICA_EXTREMS <- Sys.getenv("APLICA_EXTREMS", "auto")
N_LLAVORS <- 2                                       # llavors per configuració d'XGBoost

if (!file.exists(file.path(DIR_DADES, "dades_preprocessades.rds"))) {
  cat("No hi ha dades preprocessades: executem 01_preprocessing.R ...\n")
  stopifnot(system2(file.path(R.home("bin"), "Rscript"), shQuote(file.path(DIR_SCRIPTS, "01_preprocessing.R"))) == 0)
}
D <- carregar_dades(); y <- D$y; n <- D$n; n_te <- nrow(D$test); y_min <- min(y)

## 1. Variables ------------------------------------------------------------------------
titol("1. VARIABLES")
llegeix <- function(f) { d <- read.csv(file.path(DIR_DADES, f), stringsAsFactors = FALSE, fileEncoding = "UTF-8"); d[is.na(d)] <- ""; d }
tr0 <- llegeix("train.csv"); te0 <- llegeix("test.csv")
stopifnot(identical(te0$ID, D$id_test), all(abs(tr0$GASTOFI_TOTAL - y) < 1e-8))

# Viatges bessons: idèntics en tot menys en TIPOVIAJ. Al train, el 99% d'aquests
# grups té exactament la mateixa despesa (és el mateix viatge repetit).
cols <- setdiff(names(te0), c("ID", "TIPOVIAJ"))
clau <- function(d) do.call(paste, c(d[cols], sep = "\r"))
clau_tr <- clau(tr0); grup <- as.integer(factor(clau_tr))
dup_oof <- rep(NA_real_, n)                          # validat deixant-ne un fora dins de cada grup
for (i in split(seq_len(n), grup)) if (length(i) > 1) for (j in i) dup_oof[j] <- mean(y[setdiff(i, j)])
dup_te <- unname(tapply(y, clau_tr, mean)[clau(te0)])
regles <- function(p, dup) pmax(ifelse(is.na(dup), p, dup), y_min)

v <- D$vars_x; tot <- rbind(D$train[, v], D$test[, v]); es_tr <- seq_len(n)
enganxa <- function(...) paste(..., sep = "|")
freq <- function(k) { f <- table(k[es_tr]); r <- as.numeric(f[k]); r[is.na(r)] <- 0   # quants viatges de train
  r + (seq_along(k) > n) }                                                            # (comptant el propi)
noves <- with(tot, { estr <- as.integer(CCAADEST == "Extranjero")
  cbind(INGR_PERS = INGR_HOG_ORD / sqrt(MH), INGR_ESTR = INGR_HOG_ORD * estr, INGR_NITS = INGR_HOG_ORD * NPERNOC,
        F_PROV = freq(as.character(PROVDEST)), F_RUTA = freq(enganxa(CCAA_RESIDENCIA, CCAADEST)),
        F_ALOTR = freq(enganxa(ALOJAPRIN, TRANSPRIN))) })
X <- rbind(as.matrix(D$train_num), as.matrix(D$test_num)); storage.mode(X) <- "double"
X_base <- X; X <- cbind(X, noves)
# Categories on té sentit mirar la despesa mitjana (per nit)
K <- with(tot, sapply(list(PROVDEST, enganxa(PAISDEST, TRANSPRIN), enganxa(ALOJAPRIN, TRANSPRIN),
  enganxa(CCAA_RESIDENCIA, CCAADEST), enganxa(MOTIV, PAISDEST), enganxa(PAQUETE, ALOJAPRIN, NESTR_PPAL),
  enganxa(ANT_TRANSP, RESERV_TRANSP)), function(k) as.integer(factor(k))))
cat(sprintf("%d viatges de train i %d de test | %d variables + %d dependents de la despesa\n", n, n_te, ncol(X), ncol(K) + 3))
cat(sprintf("Viatges de test amb un bessó al train: %d\n", sum(!is.na(dup_te))))

# Variables que fan servir la despesa: b = files amb despesa coneguda, a = files a omplir.
var_despesa <- function(b, a, z, w) {
  mitj <- sapply(seq_len(ncol(K)), function(j) {     # mitjana suavitzada (15 viatges "virtuals" amb la mitjana global)
    s <- rowsum(cbind(z[b], 1), K[b, j]); i <- match(K[a, j], as.integer(rownames(s)))
    s <- s[i, , drop = FALSE]; s[is.na(s)] <- 0; (s[, 1] + 15 * mean(z[b])) / (s[, 2] + 15) })
  mu <- colMeans(X_base[b, names(w)]); e <- w / pmax(apply(X_base[b, names(w)], 2, sd), 1e-6)
  A <- t((t(X_base[a, names(w)]) - mu) * e); B <- t((t(X_base[b, names(w)]) - mu) * e)
  d2 <- outer(rowSums(A^2), rowSums(B^2), "+") - 2 * tcrossprod(A, B)
  vei <- t(apply(d2, 1, function(r) { o <- order(r)[1:15]; c(mean(z[b][o[1:5]]), mean(z[b][o]), sqrt(max(r[o[1]], 0))) }))
  cbind(mitj, vei)
}
# Matrius finals per entrenar amb 'tr' i predir 'te' (índexs de files de X)
prepara <- function(tr, te) {
  z <- rep(NA_real_, nrow(X)); z[tr] <- log(y[tr] / tot$NPERNOC[tr]^0.75)
  m <- xgb.train(params = list(eta = 0.05, max_depth = 5, colsample_bytree = 0.5, objective = "reg:squarederror",
                               nthread = 1, seed = 1), data = xgb.DMatrix(X_base[tr, ], label = z[tr]), nrounds = 200, verbose = 0)
  im <- xgb.importance(model = m); w <- setNames(sqrt(im$Gain), im$Feature)      # què pesa més a la distància
  B <- var_despesa(tr, te, z, w)
  set.seed(7); g <- unique(grup[tr]); f <- sample(rep(1:8, length.out = length(g)))[match(grup[tr], g)]
  A <- matrix(NA_real_, length(tr), ncol(B))         # a l'entrenament, 8 folds interns
  for (h in 1:8) A[f == h, ] <- var_despesa(tr[f != h], tr[f == h], z, w)
  colnames(A) <- colnames(B) <- c(paste0("MITJ", seq_len(ncol(K))), "KNN5", "KNN15", "KNN_DIST")
  list(A = cbind(X[tr, ], A), B = cbind(X[te, ], B))
}

## 2. Models base ------------------------------------------------------------------------
TR <- list(brut = list(identity, identity), arrel = list(sqrt, function(z) pmax(z, 0)^2),
           cubica = list(function(u) u^(1/3), function(z) pmax(z, 0)^3), log = list(log, exp))
cfg <- function(nr, eta, dep, mcw, sub, col, node, lambda, alpha = 0) list(nr = nr, p = list(eta = eta, max_depth = dep,
  min_child_weight = mcw, subsample = sub, colsample_bytree = col, colsample_bynode = node, lambda = lambda, alpha = alpha))
XGB <- list(                                         # les 3 millors configuracions de cada transformació
  brut   = list(cfg(2000, .02,  4, 10, .95, .3,  1, 1, 1), cfg(2000, .02,  6,  3, .50, .7,  1, 5), cfg(800,  .03, 5, 10, .50, .7,  1,  1, 1)),
  arrel  = list(cfg(2000, .02,  5,  1, .80, .3, .5, 1),    cfg(2000, .03,  3, 10, .80, .5, .5, 0), cfg(2000, .02, 6,  3, .65, .3,  1,  0)),
  cubica = list(cfg(2000, .03,  3, 10, .80, .3,  1, 5),    cfg(2000, .015, 3, 10, .65, .3, .5, 1), cfg(2000, .03, 4, 10, .80, .7, .5, 20)),
  log    = list(cfg(2000, .015, 4,  5, .95, .3, .5, 1),    cfg(2000, .03,  5, 10, .80, .2,  1, 5), cfg(2000, .02, 4,  5, .65, .7,  1,  0)))
xgb_fp <- function(nm, k, yy) rowMeans(sapply(XGB[[nm]], function(c) rowMeans(sapply(seq_len(N_LLAVORS), function(s) {
  m <- xgb.train(params = c(c$p, objective = "reg:squarederror", nthread = 1, seed = s),
                 data = xgb.DMatrix(k$A, label = TR[[nm]][[1]](yy)), nrounds = c$nr, verbose = 0)
  TR[[nm]][[2]](predict(m, xgb.DMatrix(k$B))) }))))
gbm_fp <- function(tr, te) { set.seed(SEED)
  m <- suppressWarnings(gbm(.y ~ ., data = data.frame(tot[tr, ], .y = y[tr]), distribution = "gaussian", n.trees = 1500,
                            interaction.depth = 7, shrinkage = 0.05, n.minobsinnode = 5, bag.fraction = 0.8, keep.data = FALSE))
  predict(m, tot[te, ], n.trees = 1500) }
svr_fp <- function(k, yy) {                          # les columnes 0/1 no s'estandarditzen (com a 09)
  bin <- apply(k$A, 2, function(u) all(u %in% 0:1)); mu <- colMeans(k$A); s <- apply(k$A, 2, sd)
  mu[bin] <- 0; s[bin | s == 0] <- 1
  m <- ksvm(scale(k$A, mu, s), log(yy), type = "eps-svr", kernel = "rbfdot", kpar = list(sigma = 0.003), C = 6,
            epsilon = 0.1, scaled = FALSE)
  exp(as.vector(predict(m, scale(k$B, mu, s)))) }
tots_els_models <- function(tr, te) { k <- prepara(tr, te); yy <- y[tr]
  cbind(sapply(paste0("xgb_", names(XGB)), function(nm) xgb_fp(sub("xgb_", "", nm), k, yy)), gbm_brut = gbm_fp(tr, te), svr_log = svr_fp(k, yy)) }

## 3. Prediccions fora de fold i de test (en paral·lel: 5 folds + model final) --------------
titol("2. MODELS BASE (5 folds per grups)")
set.seed(2026); g <- unique(grup); fold <- sample(rep(1:5, length.out = length(g)))[match(grup, g)]
tasques <- c(lapply(1:5, function(f) list(tr = which(fold != f), te = which(fold == f))), list(list(tr = es_tr, te = n + seq_len(n_te))))
cl <- makeCluster(min(6, max(1, detectCores() - 2)))
clusterExport(cl, c("X", "X_base", "K", "tot", "y", "grup", "TR", "XGB", "N_LLAVORS", "SEED", "var_despesa", "prepara",
                    "xgb_fp", "gbm_fp", "svr_fp", "tots_els_models"))
invisible(clusterEvalQ(cl, suppressPackageStartupMessages({ library(xgboost); library(gbm); library(kernlab) })))
R <- clusterApplyLB(cl, tasques, function(t) tots_els_models(t$tr, t$te)); stopCluster(cl)
O <- matrix(NA_real_, n, ncol(R[[1]]), dimnames = list(NULL, colnames(R[[1]])))
for (f in 1:5) O[fold == f, ] <- R[[f]]
O <- pmax(O, y_min); Tt <- pmax(R[[6]], y_min)
rmse_base <- apply(O, 2, function(p) rmse(y, regles(p, dup_oof)))
print(round(sort(rmse_base), 2))

## 4. SuperLearner (NNLS amb CV niada) ----------------------------------------------------
titol("3. SUPERLEARNER")
p_cv <- numeric(n)
for (f in 1:5) p_cv[fold == f] <- O[fold == f, ] %*% nnls(O[fold != f, ], y[fold != f])$x
p_cv <- regles(p_cv, dup_oof)
w <- setNames(nnls(O, y)$x, colnames(O)); p_te <- regles(as.vector(Tt %*% w), dup_te)
rmse_sl <- rmse(y, p_cv)
cat("Pesos:\n"); print(round(w, 3))
cat(sprintf("\nRMSE de CV del SuperLearner: %.2f  (millor model sol: %.2f)\n", rmse_sl, min(rmse_base)))
caos <- y > quantile(y, 0.99)
cat(sprintf("RMSE de l'1%% de viatges més cars: %.0f | de la resta: %.1f\n", rmse(y[caos], p_cv[caos]), rmse(y[!caos], p_cv[!caos])))

## 5. Viatges de perfil extrem: segon model ------------------------------------------------
# Un arbre no pot predir gaire per sobre del que ha vist. Per això, als viatges de
# perfil extrem (predicció per sobre d'un llindar) provem un segon model ajustat
# només amb viatges d'aquest perfil i que sí que pot extrapolar. El llindar i el
# tipus de model surten del train; s'aplica igual a tots els viatges que el superen.
titol("4. VIATGES DE PERFIL EXTREM")
ESP <- list(factor = function(d, p) p * sum(d$y * d$p) / sum(d$p^2),
            recta  = function(d, p) predict(lm(y ~ p, d), data.frame(p = p)),
            loglineal = function(d, p) { m <- lm(log(y) ~ log(p), d); exp(predict(m, data.frame(p = p))) * mean(exp(resid(m))) })
LLINDARS <- c(2000, 2500, 3000, 3500)
extrem <- function(p, dup, t) p > t & is.na(dup)
prova <- expand.grid(model = names(ESP), llindar = LLINDARS, stringsAsFactors = FALSE)
Q <- sapply(seq_len(nrow(prova)), function(i) { q <- p_cv; t <- prova$llindar[i]; e <- extrem(p_cv, dup_oof, t)
  for (f in 1:5) { te <- e & fold == f; tr <- e & fold != f
    if (any(te)) q[te] <- ESP[[prova$model[i]]](data.frame(y = y[tr], p = p_cv[tr]), p_cv[te]) }
  q })
prova$viatges_train <- sapply(prova$llindar, function(t) sum(extrem(p_cv, dup_oof, t)))
prova$rmse_cv <- apply(Q, 2, rmse, obs = y); prova$canvi <- prova$rmse_cv - rmse_sl
print(data.frame(prova[1:3], round(prova[4:5], 2)), row.names = FALSE)
b <- which.min(prova$rmse_cv)
set.seed(SEED); dif <- replicate(2000, { i <- sample(n, replace = TRUE); rmse(y[i], Q[i, b]) - rmse(y[i], p_cv[i]) })
ic <- quantile(dif, c(.025, .975))
cat(sprintf("\nMillor opció: %s amb llindar %d | canvi d'RMSE %+.2f, IC 95%% [%+.2f, %+.2f]\n", prova$model[b], prova$llindar[b], prova$canvi[b], ic[1], ic[2]))
aplica <- APLICA_EXTREMS == "si" || (APLICA_EXTREMS == "auto" && ic[2] < 0)
if (aplica) {
  e <- extrem(p_cv, dup_oof, prova$llindar[b]); e_te <- extrem(p_te, dup_te, prova$llindar[b])
  p_te[e_te] <- ESP[[prova$model[b]]](data.frame(y = y[e], p = p_cv[e]), p_te[e_te])
  cat(sprintf("S'aplica el segon model a %d viatges de test.\n", sum(e_te)))
} else cat("La CV no demostra cap millora: es manté la predicció del SuperLearner.\n")
rmse_final <- if (aplica) prova$rmse_cv[b] else rmse_sl

## 6. Submission -----------------------------------------------------------------------------
titol("5. SUBMISSION")
print(summary(p_te))
escriure_submission(te0$ID, p_te, "submission_boosting.csv")
saveRDS(list(oof = O, test = Tt, pesos = w, rmse_base = rmse_base, rmse_sl = rmse_sl, extrems = prova, extrems_ic = ic,
             extrems_aplicat = aplica, rmse_final = rmse_final, oof_final = if (aplica) Q[, b] else p_cv, pred_test = p_te, fold = fold),
        file.path(DIR_RES, "boosting_sl.rds"))
cat(sprintf("\n>>> RMSE de CV: %.2f euros | temps total: %.1f min\n", rmse_final, as.numeric(difftime(Sys.time(), t_inici, units = "mins"))))
