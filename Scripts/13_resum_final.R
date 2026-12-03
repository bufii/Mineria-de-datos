# ==============================================================================
#  13_resum_final.R  -  Mitjana i variància de l'RMSE de cada model
# ------------------------------------------------------------------------------
#  No entrena res: llegeix les prediccions fora de fold (OOF) dels scripts 02-12 i
#  calcula l'RMSE de cada un dels 10 folds per grups de 01. Així tots els models es
#  mesuren sobre els mateixos grups de viatges. Escriu les taules i figures del model
#  final per a l'informe i un JSON per a la presentació.
# ==============================================================================
local({
  a <- grep("^--file=", commandArgs(FALSE), value = TRUE)
  d <- if (length(a)) dirname(normalizePath(gsub("~+~", " ", sub("^--file=", "", a[1]), fixed = TRUE))) else
    if (requireNamespace("rstudioapi", quietly = TRUE) && rstudioapi::isAvailable())
      dirname(rstudioapi::getActiveDocumentContext()$path) else getwd()
  assign("DIR_SCRIPTS", d, envir = globalenv())
})
source(file.path(DIR_SCRIPTS, "00_funcions_comunes.R"), encoding = "UTF-8")
D <- carregar_dades(); y <- D$y
DIR_INF <- file.path(DIR_DADES, "informe_models")
val <- lapply(D$particions$folds_complet, function(tr) setdiff(seq_along(y), tr))
stopifnot(length(val) == 10, all(sort(unlist(val)) == seq_along(y)))

llegeix <- function(f, camp) readRDS(file.path(DIR_RES, f))[[camp]]
P <- list("CART" = llegeix("cart.rds", "oof"), "KNN ponderat" = llegeix("knn.rds", "oof"),
  "Bagging" = llegeix("bagging.rds", "oof"), "Random Forest" = llegeix("random_forest.rds", "oof"),
  "GBM" = llegeix("gbm.rds", "oof"), "XGBoost" = llegeix("xgb_arrel.rds", "oof"),
  "Ensemble (07)" = llegeix("ensemble.rds", "oof_final"),
  "SuperLearner (09)" = llegeix("superlearner/superlearner_final.rds", "oof_final"),
  "Boosting + SVR (11)" = llegeix("boosting_sl.rds", "oof_final"),
  "Boosting + filtre (12)" = llegeix("filtre_extrems.rds", "oof_final"))
F <- sapply(P, function(p) sapply(val, function(i) rmse(y[i], p[i])))     # 10 folds x models
R <- data.frame(model = names(P), rmse = sapply(P, rmse, obs = y), mitjana = colMeans(F), variancia = apply(F, 2, var),
                sd = apply(F, 2, sd), mae = sapply(P, function(p) mean(abs(y - p))),
                r2 = sapply(P, function(p) 1 - sum((y - p)^2) / sum((y - mean(y))^2)), row.names = NULL)
options(width = 150); print(data.frame(R[1], round(R[-1], 3)), row.names = FALSE)
write.csv(R, file.path(DIR_RES, "resum_final.csv"), row.names = FALSE)

# Taula LaTeX
n1 <- function(x, d = 1) formatC(x, format = "f", digits = d, decimal.mark = ",")
writeLines(c("\\begin{tabular}{lrrrrr}", "\\toprule",
  "Model & RMSE global & Mitjana folds & Variància & Desv. típica & MAE \\\\ \\midrule",
  sprintf("%s & %s & %s & %s & %s & %s \\\\", R$model, n1(R$rmse), n1(R$mitjana), n1(R$variancia, 0), n1(R$sd), n1(R$mae)),
  "\\bottomrule", "\\end{tabular}"), file.path(DIR_INF, "taules", "taula_resum_final.tex"), useBytes = TRUE)

# Figura: mitjana +- desviació típica de cada model
pdf(file.path(DIR_INF, "figures", "fig_resum_final.pdf"), width = 8.5, height = 4.4)
par(mar = c(4.2, 11, 1, 1)); k <- rev(seq_len(nrow(R)))
plot(R$mitjana, k, xlim = range(R$mitjana - R$sd, R$mitjana + R$sd), yaxt = "n", pch = 19, cex = 1.2, col = "#08519c",
     xlab = "RMSE per fold (euros): mitjana i desviació típica", ylab = "")
segments(R$mitjana - R$sd, k, R$mitjana + R$sd, k, lwd = 2, col = "#6baed6"); points(R$mitjana, k, pch = 19, cex = 1.2, col = "#08519c")
axis(2, k, R$model, las = 1, cex.axis = .85); invisible(dev.off())

# Perfil dels viatges cars (train), per justificar el filtre
dst <- aggregate(y, list(desti = D$train$PAISDEST), function(v) c(n = length(v), mitjana = mean(v)))
al <- readRDS(file.path(DIR_RES, "filtre_extrems.rds"))$alarma_train
w <- readRDS(file.path(DIR_RES, "boosting_sl.rds"))$pesos
mil <- function(x) formatC(round(x), big.mark = ".", decimal.mark = ",", format = "d")
top1 <- y >= quantile(y, .99)
# Outliers amb la regla |z| > 3 (lab 02_deteccioOutliers.R): quin perfil tenen?
out <- abs(y - mean(y)) / sd(y) > 3; pct <- function(v) formatC(100 * mean(v), format = "f", digits = 0)
inter <- D$train$PAISDEST %in% c("América", "Resto del mundo"); avio <- D$train$TRANSPRIN == "Transporte aéreo"
pag <- D$train$ALOJA_MERCAT == 1; nits <- D$train$NPERNOC >= 14
cat(sprintf("Outliers: %d (%s%%). Amb el perfil del filtre: %s%%\n", sum(out), pct(out), pct(out[al])))
# La dispersió de l'error creix com la despesa? (pendent 1 en log = proporcional)
p11 <- P[["Boosting + SVR (11)"]]; dec <- cut(p11, quantile(p11, 0:10 / 10), include.lowest = TRUE)
pend <- coef(lm(log(tapply(y - p11, dec, sd)) ~ log(tapply(y, dec, mean))))[2]
m <- function(nom, v) sprintf("\\newcommand{\\%s}{%s}", nom, v)
res <- function(i) R[match(i, R$model), ]
b <- res("Boosting + SVR (11)"); f <- res("Boosting + filtre (12)")
writeLines(c(m("NOut", sum(out)), m("PctOut", pct(out)), m("PctOutAlarma", pct(out[al])), m("PctOutInter", pct(inter[out])),
  m("PctOutAvio", pct(avio[out])), m("PctOutNits", pct(nits[out])), m("PctOutPag", pct(pag[out])), m("PendentLog", n1(pend, 2)),
  m("BstRMSE", n1(b$rmse)), m("BstMAE", n1(b$mae)), m("BstMitj", n1(b$mitjana)), m("BstVar", n1(b$variancia, 0)), m("BstSD", n1(b$sd)),
  m("FilRMSE", n1(f$rmse)), m("FilMitj", n1(f$mitjana)), m("FilVar", n1(f$variancia, 0)), m("FilSD", n1(f$sd)),
  m("NAlarma", sum(al)), m("MitjAlarma", mil(mean(y[al]))), m("MitjResta", mil(mean(y[!al]))),
  m("MitjAmerica", mil(mean(y[D$train$PAISDEST == "América"]))), m("MitjMon", mil(mean(y[D$train$PAISDEST == "Resto del mundo"]))),
  m("MitjEspanya", mil(mean(y[D$train$PAISDEST == "España"]))), m("CVdespesa", n1(100 * sd(y) / mean(y), 0)),
  m("PctErrTop", n1(100 * sum((y - P[["Boosting + SVR (11)"]])[top1]^2) / sum((y - P[["Boosting + SVR (11)"]])^2), 0))),
  file.path(DIR_INF, "taules", "valors_final.tex"), useBytes = TRUE)
js <- function(d) paste0("[", paste(apply(d, 1, function(r) sprintf('{"m":"%s","rmse":%s,"mit":%s,"var":%s,"sd":%s,"mae":%s}',
  r[1], r[2], r[3], r[4], r[5], r[6])), collapse = ","), "]")
Rj <- data.frame(R$model, lapply(R[c("rmse", "mitjana", "variancia", "sd", "mae")], function(v) trimws(format(round(v, 1), nsmall = 1))))
writeLines(sprintf('{"models":%s,"pesos":{%s}}', js(Rj), paste(sprintf('"%s":%.3f', names(w), w), collapse = ",")),
           file.path(DIR_RES, "resum_final.json"), useBytes = TRUE)
