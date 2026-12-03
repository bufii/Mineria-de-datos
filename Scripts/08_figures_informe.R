# ==============================================================================
#  08_figures_informe.R  -  Figures i taules per a l'informe en LaTeX
# ------------------------------------------------------------------------------
#  Aquest script no entrena cap model: només llegeix els resultats que han
#  deixat els scripts 01-07 i prepara el material de l'informe
#  ("Dades i explicacions/informe_models/"):
#    - figures/ : gràfics nous (comparació de models, pesos de l'ensemble,
#                 soroll del leaderboard...) + còpia dels PDF de cada model.
#    - taules/  : taules en format LaTeX (booktabs) amb els números reals, així
#                 l'informe sempre quadra amb l'última execució dels scripts.
#  Ordre: executar-lo després de 07_ensemble.R.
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

DIR_INF <- file.path(DIR_DADES, "informe_models")
DIR_FIG <- file.path(DIR_INF, "figures"); DIR_TAU <- file.path(DIR_INF, "taules")
for (d in c(DIR_FIG, DIR_TAU)) dir.create(d, showWarnings = FALSE, recursive = TRUE)

D <- carregar_dades(); y <- D$y
E <- readRDS(file.path(DIR_RES, "ensemble.rds"))
noms_models <- c("knn", "cart", "random_forest", "bagging", "xgb_brut", "xgb_arrel",
                 "xgb_log", "xgb_gamma", "xgb_taxa", "gbm")
# GBM en les altres escales del target (06, secció 5), si existeixen
noms_models <- c(noms_models, intersect(c("gbm_brut", "gbm_arrel", "gbm_log"),
                                        sub("[.]rds$", "", list.files(DIR_RES, pattern = "[.]rds$"))))
M <- setNames(lapply(noms_models, function(m) readRDS(file.path(DIR_RES, paste0(m, ".rds")))), noms_models)

# Noms "bonics" per a taules i gràfics
etiqueta <- c(knn = "KNN ponderat", cart = "CART (rpart)", random_forest = "Random Forest",
              bagging = "Bagging", xgb_brut = "XGBoost (y)", xgb_arrel = "XGBoost (arrel y)",
              xgb_log = "XGBoost (log y)", xgb_gamma = "XGBoost (gamma)",
              xgb_taxa = "XGBoost (despesa/nit)", gbm = "GBM", gbm_brut = "GBM (y)",
              gbm_arrel = "GBM (arrel y)", gbm_log = "GBM (log y)", ensemble = "Ensemble final")
etiqueta_tex <- etiqueta
etiqueta_tex[c("xgb_arrel", "xgb_log", "gbm_arrel", "gbm_log")] <-
  c("XGBoost ($\\sqrt{y}$)", "XGBoost ($\\log y$)", "GBM ($\\sqrt{y}$)", "GBM ($\\log y$)")

# Puntuacions del leaderboard públic de Kaggle (les que ens ha donat la plataforma)
LB <- c(ensemble = 187.58204, gbm = 184.64812)

# Petita ajuda per escriure taules booktabs
escriu_taula <- function(fitxer, capcalera, files, alineacio) {
  linies <- c(sprintf("\\begin{tabular}{%s}", alineacio), "\\toprule",
              paste(capcalera, collapse = " & "), "\\\\ \\midrule",
              paste0(files, " \\\\"), "\\bottomrule", "\\end{tabular}")
  writeLines(linies, file.path(DIR_TAU, fitxer), useBytes = TRUE)
}
f2 <- function(x) ifelse(is.na(x), "--", formatC(x, format = "f", digits = 1, decimal.mark = ","))


# 1. FIGURES DE CONTEXT ========================================================
## 1.1 Distribució del target (per justificar provar log i arrel)
pdf(file.path(DIR_FIG, "fig_target.pdf"), width = 9, height = 3.6)
par(mfrow = c(1, 2), mar = c(4.2, 4.2, 2, 1))
hist(y, breaks = 60, col = "#9ecae1", border = "white", main = "GASTOFI_TOTAL", xlab = "euros")
hist(log(y), breaks = 50, col = "#9ecae1", border = "white", main = "log(GASTOFI_TOTAL)", xlab = "log(euros)")
invisible(dev.off())

## 1.2 Tipus de valors absents (estructurals vs no-resposta vs imputats)
tr0 <- read.csv(file.path(DIR_DADES, "train.csv"), stringsAsFactors = FALSE, fileEncoding = "UTF-8")
te0 <- read.csv(file.path(DIR_DADES, "test.csv"),  stringsAsFactors = FALSE, fileEncoding = "UTF-8")
N_TOT <- nrow(tr0) + nrow(te0)
ms <- D$missings_estructurals
ms <- ms[ms$no_aplica + ms$no_consta > 0, ]
ms$grup <- ifelse(grepl("^ACTI_", ms$variable), "ACTI_* (26 var.)",
                  ifelse(grepl("^VIAJA_", ms$variable), "VIAJA_* (6 var.)", ms$variable))
ms <- aggregate(cbind(no_aplica, no_consta) ~ grup, data = ms, FUN = max)
buit <- function(v) sum(is.na(c(tr0[[v]], te0[[v]])) | c(tr0[[v]], te0[[v]]) == "")
imp <- data.frame(grup = c("GRADO_SATISF", "NIVELEST", "RELAECON"), no_aplica = 0, no_consta = 0,
                  imputat = sapply(c("GRADO_SATISF", "NIVELEST", "RELAECON"), buit))
ms$imputat <- 0
ms$imputat[ms$grup == "SITPROF"] <- buit("NIVELEST")       # els 37 casos sense RELAECON
mm <- rbind(ms, imp[!imp$grup %in% ms$grup, ])
mm <- mm[order(rowSums(mm[, -1])), ]
pdf(file.path(DIR_FIG, "fig_missings.pdf"), width = 9, height = 6)
par(mar = c(4.2, 10, 2, 1))
barplot(t(100 * as.matrix(mm[, c("no_aplica", "no_consta", "imputat")]) / N_TOT), horiz = TRUE, las = 1,
        names.arg = mm$grup, cex.names = .7, col = c("#c6dbef", "#fd8d3c", "#31a354"), border = NA,
        xlab = "% de files (train + test)", main = "Valors absents per variable i tractament")
legend("bottomright", c("Estructural -> 'No aplica'", "No-resposta -> 'No consta'", "Imputat (MICE)"),
       fill = c("#c6dbef", "#fd8d3c", "#31a354"), bty = "n", cex = .8)
invisible(dev.off())


# 2. COMPARACIÓ DE MODELS ======================================================
rs <- E$resum_models
rs <- rbind(rs, data.frame(model = "ensemble", rmse_cv_intern = NA, rmse_train_intern = NA,
                           rmse_test_intern = E$combinacions$rmse_test_intern[E$combinacions$metode == E$metode],
                           rmse_oof = E$rmse_oof_final, sd_folds = NA, mae_oof = mean(abs(y - E$oof_final)),
                           r2_oof = 1 - sum((y - E$oof_final)^2) / sum((y - mean(y))^2)))
rs <- rs[order(rs$rmse_oof, decreasing = TRUE), ]
pdf(file.path(DIR_FIG, "fig_comparacio_models.pdf"), width = 9, height = 5.5)
par(mar = c(4.2, 11, 2, 1))
mat <- t(as.matrix(rs[, c("rmse_train_intern", "rmse_test_intern", "rmse_oof")]))
mat[is.na(mat)] <- 0
barplot(mat, beside = TRUE, horiz = TRUE, las = 1, names.arg = etiqueta[rs$model], cex.names = .75,
        col = c("#bdbdbd", "#6baed6", "#08519c"), border = NA, xlab = "RMSE (euros)",
        main = "Train intern vs test intern vs validació creuada (OOF)", xlim = c(0, 300))
legend("topright", c("Train intern", "Test intern (20%)", "OOF 10-fold"),
       fill = c("#bdbdbd", "#6baed6", "#08519c"), bty = "n", cex = .8)
invisible(dev.off())

## 2.1 Taula de KPIs
rs_t <- rs[order(rs$rmse_oof), ]
escriu_taula("taula_models.tex",
             c("Model", "Train intern", "CV intern", "Test intern", "OOF 10-fold", "sd folds", "MAE OOF", "$R^2$ OOF"),
             sprintf("%s & %s & %s & %s & %s & %s & %s & %s",
                     ifelse(rs_t$model == "ensemble", "\\textbf{Ensemble final}", etiqueta_tex[rs_t$model]),
                     f2(rs_t$rmse_train_intern), f2(rs_t$rmse_cv_intern), f2(rs_t$rmse_test_intern),
                     ifelse(rs_t$model == "ensemble", paste0("\\textbf{", f2(rs_t$rmse_oof), "}"), f2(rs_t$rmse_oof)),
                     f2(rs_t$sd_folds), f2(rs_t$mae_oof),
                     formatC(rs_t$r2_oof, format = "f", digits = 3, decimal.mark = ",")),
             "lrrrrrrr")

## 2.3 Metadades de la base de dades final (per blocs de variables)
meta <- D$metadata[D$metadata$variable != "GASTOFI_TOTAL", ]
bloc <- function(v) {
  if (grepl("^ACTI_", v)) return("Activitats (ACTI\\_*)")
  if (grepl("^VIAJA_", v)) return("Acompanyants (VIAJA\\_*)")
  if (grepl("^PAQ|^PPAL_|PAQ$", v)) return("Paquet turístic")
  if (grepl("^GASTO_", v)) return("Tipus de despesa (GASTO\\_*)")
  if (grepl("^PAGO_", v)) return("Qui paga (PAGO\\_*)")
  if (grepl("^ANT_|^RESERV_", v)) return("Antelació i reserva")
  if (v %in% c("ALOJAPRIN", "NESTR_PPAL")) return("Allotjament")
  if (v %in% c("TRANSPRIN", "LOW_COST", "AVE")) return("Transport")
  if (v %in% c("CCAADEST", "PROVDEST", "PAISDEST", "MOTIV", "TIPOVIAJ", "NPERNOC", "BLOQUE_ETAPAS",
               "GRADO_SATISF", "FIDELIDAD_DEST")) return("Viatge i destí")
  if (meta$origen[meta$variable == v] == "derivada") return("Variables derivades (FE)")
  "Viatger i llar"
}
meta$bloc <- sapply(meta$variable, bloc)
tb <- aggregate(cbind(n = 1, factors = meta$tipus == "factor") ~ bloc, data = meta, FUN = sum)
tb$numeriques <- tb$n - tb$factors
tb <- tb[order(-tb$n), ]
escriu_taula("taula_metadata.tex", c("Bloc de variables", "Variables", "Factors", "Numèriques"),
             c(sprintf("%s & %d & %d & %d", tb$bloc, tb$n, tb$factors, tb$numeriques),
               sprintf("\\midrule \\textbf{Total} & \\textbf{%d} & \\textbf{%d} & \\textbf{%d}",
                       sum(tb$n), sum(tb$factors), sum(tb$numeriques))),
             "lrrr")

## 2.2 Taula d'hiperparàmetres finals
hp <- function(m) {
  p <- M[[m]]$params
  switch(m,
    knn = sprintf("p = %d variables, pesos $\\rho^{%g}$, $k$ = %d, nucli %s", p$p, p$a, p$k,
                  ifelse(p$nucli == "invdist", "$1/d$", "uniforme")),
    cart = sprintf("cp = %.1e, minbucket = %d", p$cp, p$minbucket),
    random_forest = , bagging = sprintf("mtry = %d, min.node.size = %d, %d arbres", p$mtry, p$min.node.size, p$num.trees),
    gbm = , gbm_brut = , gbm_arrel = , gbm_log = sprintf("depth = %d, n.minobsinnode = %d, shrinkage = %g, %d arbres", p$interaction.depth,
                  p$n.minobsinnode, p$shrinkage, p$n.trees),
    sprintf("eta = %g, depth = %d, min\\_child\\_weight = %g, subsample = %g, colsample = %g, $\\lambda$ = %g, %d iter.",
            p$eta, p$max_depth, p$min_child_weight, p$subsample, p$colsample_bytree, p$lambda, p$nrounds))
}
escala <- function(m) {
  p <- M[[m]]$params
  if (!is.null(p$variant)) return(c(brut = "$y$", arrel = "$\\sqrt{y}$", log = "$\\log y$",
                                    gamma = "$y$ (obj. gamma)", taxa = "$y$/nit (pes nits$^2$)")[[p$variant]])
  c(brut = "$y$", arrel = "$\\sqrt{y}$", log = "$\\log y$")[[p$transf]]
}
escriu_taula("taula_hiperparametres.tex", c("Model", "Escala del target", "Hiperparàmetres finals"),
             sprintf("%s & %s & %s", etiqueta_tex[noms_models], sapply(noms_models, escala), sapply(noms_models, hp)),
             "llp{8.6cm}")


# 3. ENSEMBLE ==================================================================
w <- E$pesos[E$pesos > 1e-4]; w <- sort(w)
pdf(file.path(DIR_FIG, "fig_pesos_ensemble.pdf"), width = 8, height = 3.8)
par(mar = c(4.2, 11, 2, 1))
barplot(w, horiz = TRUE, las = 1, names.arg = etiqueta[names(w)], col = "#08519c", border = NA,
        xlab = "Pes (NNLS)", main = "Pesos del model combinat", cex.names = .8, xlim = c(0, max(w) * 1.15))
text(w, seq(0.7, by = 1.2, length.out = length(w)), sprintf("%.2f", w), pos = 4, cex = .8)
invisible(dev.off())

cmb <- E$combinacions
nom_cmb <- c(nnls = "NNLS (pesos $\\geq 0$)", nnls_suma1 = "NNLS normalitzat (suma 1)",
             regressio_lineal = "Regressió lineal (stacking)", mitjana_top3 = "Mitjana dels 3 millors",
             millor_individual = "Millor model individual")
escriu_taula("taula_combinacions.tex", c("Mètode de combinació", "RMSE CV niada", "RMSE test intern"),
             sprintf("%s & %s & %s", nom_cmb[cmb$metode], f2(cmb$rmse_cv_niada), f2(cmb$rmse_test_intern)), "lrr")
escriu_taula("taula_etapes.tex", c("Etapa", "RMSE OOF"),
             sprintf("%s & %s", gsub("Combinació: nnls", "Combinació NNLS", E$etapes$etapa), f2(E$etapes$rmse_oof)), "lr")
dg <- E$diagnostic_trams
escriu_taula("taula_trams.tex", c("Tram de despesa (euros)", "$n$", "RMSE", "Biaix mitjà", "\\% del MSE"),
             sprintf("%s & %d & %s & %s & %s", gsub(">", "$>$", gsub("<", "$<$", rownames(dg))), as.integer(dg$n),
                     f2(dg$rmse), f2(dg$biaix), f2(dg$pct_mse)), "lrrrr")

pdf(file.path(DIR_FIG, "fig_obs_pred_final.pdf"), width = 9, height = 4)
par(mfrow = c(1, 2), mar = c(4.2, 4.2, 2, 1))
lim <- range(c(y, E$oof_final))
plot(E$oof_final, y, pch = 16, cex = .35, col = rgb(8, 81, 156, 60, maxColorValue = 255), xlim = lim, ylim = lim,
     xlab = "Predicció OOF (euros)", ylab = "Observat (euros)", main = "Observat vs predit")
abline(0, 1, col = "red", lwd = 2)
plot(E$oof_final, y - E$oof_final, pch = 16, cex = .35, col = rgb(8, 81, 156, 60, maxColorValue = 255),
     xlab = "Predicció OOF (euros)", ylab = "Residu (euros)", main = "Residus")
abline(h = 0, col = "red", lwd = 2)
invisible(dev.off())


# 4. SOROLL DEL LEADERBOARD ====================================================
# Kaggle calcula el leaderboard públic amb ~50% del test (i el privat, el final, amb
# l'altre ~50%). Simulem molts "tests" d'aquesta mida remostrejant els errors OOF de
# l'ensemble: així veiem quin rang de RMSE és normal esperar només per l'atzar de la mostra.
N_LB <- ceiling(nrow(te0) / 2)   # 755 viatges
set.seed(SEED)
e2_ens <- (y - E$oof_final)^2; e2_gbm <- (y - M$gbm$oof)^2
sim <- t(replicate(5000, { i <- sample(D$n, N_LB, replace = TRUE)
  c(ens = sqrt(mean(e2_ens[i])), dif = sqrt(mean(e2_ens[i])) - sqrt(mean(e2_gbm[i]))) }))
pdf(file.path(DIR_FIG, "fig_soroll_leaderboard.pdf"), width = 9, height = 3.8)
par(mfrow = c(1, 2), mar = c(4.2, 4.2, 2, 1))
hist(sim[, "ens"], breaks = 50, col = "#c6dbef", border = "white", xlab = "RMSE (euros)",
     main = sprintf("RMSE de l'ensemble en tests de %d files (50%%)", N_LB))
abline(v = E$rmse_oof_final, lwd = 2, col = "#08519c"); abline(v = LB[["ensemble"]], lwd = 2, col = "red", lty = 2)
legend("topright", c("Estimació CV", "Leaderboard"), col = c("#08519c", "red"), lty = c(1, 2), lwd = 2, bty = "n", cex = .8)
hist(sim[, "dif"], breaks = 50, col = "#c6dbef", border = "white", xlab = "RMSE ensemble - RMSE GBM",
     main = "Diferència ensemble - GBM")
abline(v = 0, col = "grey40"); abline(v = LB[["ensemble"]] - LB[["gbm"]], lwd = 2, col = "red", lty = 2)
invisible(dev.off())
soroll <- list(ic95 = quantile(sim[, "ens"], c(.025, .975)), p_lb = mean(sim[, "ens"] >= LB[["ensemble"]]),
               dif_mitjana = mean(sim[, "dif"]), dif_sd = sd(sim[, "dif"]),
               p_dif = mean(sim[, "dif"] >= LB[["ensemble"]] - LB[["gbm"]]))
# Valors que es fan servir dins del text de l'informe (amb coma decimal, com toca en català)
macro <- function(nom, x, dig = 1) sprintf("\\newcommand{\\%s}{%s}", nom, formatC(x, format = "f", digits = dig, decimal.mark = ","))
writeLines(c(macro("ICbaix", soroll$ic95[1]), macro("ICalt", soroll$ic95[2]), macro("PLB", 100 * soroll$p_lb),
             macro("DifMitjana", abs(soroll$dif_mitjana)), macro("DifSD", soroll$dif_sd),
             macro("PDif", 100 * soroll$p_dif), macro("RMSEfinal", E$rmse_oof_final),
             macro("RMSEgbm", M$gbm$rmse_oof), macro("LBens", LB[["ensemble"]], 2), macro("LBgbm", LB[["gbm"]], 2),
             # KPIs de negoci del model final (prediccions OOF): fins a quin punt l'error és "acceptable"
             macro("PctErrCent", 100 * mean(abs(y - E$oof_final) < 100)),
             macro("PctErrRel", 100 * mean(abs(y - E$oof_final) / y < 0.25)),
             macro("MAEfinal", mean(abs(y - E$oof_final))),
             macro("RMSEcars", rmse(y[y > 1000], E$oof_final[y > 1000])),
             # Mida de cada meitat del test i error únic que bastaria per passar de la CV al leaderboard
             sprintf("\\newcommand{\\NLB}{%s}", format(N_LB, big.mark = ".")),
             # Particions per grups i regla de duplicats
             sprintf("\\newcommand{\\NTrainIntern}{%s}", format(length(D$it), big.mark = ".")),
             sprintf("\\newcommand{\\NTestIntern}{%s}", format(length(D$ho), big.mark = ".")),
             sprintf("\\newcommand{\\NBessons}{%d}", E$regla_dup$n_train),
             sprintf("\\newcommand{\\NGrupsBessons}{%d}", E$regla_dup$n_grups),
             sprintf("\\newcommand{\\NTestBessons}{%d}", E$regla_dup$n_test),
             macro("RegleMAE", E$regla_dup$mae, 2),
             macro("RMSEmillor", E$etapes$rmse_oof[1]), macro("RMSEcomb", E$etapes$rmse_oof[2]),
             macro("ErrUnic", sqrt(N_LB * (LB[["ensemble"]]^2 - E$rmse_oof_final^2)), 0)),
           file.path(DIR_TAU, "valors.tex"))


# 5. CÒPIA DELS GRÀFICS DE CADA SCRIPT =========================================
invisible(file.copy(file.path(DIR_RES, c("knn_grafics.pdf", "cart_grafics.pdf", "random_forest_grafics.pdf",
                               "xgboost_grafics.pdf", "gbm_grafics.pdf", "ensemble_grafics.pdf")),
          DIR_FIG, overwrite = TRUE))
invisible(file.copy(file.path(DIR_DADES, "informe_preprocessing.pdf"), DIR_FIG, overwrite = TRUE))
cat("Figures i taules de l'informe desades a:", DIR_INF, "\n")
print(round(unlist(soroll), 3))
