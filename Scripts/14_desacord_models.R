# ==============================================================================
#  14_desacord_models.R  -  Com trobem els viatges extrems: desacord entre models
# ------------------------------------------------------------------------------
#  No entrena res: llegeix les prediccions dels scripts 09, 11 i 12 i calcula les
#  xifres de la secció del filtre (informe, secció 6.3, i presentació, diapositives 9 i 10).
#
#  Idea: per a cada viatge mesurem la desviació típica de les prediccions dels 8
#  models base del SuperLearner (09). Si els models no es posen d'acord, el viatge
#  cau en una zona amb poques dades semblants i l'error sol ser gran.
#    1. Al train (prediccions fora de fold) comprovem que el desacord avisa de
#       l'error: correlació, RMSE de l'1% amb més desacord i part de l'error.
#    2. Al test mirem quins viatges tenen més desacord. Els de dalt comparteixen
#       perfil (Amèrica, avió, 14 nits o més i allotjament de pagament), que és
#       l'alarma del filtre de 12_filtre_extrems.R.
#    3. Validem el filtre amb train: perfil d'outliers, error als viatges d'alarma
#       i les 12 alternatives de l'script 11.
#
#  Cal haver executat abans 09, 11 i 12.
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
S <- readRDS(file.path(DIR_RES, "superlearner", "superlearner_final.rds"))
B <- readRDS(file.path(DIR_RES, "boosting_sl.rds"))
F <- readRDS(file.path(DIR_RES, "filtre_extrems.rds"))

# 1. Desacord = desviació típica entre els 8 models base (sense filtre d'outliers)
m8 <- grep("\\.sense$", colnames(S$oof))
des_tr <- apply(S$oof[, m8], 1, sd)
des_te <- apply(S$test[, m8], 1, sd)
err <- y - S$oof_final
outlier <- abs(y - mean(y)) / sd(y) > 3            # regla |z| > 3 del laboratori

top1 <- des_tr >= quantile(des_tr, .99)
top5 <- des_tr >= quantile(des_tr, .95)
TR <- list(cor = cor(des_tr, abs(err)), mediana_tr = median(des_tr), mediana_te = median(des_te),
           rmse_top1 = rmse(y[top1], S$oof_final[top1]), rmse_resta = rmse(y[!top1], S$oof_final[!top1]),
           out_top1 = 100 * mean(outlier[top1]), out_resta = 100 * mean(outlier[!top1]),
           part_err_top5 = 100 * sum(err[top5]^2) / sum(err^2),
           alarma_top5 = sum(F$alarma_train & top5))
cat(sprintf("TRAIN: cor(desacord, |error|) = %.2f | desacord típic %.0f EUR\n", TR$cor, TR$mediana_tr))
cat(sprintf("  1%% amb més desacord: RMSE %.0f (resta %.0f) | outliers %.0f%% (resta %.1f%%)\n",
            TR$rmse_top1, TR$rmse_resta, TR$out_top1, TR$out_resta))
cat(sprintf("  5%% amb més desacord: %.0f%% de l'error quadràtic | hi són %d dels %d viatges d'alarma\n",
            TR$part_err_top5, TR$alarma_top5, sum(F$alarma_train)))

# 2. Test: rànquing de desacord
rang <- rank(-des_te, ties.method = "first")
TE <- data.frame(ID = D$id_test, nits = D$test$NPERNOC, desacord = round(des_te), rang = rang,
                 alarma = F$alarma_test, round(S$test[, m8]))[order(rang), ]
cat(sprintf("\nTEST (desacord típic %.0f EUR). Els 10 viatges amb més desacord:\n", TR$mediana_te))
print(head(TE[, c("ID", "nits", "desacord", "rang", "alarma")], 10), row.names = FALSE)
cat("Rang dels viatges amb alarma:\n"); print(TE[TE$alarma, c("ID", "nits", "desacord", "rang")], row.names = FALSE)

# 3. Validació del filtre amb train
a <- F$alarma_train
VA <- list(n = sum(a), n_out = sum(outlier[a]), mitjana = mean(y[a]),
           rmse_boost = rmse(y[a], B$oof_final[a]), rmse_gbmlog = rmse(y[a], F$oof_final[a]),
           biaix_gbmlog = mean(F$oof_final[a] - y[a]),
           cv_sense = rmse(y, B$oof_final), cv_amb = rmse(y, F$oof_final),
           alt_min = min(B$extrems$canvi), alt_max = max(B$extrems$canvi))
cat(sprintf("\nALARMA (train): %d viatges, %d outliers, despesa mitjana %.0f EUR\n", VA$n, VA$n_out, VA$mitjana))
cat(sprintf("  RMSE en aquests viatges: boosting %.0f | GBM log %.0f (prediu %.0f EUR de més)\n",
            VA$rmse_boost, VA$rmse_gbmlog, VA$biaix_gbmlog))
cat(sprintf("  RMSE CV: sense filtre %.1f | amb filtre %.1f\n", VA$cv_sense, VA$cv_amb))
cat(sprintf("  12 alternatives fetes només amb train (script 11): de +%.1f a +%.1f EUR\n", VA$alt_min, VA$alt_max))

saveRDS(list(desacord_train = des_tr, desacord_test = des_te, train = TR, test = TE, validacio = VA),
        file.path(DIR_RES, "desacord_models.rds"))

# Valors per a l'informe
n1 <- function(x, d = 0) formatC(x, format = "f", digits = d, decimal.mark = ",", big.mark = ".")
mac <- function(nom, x, d = 0) sprintf("\\newcommand{\\%s}{%s}", nom, n1(x, d))
r <- function(id) TE$rang[TE$ID == id]
writeLines(c(mac("DesCor", TR$cor, 2), mac("DesTipic", TR$mediana_tr), mac("DesTopU", TR$rmse_top1),
             mac("DesResta", TR$rmse_resta), mac("DesOutTop", TR$out_top1), mac("DesOutResta", TR$out_resta, 1),
             mac("DesPartErr", TR$part_err_top5), mac("DesAlarmaTop", TR$alarma_top5),
             mac("DesRangA", r("VIAJE_007471")), mac("DesRangB", r("VIAJE_006962")),
             mac("DesRangC", r("VIAJE_007072")), mac("DesRangD", r("VIAJE_006235")),
             mac("DesNTest", length(des_te)), mac("AlRMSEbst", VA$rmse_boost), mac("AlRMSEgbm", VA$rmse_gbmlog),
             mac("AlBiaix", VA$biaix_gbmlog), mac("AltMin", VA$alt_min, 1), mac("AltMax", VA$alt_max, 1)),
           file.path(DIR_DADES, "informe_models", "taules", "valors_desacord.tex"), useBytes = TRUE)
cat("\nResultats desats a resultats_models/desacord_models.rds i informe_models/taules/valors_desacord.tex\n")
