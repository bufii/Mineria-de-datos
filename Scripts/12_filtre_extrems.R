# ==============================================================================
#  12_filtre_extrems.R  -  Boosting (11) + GBM log per als viatges extrems
# ------------------------------------------------------------------------------
#  Idea: els viatges llargs a Amèrica són els més cars i els més difícils. Si un
#  viatge fa saltar l'alarma, el predim amb un GBM sobre log(despesa), que
#  multiplica els efectes i s'atreveix a predir més amunt. La resta, amb el 11.
#
#  Factor real: al train, els 19 viatges amb aquest perfil són TOTS outliers (|z| > 3),
#  i al conjunt només ho és el 2% (script 13). L'error creix en proporció a la despesa,
#  i per això aquests viatges es modelen en log.
#
#  D'on surt la idea: de mirar on els models no es posen d'acord (14_desacord_models.R).
#  Al train, el desacord entre els 8 models del SuperLearner avisa de l'error, i al
#  test els viatges amb més desacord comparteixen aquest perfil. El filtre s'aplica
#  igual a tots els viatges amb el perfil. No millora la validació creuada (secció 4):
#  per això també presentem el model sense filtre (11).
#
#  Cal haver executat abans 11_boosting_superlearner.R.
# ==============================================================================
local({
  a <- grep("^--file=", commandArgs(FALSE), value = TRUE)
  d <- if (length(a)) dirname(normalizePath(gsub("~+~", " ", sub("^--file=", "", a[1]), fixed = TRUE))) else
    if (requireNamespace("rstudioapi", quietly = TRUE) && rstudioapi::isAvailable())
      dirname(rstudioapi::getActiveDocumentContext()$path) else getwd()
  assign("DIR_SCRIPTS", d, envir = globalenv())
})
source(file.path(DIR_SCRIPTS, "00_funcions_comunes.R"), encoding = "UTF-8")
library(gbm)
D <- carregar_dades()

# 1. L'alarma: Amèrica + avió + dues setmanes o més + allotjament de pagament
alarma <- function(d) d$PAISDEST == "América" & d$TRANSPRIN == "Transporte aéreo" &
                      d$NPERNOC >= 14 & d$ALOJA_MERCAT == 1

# 2. GBM sobre log(despesa), entrenat amb tot el train
gbm_log <- function(X, y, Xnou) {
  set.seed(SEED)
  m <- gbm(.y ~ ., data = data.frame(X, .y = log(y)), distribution = "gaussian", n.trees = 2000,
           interaction.depth = 7, shrinkage = 0.05, n.minobsinnode = 5, bag.fraction = 0.8)
  exp(predict(m, Xnou, n.trees = 2000))
}

# 3. Submission: la del boosting, canviant només els viatges amb alarma
sub <- read.csv(file.path(DIR_SUB, "submission_boosting.csv"))
stopifnot(identical(sub$ID, D$id_test))
salta <- alarma(D$test)
nou <- gbm_log(D$train[, D$vars_x], D$y, D$test[salta, D$vars_x])
cat("Viatges de test amb alarma:\n")
print(data.frame(ID = sub$ID[salta], nits = D$test$NPERNOC[salta], boosting = round(sub$GASTOFI_TOTAL[salta]), gbm_log = round(nou)), row.names = FALSE)
sub$GASTOFI_TOTAL[salta] <- nou
escriure_submission(sub$ID, sub$GASTOFI_TOTAL, "submission_filtre_extrems.csv")

# 4. Què en diu la CV? (GBM log amb els mateixos folds que el 11)
B <- readRDS(file.path(DIR_RES, "boosting_sl.rds")); p <- B$oof_final; a <- alarma(D$train)
prediu_fold <- function(f) gbm_log(D$train[B$fold != f, D$vars_x], D$y[B$fold != f], D$train[a & B$fold == f, D$vars_x])
R <- parallel::mclapply(1:5, function(f) if (any(a & B$fold == f)) prediu_fold(f), mc.cores = min(5, N_CORES))
for (f in 1:5) p[a & B$fold == f] <- R[[f]]
saveRDS(list(oof_final = p, alarma_train = a, alarma_test = salta, rmse_final = rmse(D$y, p)), file.path(DIR_RES, "filtre_extrems.rds"))
cat(sprintf("\nRMSE de CV: boosting sol %.2f | amb el filtre %.2f (%d viatges de train amb alarma)\n",
            rmse(D$y, B$oof_final), rmse(D$y, p), sum(a)))
