# ==============================================================================
#  10_mescla_final.R  -  Mitjana dels dos models combinats (07 i 09)
# ------------------------------------------------------------------------------
#  Tenim dos ensembles fets de manera diferent:
#   * 07_ensemble.R: NNLS sobre els models de 02-06 (10 folds per grups);
#   * 09_superlearner.R: SuperLearner amb famílies diferents (XGBoost, GBM,
#     Random Forest, Elastic Net i SVR), NNLS amb 5 folds per grups.
#  Cadascun ja porta la regla de duplicats exactes i el límit inferior.
#
#  La idea és la del Tema 8 (Intro-Ensemble-Methods): si combinem models que
#  s'equivoquen en llocs una mica diferents, la variància de l'error baixa. Aquí
#  ho fem de la manera més simple: la mitjana dels dos, amb pes fix 1/2 - 1/2.
#  El pes NO s'ajusta: així no cal cap CV niada i l'RMSE de la mescla és honest,
#  perquè cada predicció fora de fold (OOF) dels dos ensembles s'ha fet sense
#  veure el seu viatge (encara que els folds dels dos scripts siguin diferents).
#  La graella de pesos que es mostra és només per veure si el resultat depèn
#  molt del pes triat; no es fa servir per triar-lo.
#
#  Cal haver executat abans 07_ensemble.R i 09_superlearner.R.
#  Sortida: submissions/submission_mescla_final.csv i
#           resultats_models/mescla_final.rds
#  Com a tots els scripts, només es fan servir train.csv i test.csv.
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

D <- carregar_dades(); y <- D$y; n <- D$n
f07 <- file.path(DIR_RES, "ensemble.rds")
f09 <- file.path(DIR_RES, "superlearner", "superlearner_final.rds")
if (!file.exists(f07) || !file.exists(f09)) stop("Cal executar primer 07_ensemble.R i 09_superlearner.R")
E <- readRDS(f07); S <- readRDS(f09)
stopifnot(length(E$oof_final) == n, length(S$oof_final) == n,
          length(E$pred_test) == length(D$id_test), length(S$pred_test) == length(D$id_test))

## 1. RMSE de CV dels dos ensembles i de la mescla ------------------------------------
titol("1. MESCLA 50/50 DELS DOS ENSEMBLES (RMSE fora de fold, train)")
PES_09 <- 0.5                                      # fix: no s'ajusta amb les dades
oof_mescla <- pmax(PES_09 * S$oof_final + (1 - PES_09) * E$oof_final, min(y))
res <- data.frame(model = c("Ensemble 07 (NNLS, 10 folds per grups)",
                            "SuperLearner 09 (NNLS, 5 folds per grups)",
                            "Mescla 50/50 (07 + 09)"),
                  rmse_oof = c(rmse(y, E$oof_final), rmse(y, S$oof_final), rmse(y, oof_mescla)),
                  mae_oof  = c(mean(abs(y - E$oof_final)), mean(abs(y - S$oof_final)), mean(abs(y - oof_mescla))))
print(data.frame(res[1], round(res[-1], 2)), row.names = FALSE)
cat(sprintf("\nCorrelació entre les prediccions OOF dels dos ensembles: %.4f\n", cor(E$oof_final, S$oof_final)))
cat(sprintf("Correlació entre els seus errors OOF:                   %.4f\n",
            cor(y - E$oof_final, y - S$oof_final)))
cat("(com més baixa és la correlació dels errors, més guanya la mitjana)\n")

## 2. Sensibilitat al pes (només per mirar, no per triar) ------------------------------
titol("2. SENSIBILITAT AL PES DEL 09 (no es fa servir per triar el pes)")
graella <- seq(0, 1, by = 0.1)
sens <- data.frame(pes_09 = graella,
                   rmse_oof = sapply(graella, function(w) rmse(y, pmax(w * S$oof_final + (1 - w) * E$oof_final, min(y)))))
print(round(sens, 2), row.names = FALSE)
cat("Si la corba és plana al voltant de 0,5, el resultat no depèn del pes concret.\n")

## 3. Incertesa de la millora (bootstrap aparellat dels viatges de train) --------------
titol("3. ÉS REAL LA MILLORA? (bootstrap aparellat de l'error OOF)")
set.seed(SEED); B <- replicate(2000, sample(n, replace = TRUE))
dif_boot <- function(p_a, p_b) {
  d <- apply(B, 2, function(i) rmse(y[i], p_a[i]) - rmse(y[i], p_b[i]))
  c(dif = rmse(y, p_a) - rmse(y, p_b), quantile(d, c(.025, .975)))
}
millora <- rbind("mescla - 07" = dif_boot(oof_mescla, E$oof_final),
                 "mescla - 09" = dif_boot(oof_mescla, S$oof_final))
print(round(millora, 2))
cat("Negatiu = la mescla té menys error. Si l'interval no inclou el 0, la millora és clara.\n")

# Kaggle puntua cada meitat del test (pública i privada) amb uns 755 viatges
n_lb <- ceiling(length(D$id_test) / 2)
e2 <- (y - oof_mescla)^2
b <- replicate(2000, sqrt(mean(sample(e2, n_lb, replace = TRUE))))
cat(sprintf("\nInterval orientatiu per a cada meitat del test (%d files): [%.1f, %.1f]\n",
            n_lb, quantile(b, .025), quantile(b, .975)))

## 4. Submission ------------------------------------------------------------------------
titol("4. SUBMISSION")
p_test <- pmax(PES_09 * S$pred_test + (1 - PES_09) * E$pred_test, min(y))
cat("Resum de les prediccions de test:\n"); print(summary(p_test))
escriure_submission(D$id_test, p_test, "submission_mescla_final.csv")
saveRDS(list(pes_09 = PES_09, resum = res, sensibilitat = sens, millora = millora,
             oof_final = oof_mescla, rmse_oof_final = rmse(y, oof_mescla), pred_test = p_test),
        file.path(DIR_RES, "mescla_final.rds"))
cat(sprintf("\n>>> RMSE estimat (OOF) de la mescla: %.2f euros\n", rmse(y, oof_mescla)))
