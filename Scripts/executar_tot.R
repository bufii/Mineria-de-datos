# ==============================================================================
#  executar_tot.R  -  Executa tot el projecte en ordre (de 01 a 14)
# ------------------------------------------------------------------------------
#  Cada script s'executa en un procés d'R nou (com si l'obríssim i el
#  llancéssim a mà), en l'ordre correcte, i al final es mostra quant ha trigat
#  cadascun. Si un script falla, s'atura tot i es diu quin ha estat.
#
#  Ús (des de la carpeta Scripts):   Rscript executar_tot.R
#  Temps total aproximat: ~80 minuts (05_xgboost.R i 06_gbm.R són els lents).
# ==============================================================================

local({
  a <- grep("^--file=", commandArgs(FALSE), value = TRUE)
  d <- if (length(a)) dirname(normalizePath(gsub("~+~", " ", sub("^--file=", "", a[1]), fixed = TRUE))) else
    if (requireNamespace("rstudioapi", quietly = TRUE) && rstudioapi::isAvailable())
      dirname(rstudioapi::getActiveDocumentContext()$path) else getwd()
  assign("DIR_SCRIPTS", d, envir = globalenv())
})

scripts <- c("01_preprocessing.R", "02_knn.R", "03_cart.R", "04_random_forest.R",
             "05_xgboost.R", "06_gbm.R", "07_ensemble.R", "08_figures_informe.R",
             "09_superlearner.R", "10_mescla_final.R", "11_boosting_superlearner.R",
             "12_filtre_extrems.R", "13_resum_final.R",
             "14_desacord_models.R")
dir_logs <- file.path(DIR_SCRIPTS, "logs")
dir.create(dir_logs, showWarnings = FALSE)
rscript <- file.path(R.home("bin"), "Rscript")
setwd(DIR_SCRIPTS)   # llancem cada script des de la seva carpeta, amb el nom relatiu

temps <- c()
for (s in scripts) {
  cat(sprintf("[%s] Executant %s ...\n", format(Sys.time(), "%H:%M:%S"), s))
  t0 <- Sys.time()
  # La sortida de cada script es guarda a logs/<script>.log (i els avisos i
  # errors a logs/<script>.err) per poder-la revisar després
  log <- file.path(dir_logs, sub("[.]R$", ".log", s))
  estat <- system2(rscript, s, stdout = log, stderr = sub("[.]log$", ".err", log))
  temps[s] <- as.numeric(difftime(Sys.time(), t0, units = "mins"))
  if (estat != 0) {
    stop(sprintf("%s ha fallat (codi %s). Mireu logs/%s", s, estat, sub("[.]R$", ".err", s)))
  }
}
cat("\nTot correcte. Minuts per script:\n"); print(round(temps, 1))
cat("Submission final: Dades i explicacions/submissions/submission_filtre_extrems.csv\n")
cat("Recordeu compilar Dades i explicacions/informe_models/informe_models.tex\n")
