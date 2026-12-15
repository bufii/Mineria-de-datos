# ==============================================================================
#  01_preprocessing.R
# ------------------------------------------------------------------------------
#  Competició Kaggle (regressió): predir GASTOFI_TOTAL, la despesa total d'un
#  viatge en euros. La mètrica de la competició és l'RMSE.
#
#  Què fa aquest script?
#  És la fase de "Data Preparation" del CRISP-DM (apunts, secció 1.8). Deixem
#  train i test nets i preparats per modelitzar. L'ordre de les seccions segueix
#  els passos que vam veure a classe per preparar les dades:
#    1-2. Lectura i primera descriptiva (lab 01_automaticEDA.R).
#    3.   Neteja d'errors: tipografies i regles de consistència (apunts 3.3.1 i
#         "Informe Tècnic Detallat" del Tema 2, fase V).
#    4.   Duplicats.
#    5.   Variables constants i redundants (lab 4-Feature-Engineering.R:
#         nearZeroVar, findLinearCombos i V de Cramér).
#    6.   Valors absents: identificar, comptar, caracteritzar el mecanisme i
#         actuar (apunts 3.5, diapositives "Activity #1 - Dealing with missing
#         data" de Preprocessing I; lab 2-ImputationMethods.R).
#    7.   Outliers univariants i multivariants (apunts 3.3.2-3.4, Preprocessing
#         II; lab 02_deteccioOutliers.R).
#    8-9. Enginyeria de variables i codificació (apunts 3.6; fastDummies).
#    10.  Particions per a la validació (Tema 3, apunts 2.2), amb els viatges
#         idèntics sempre al mateix costat de la partició.
#
#  Una idea que hem tingut present tot el temps: res de fuites de dades.
#    * Només fem servir train.csv i test.csv, els fitxers de la competició.
#    * Les operacions fila a fila (corregir un text, aplicar un filtre del
#      qüestionari, calcular una variable nova) es fan igual a train i a test.
#    * Tot el que "aprèn" de les dades (el model d'imputació MICE, quines
#      categories són rares, quines columnes són constants...) es calcula
#      només amb train i després s'aplica a test.
#    * El target no s'utilitza mai per transformar els predictors.
#
#  Sortides (carpeta "Treball regresió/Dades i explicacions/"):
#    * dades_preprocessades.rds   -> llista amb train/test preprocessats + metadades
#    * train_preprocessat.csv / test_preprocessat.csv
#    * metadata_preprocessat.csv  -> metadades de la base de dades final
#    * informe_preprocessing.pdf  -> gràfics d'EDA, missings, imputació i outliers
# ==============================================================================


# 0. CONFIGURACIÓ ==============================================================
rm(list = ls()); invisible(gc())

## 0.1 Llibreries (mateix patró d'instal·lació que als laboratoris) -------------
# Totes surten dels laboratoris del Tema 2: DataExplorer (EDA automàtica),
# naniar i VIM (missings), mice (imputació), EnvStats i Rlof (outliers), caret i
# vcd (selecció de variables), fastDummies (variables 0/1) i ranger (importància).
list.of.packages <- c("DataExplorer", "naniar", "VIM", "mice",
                      "EnvStats", "Rlof", "caret", "vcd", "corrplot", "e1071",
                      "fastDummies", "ranger")
new.packages <- list.of.packages[!(list.of.packages %in% installed.packages()[, "Package"])]
if (length(new.packages) > 0) install.packages(new.packages)
suppressPackageStartupMessages(invisible(lapply(list.of.packages, library, character.only = TRUE)))
rm(list.of.packages, new.packages)

SEED   <- 123
TARGET <- "GASTOFI_TOTAL"
N_MIN_NIVELL <- 10   # mínim d'observacions (a train) perquè una modalitat no s'agrupi (vegeu 8.3)

## 0.2 Rutes (funciona amb Rscript, amb RStudio o amb setwd() a "Scripts") -----
obtenir_dir_script <- function() {
  arg <- grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)
  if (length(arg) > 0) return(dirname(normalizePath(gsub("~+~", " ", sub("^--file=", "", arg[1]), fixed = TRUE))))
  if (requireNamespace("rstudioapi", quietly = TRUE) && rstudioapi::isAvailable()) {
    p <- rstudioapi::getActiveDocumentContext()$path
    if (nzchar(p)) return(dirname(normalizePath(p)))
  }
  getwd()
}
DIR_SCRIPTS <- obtenir_dir_script()
DIR_DADES   <- file.path(dirname(DIR_SCRIPTS), "Dades i explicacions")
stopifnot(file.exists(file.path(DIR_DADES, "train.csv")),
          file.exists(file.path(DIR_DADES, "test.csv")))

## 0.3 Funcions auxiliars -------------------------------------------------------
titol <- function(txt) cat("\n", strrep("=", 78), "\n ", txt, "\n", strrep("=", 78), "\n", sep = "")
moda  <- function(x) { t <- table(x); names(t)[which.max(t)] }
# Retorna TRUE si 'fina' determina completament 'grossa' (grossa = f(fina))
es_funcio <- function(fina, grossa) {
  t <- table(fina, grossa); t <- t[rowSums(t) > 0, , drop = FALSE]
  all(rowSums(t > 0) == 1)
}
# Cramér's V (paquet vcd, com al laboratori de Feature Engineering)
cramerV <- function(a, b) suppressWarnings(vcd::assocstats(table(a, b))$cramer)

# Registre de decisions (es desa a l'.rds i serveix per a la defensa del projecte)
decisions <- character(0)
anotar <- function(txt) { decisions <<- c(decisions, txt); cat("  >> DECISIÓ:", txt, "\n") }

# Tots els gràfics es desen en un únic PDF
pdf(file.path(DIR_DADES, "informe_preprocessing.pdf"), width = 11, height = 7)


# 1. LECTURA DE LES DADES ======================================================
titol("1. LECTURA DE LES DADES")
train_raw <- read.csv(file.path(DIR_DADES, "train.csv"), stringsAsFactors = FALSE,
                      fileEncoding = "UTF-8")
test_raw  <- read.csv(file.path(DIR_DADES, "test.csv"),  stringsAsFactors = FALSE,
                      fileEncoding = "UTF-8")

# Comprovacions d'integritat: mateixes columnes (excepte target) i IDs únics
stopifnot(identical(sort(setdiff(names(train_raw), TARGET)), sort(names(test_raw))))
stopifnot(!anyDuplicated(c(train_raw$ID, test_raw$ID)))
cat("Train:", dim(train_raw), " | Test:", dim(test_raw), "\n")

y       <- train_raw[[TARGET]]
id_test <- test_raw$ID

# Ajuntem train i test (només els predictors, sense el target) perquè els canvis
# fila a fila es facin exactament igual als dos conjunts. Quan una operació
# "aprèn" alguna cosa de les dades, filtrem amb es_train == TRUE.
dades    <- rbind(train_raw[, names(test_raw)], test_raw)
es_train <- c(rep(TRUE, nrow(train_raw)), rep(FALSE, nrow(test_raw)))


# 2. ANÀLISI EXPLORATÒRIA INICIAL (EDA) - només train ==========================
titol("2. ANÀLISI EXPLORATÒRIA (train)")
# Primer resum de les dades, com al lab 01_automaticEDA.R: quantes files i
# columnes, de quin tipus són i quants valors buits hi ha. La descriptiva es fa
# només amb train.
print(DataExplorer::introduce(train_raw))
print(table(sapply(train_raw, class)))
# (Gràfics amb R base: els gràfics ggplot de DataExplorer/naniar no són compatibles amb ggplot2 4.x)
pct_buit <- sort(100 * colMeans(is.na(train_raw) | train_raw == ""), decreasing = TRUE)
par(mar = c(4, 11, 3, 1))
barplot(rev(pct_buit[pct_buit > 0]), horiz = TRUE, las = 1, cex.names = .5, col = "tomato",
        main = "% de valors buits per variable (train, abans de preprocessar)", xlab = "%")
par(mar = c(5, 4, 4, 2) + .1)

# La variable resposta és molt asimètrica (molts viatges barats i uns quants de
# molt cars). La transformació logarítmica de la teoria (apunts, definició 3.1)
# la fa gairebé simètrica; ho tindrem en compte als models.
cat("\nVariable resposta GASTOFI_TOTAL:\n"); print(summary(y))
cat("Quantils:\n"); print(quantile(y, c(.01, .05, .25, .5, .75, .95, .99, .999)))
cat(sprintf("Asimetria: %.2f (original) vs %.2f (log)\n",
            e1071::skewness(y), e1071::skewness(log(y))))
par(mfrow = c(1, 3))
hist(y, breaks = 60, col = "skyblue", main = "GASTOFI_TOTAL", xlab = "euros")
hist(log(y), breaks = 60, col = "skyblue", main = "log(GASTOFI_TOTAL)", xlab = "log(euros)")
boxplot(y, col = "skyblue", main = "Boxplot GASTOFI_TOTAL")
par(mfrow = c(1, 1))
anotar("Target molt asimètric (skew≈3.2); log(target) és quasi simètric (skew≈-0.1). Es desa també LOG_GASTOFI_TOTAL; als scripts de models (02-06) es decideix per CV quina escala modelar (l'RMSE sempre s'avalua en euros).")


# 3. NETEJA D'ERRORS (DATA CLEANING) ===========================================
titol("3. NETEJA D'ERRORS")

## 3.1 Estandarditzar el codi de missing: "" -> NA ------------------------------
# A la diapositiva "The missing data problem" (Preprocessing I) es diu que els
# missings poden venir de moltes formes ("", "0", "99999"...) i que el primer pas
# és unificar-ne el codi. Aquí els buits venen com a text buit "" i els passem a NA.
var_chr <- names(dades)[sapply(dades, is.character)]
for (v in var_chr) dades[[v]][!is.na(dades[[v]]) & trimws(dades[[v]]) == ""] <- NA

## 3.2 Normalització terminològica (tipografies) --------------------------------
# "Errors: typos. Detect them and correct them" (Preprocessing I). A l'Informe
# Tècnic del Tema 2 s'explica el cas Hipparcos: petites diferències d'escriptura
# creen categories falses. Mirant les taules de freqüències vam trobar
# "travñes", "presencialemnte", "Autubús" i espais dobles.
netejar_text <- function(x) {
  x <- trimws(gsub("\\s+", " ", x))                                  # espais dobles
  x <- gsub("travñes", "través", x, fixed = TRUE)
  x <- gsub("presencialemnte|presencialemente", "presencialmente", x)
  x <- gsub("Autubús", "Autobús", x, fixed = TRUE)
  x
}
n_corregides <- setNames(integer(length(var_chr)), var_chr)
for (v in var_chr) {
  nou <- netejar_text(dades[[v]])
  n_corregides[v] <- sum(nou != dades[[v]], na.rm = TRUE)
  dades[[v]] <- nou
}
cat("Nombre de cel·les corregides per variable (train+test):\n"); print(n_corregides[n_corregides > 0])
cat("Modalitats corregides de RESERV_TRANSP:\n"); print(table(dades$RESERV_TRANSP))
anotar("Tipografies corregides: 'travñes'->'través', 'presencialemnte/presencialemente'->'presencialmente', 'Autubús'->'Autobús' i espais dobles.")

## 3.3 Regles de consistència del domini (errors lògics) -----------------------
# A l'Informe Tècnic (fase V) es proposa detectar errors amb regles de sentit
# comú del domini (l'exemple era DBO < DQO). Aquí en fem l'equivalent per a
# viatges: un cap de setmana no pot tenir 10 nits, no poden viatjar més membres
# dels que té la llar, etc. Si una regla falla, és un error de dades.
regles_error <- with(dades, c(
  "Cap de setmana amb > 3 nits"          = sum(TIPOVIAJ == "Viajes de fin de semana" & NPERNOC > 3),
  "Pont amb > 6 nits"                    = sum(TIPOVIAJ == "Viajes de puente" & NPERNOC > 6),
  "NPERNOC < 1"                          = sum(NPERNOC < 1),
  "EDAD fora de [15, 100]"               = sum(EDAD < 15 | EDAD > 100),
  "MIEMV != MIEMV_15MAS + MIEMV_15MENOS" = sum(MIEMV != MIEMV_15MAS + MIEMV_15MENOS),
  "Membres que viatgen > membres llar"   = sum(MIEMV > MH),
  "Viatja sol però MIEMV > 1"            = sum(VIAJA_SOLO %in% "Sí" & MIEMV > 1),
  "Llar unipersonal amb MH > 1"          = sum(TIPHOGAR == "Hogar unipersonal" & MH > 1),
  "DESTESP=No però destí Espanya"        = sum(DESTESP == "No" & PAISDEST == "España"),
  "Jubilat amb menys de 30 anys"         = sum(RELAECON %in% "Jubilado" & EDAD < 30)
))
regles_error <- c(regles_error, "GASTOFI_TOTAL <= 0 (train)" = sum(y <= 0))
print(regles_error)
plausibles <- with(dades, c(
  "Avió sense despesa de transport" = sum(TRANSPRIN == "Transporte aéreo" & GASTO_TRANS == "No"),
  "Casa cedida amb despesa d'allotjament" = sum(ALOJAPRIN == "Viviendas de familiares, amigos o empresa cedidas gratuitamente" & GASTO_ALOJA == "Sí")
))
print(plausibles)
anotar(sprintf("Regles de consistència: %d errors lògics detectats. Casos poc habituals però possibles (p.ex. bitllet pagat per l'empresa) es mantenen.", sum(regles_error)))

## 3.4 Tipus de dades ----------------------------------------------------------
# CCAA_RESIDENCIA és un codi de comunitat autònoma (01..19) llegit com a número: és una variable
# NOMINAL. Es recodifica amb el nom de la comunitat (mateixes etiquetes que
# CCAADEST); el mapatge s'ha verificat amb la taula creuada residència-destí.
codis_ccaa <- c("Andalucía", "Aragón", "Asturias, Principado de", "Balears, Illes",
                "Canarias", "Cantabria", "Castilla y León", "Castilla - La Mancha",
                "Cataluña", "Comunitat Valenciana", "Extremadura", "Galicia",
                "Madrid, Comunidad de", "Murcia, Región de", "Navarra, Comunidad Foral de",
                "País Vasco", "Rioja, La", "Ceuta", "Melilla")
stopifnot(all(dades$CCAA_RESIDENCIA %in% 1:19))
dades$CCAA_RESIDENCIA <- codis_ccaa[dades$CCAA_RESIDENCIA]
anotar("CCAA_RESIDENCIA (codi numèric de comunitat) convertida a variable nominal amb el nom de la CCAA.")


# 4. DUPLICATS =================================================================
titol("4. DUPLICATS")
# A les diapositives de Data Preparation surt "Clean (Replace, Impute, Remove
# Outliers, Duplicates)", i a la defensa ens demanen explicar com hem tractat els
# duplicats. Abans de decidir res, mirem quins són i per què hi són.
X_cols   <- setdiff(names(dades), "ID")
clau     <- do.call(paste, c(dades[, X_cols], sep = "|"))
clau_tr  <- clau[es_train]
dup_tr   <- duplicated(clau_tr)
dup_tr_y <- duplicated(paste(clau_tr, y))
cat("Files de train duplicades (predictors):            ", sum(dup_tr), "\n")
cat("Files de train duplicades (predictors + target):   ", sum(dup_tr_y), "\n")
cat("Files de test duplicades dins test:                ", sum(duplicated(clau[!es_train])), "\n")
cat("Files de test idèntiques a alguna fila de train:   ", sum(clau[!es_train] %in% clau_tr), "\n")
mida_grups <- table(clau_tr)[table(clau_tr) > 1]
cat("Mida dels grups de duplicats a train:\n"); print(table(mida_grups))
# Identificador de grup: viatges de train amb exactament els mateixos predictors
# (abans d'imputar, perquè MICE podria donar valors diferents a dues files que
# eren idèntiques). El fem servir a la secció 10 perquè cada grup vagi sencer a
# un sol fold.
grup_dup <- as.integer(factor(clau_tr))
cat("Files de train que tenen algun bessó:", sum(clau_tr %in% names(mida_grups)),
    "en", length(mida_grups), "grups\n")
cat("Tipus de viatge de les files duplicades:\n")
print(sort(table(train_raw$TIPOVIAJ[clau_tr %in% names(mida_grups)]), decreasing = TRUE))
# Conclusió: són viatges que la mateixa persona repeteix (p. ex. anar cada cap de
# setmana a la segona residència), no errors. Si els tragués, el model veuria
# menys viatges d'aquest tipus dels que realment hi ha (també al test).
anotar(paste0("Duplicats: ", sum(dup_tr), " files de train repetides (gairebé totes amb el mateix target). ",
              "Són viatges repetits genuïns (grups de 2-5 = caps de setmana d'agost; majoritàriament ",
              "caps de setmana a habitatge propi/familiar; IDs dispersos), NO errors de càrrega. ",
              "Es MANTENEN: eliminar-los distorsionaria la distribució, i el test conté el mateix ",
              "patró (", sum(clau[!es_train] %in% clau_tr), " files idèntiques a train)."))


# 5. VARIABLES CONSTANTS I REDUNDANTS (filtres) ================================
titol("5. VARIABLES CONSTANTS I REDUNDANTS")
# Selecció de variables amb mètodes de filtre (apunts, mètode 3.1 i 3.13): fora
# les variables que no varien i les que no aporten res de nou respecte d'una altra.
## 5.1 Variància nul·la [Lab 4-Feature-Engineering: nearZeroVar] ---------------
nzv <- caret::nearZeroVar(dades[es_train, X_cols], saveMetrics = TRUE)
cat("Variables amb variància zero a train:", rownames(nzv)[nzv$zeroVar], "\n")
cat("Variables 'near zero variance' (es mantenen, poden ser informatives):\n")
print(nzv[nzv$nzv & !nzv$zeroVar, ])

## 5.2 Redundàncies entre categòriques (taules i V de Cramér) ------------------
# Al lab de Feature Engineering es mesura l'associació entre categòriques amb la
# V de Cramér (vcd::assocstats). Aquí comprovem, a més, que la variable "grossa"
# és una funció exacta de la "fina" (p. ex. DESTESP és només PAISDEST == España).
tr0 <- dades[es_train, ]
redund <- data.frame(
  variable  = c("GASTO_PAQ", "PAISNACIO", "DESTESP"),
  explicada = c("PAQUETE",   "NACION",    "PAISDEST"),
  stringsAsFactors = FALSE)
redund$es_funcio <- mapply(function(a, b) es_funcio(addNA(tr0[[b]], ifany = TRUE), addNA(tr0[[a]], ifany = TRUE)),
                           redund$variable, redund$explicada)
redund$V_Cramer  <- round(mapply(function(a, b) cramerV(addNA(tr0[[a]], ifany = TRUE), addNA(tr0[[b]], ifany = TRUE)),
                                 redund$variable, redund$explicada), 3)
print(redund)

## 5.3 Combinacions lineals entre numèriques [findLinearCombos] ----------------
# També del lab 4-Feature-Engineering.R: findLinearCombos() detecta columnes que
# són combinació lineal d'altres (aquí MIEMV = MIEMV_15MAS + MIEMV_15MENOS).
num_cols <- c("NPERNOC", "GRADO_SATISF", "MIEMV", "MIEMV_15MAS", "MIEMV_15MENOS", "EDAD", "MH")
lc <- caret::findLinearCombos(as.matrix(tr0[, c("MIEMV", "MIEMV_15MENOS", "MIEMV_15MAS")]))
cat("findLinearCombos proposa eliminar:", c("MIEMV", "MIEMV_15MENOS", "MIEMV_15MAS")[lc$remove], "\n")
cat("Correlacions entre numèriques (train, casos complets):\n")
print(round(cor(tr0[, num_cols], use = "complete.obs"), 2))
corrplot::corrplot(cor(tr0[, num_cols], use = "complete.obs"), method = "circle",
                   title = "Correlacions variables numèriques (train)", mar = c(0, 0, 2, 0))

vars_eliminar <- c("MES", "ANYO", redund$variable[redund$es_funcio], "MIEMV_15MAS")
dades <- dades[, setdiff(names(dades), vars_eliminar)]
anotar(paste("Eliminades:", paste(vars_eliminar, collapse = ", "),
             "(MES/ANYO constants; GASTO_PAQ, PAISNACIO i DESTESP són funció exacta de PAQUETE, NACION i PAISDEST;",
             "MIEMV_15MAS = MIEMV - MIEMV_15MENOS)."))
anotar("MIEMV = membres de la llar QUE VIATGEN (si VIAJA_SOLO='Sí' sempre val 1) i MH = mida de la llar (MH=1 <=> llar unipersonal).")
rm(tr0)


# 6. VALORS ABSENTS (MISSING VALUES) ===========================================
titol("6. VALORS ABSENTS")
# Seguim els 4 passos de la diapositiva "Activity #1 - Dealing with missing data"
# (Preprocessing I) i de l'apunt 3.5 (mètode 3.6):
#   1) identificar-los, 2) comptar-los per variable (qualitat de la informació),
#   3) caracteritzar el mecanisme (MCAR / MAR / MNAR) i 4) actuar.
## 6.1 Identificar i quantificar [Activity #1: comptar i rànquing per variable] -
na_tr <- colSums(is.na(dades[es_train, ])); na_te <- colSums(is.na(dades[!es_train, ]))
taula_na <- data.frame(NA_train = na_tr, pct_train = round(100 * na_tr / sum(es_train), 1),
                       NA_test = na_te, pct_test = round(100 * na_te / sum(!es_train), 1))
taula_na <- taula_na[taula_na$NA_train + taula_na$NA_test > 0, ]
taula_na <- taula_na[order(-taula_na$pct_train), ]
print(taula_na)

## 6.2 Caracteritzar el mecanisme: missings ESTRUCTURALS -----------------------
# Quan vam creuar els missings amb altres variables vam veure que gairebé tots
# venen dels FILTRES del qüestionari. Per exemple, les estrelles només es
# pregunten si l'allotjament és un hotel, LOW_COST només si es va en avió i les
# PAQ_* només si hi ha paquet. L'Informe Tècnic del Tema 2 els anomena missings
# "estructurals" ("el dato no existe por naturaleza"): no té sentit imputar les
# estrelles d'un càmping! Seguint "If categorical, treat missing value as a
# separate level" (Activity #1), els posem una modalitat nova, "No aplica".
# Si la pregunta sí que aplicava però no hi ha resposta, fem servir "No consta".
comm    <- dades$TIPOVIAJ == "Desplazamiento al centro de trabajo"   # desplaçament a la feina
negocis <- dades$TIPOVIAJ %in% c("Trabajo", "Desplazamiento al centro de trabajo")
paquet  <- dades$PAQUETE %in% "Sí"
mercat_reserva <- !dades$ALOJAPRIN %in% c("Vivienda en propiedad", "Otros alojamientos no de mercado",
                                          "Viviendas de familiares, amigos o empresa cedidas gratuitamente",
                                          "Viviendas de uso compartido (multipropiedad)", "Crucero")
vars_acti  <- grep("^ACTI_",  names(dades), value = TRUE)
vars_viaja <- grep("^VIAJA_", names(dades), value = TRUE)

# Condició (TRUE = la pregunta s'aplica a aquell viatge)
aplica <- list(
  NESTR_PPAL      = dades$ALOJAPRIN == "Hotel o apartahotel",
  LOW_COST        = dades$TRANSPRIN == "Transporte aéreo",
  AVE             = dades$TRANSPRIN == "Tren",
  PAQ_TRANSP      = paquet, PAQ_ALOJA = paquet, PAQ_COMBEB = paquet, PAQ_ACT = paquet,
  ANT_PAQ         = paquet, RESERV_PAQ = paquet,
  PPAL_TRANSP_PAQ = dades$PAQ_TRANSP %in% "Sí",
  PPAL_ALOJA_PAQ  = dades$PAQ_ALOJA %in% "Sí",
  PAGO_TRANS      = negocis, PAGO_MANUT = negocis,
  PAGO_ALOJA      = negocis & dades$GASTO_ALOJA == "Sí",
  ANT_TRANSP      = dades$TRANSPRIN != "Automóvil u otros vehículos particulares propios o cedidos" & !dades$PAQ_TRANSP %in% "Sí",
  RESERV_TRANSP   = dades$TRANSPRIN != "Automóvil u otros vehículos particulares propios o cedidos" & !dades$PAQ_TRANSP %in% "Sí",
  ANT_ALOJA       = mercat_reserva & !dades$PAQ_ALOJA %in% "Sí",
  RESERV_ALOJA    = mercat_reserva & !dades$PAQ_ALOJA %in% "Sí",
  PAQUETE         = !comm,
  FIDELIDAD_DEST  = !comm
)
for (v in c(vars_acti, vars_viaja)) aplica[[v]] <- !comm
# SITPROF només s'aplica als ocupats; si RELAECON falta, SITPROF també s'imputarà
aplica$SITPROF <- dades$RELAECON %in% "Ocupado"

resum_estr <- data.frame(variable = names(aplica), no_aplica = NA_integer_, no_consta = NA_integer_)
for (i in seq_along(aplica)) {
  v <- names(aplica)[i]; a <- aplica[[i]]; a[is.na(a)] <- FALSE
  falta <- is.na(dades[[v]])
  if (v == "SITPROF") falta <- falta & !is.na(dades$RELAECON)   # els 37 sense RELAECON s'imputen
  resum_estr$no_aplica[i] <- sum(falta & !a)
  resum_estr$no_consta[i] <- sum(falta & a)
  dades[[v]][falta & !a] <- "No aplica"
  dades[[v]][falta &  a] <- "No consta"
}
cat("Missings estructurals ('No aplica') i no-resposta ('No consta') per variable:\n")
print(resum_estr[resum_estr$no_aplica + resum_estr$no_consta > 0, ], row.names = FALSE)
anotar("Missings estructurals (filtres del qüestionari) -> modalitat 'No aplica'; no-resposta quan la pregunta sí aplicava -> modalitat 'No consta'. No s'imputen.")
anotar("Codis explícits de no-resposta ('No sabe', 'No contesta') es mantenen com a modalitat pròpia. INGR_HOG='No contesta' és l'exemple típic de MNAR (ingressos): no s'imputa la categòrica.")

## 6.3 Missings genuïns restants: mecanisme ------------------------------------
var_na <- names(dades)[colSums(is.na(dades)) > 0]
cat("\nVariables amb missings genuïns després del tractament estructural:\n")
print(colSums(is.na(dades[, var_na])))

# "Create a new variable counting the number of missings per individual" i
# comparem els grups (Activity #1). Si els que tenen missings gasten diferent,
# el missing no és a l'atzar i val la pena guardar-ne un indicador.
n_miss <- rowSums(is.na(dades[, var_na]))
cat("Nombre de missings per individu (train):\n"); print(table(n_miss[es_train]))
cat("Mitjana del target segons nombre de missings (train):\n")
print(round(tapply(y, n_miss[es_train], mean), 1))

# Perfilat de GRADO_SATISF (36.6% NA): comparem els viatges amb i sense missing,
# com la "shadow matrix" del lab 2-ImputationMethods.R (bind_shadow de naniar).
na_grado <- is.na(dades$GRADO_SATISF)
cat("% de NA a GRADO_SATISF segons tipus d'allotjament (train):\n")
print(round(100 * prop.table(table(dades$ALOJAPRIN[es_train], na_grado[es_train]), 1)[, "TRUE"], 1))
cat("Target segons GRADO_SATISF NA (train):\n"); print(tapply(y, na_grado[es_train], summary))
boxplot(log(y) ~ ifelse(na_grado[es_train], "GRADO_SATISF NA", "GRADO_SATISF observat"),
        col = c("tomato", "skyblue"), xlab = "", ylab = "log(GASTOFI_TOTAL)",
        main = "Perfilat del missing de GRADO_SATISF (train)")

# Test de Little: és la diapositiva "IMPORTANT ... mcar_test" de Preprocessing I
# (també a l'apunt 3.5.1). Si el p-valor és petit, els missings NO són MCAR. Amb
# el perfilat d'abans podem dir que són MAR (depenen de l'allotjament, que sí
# observem) i que, per tant, es poden imputar.
ingr_ord_map <- c("Hasta 999 euros" = 1, "De 1000 a 1499 euros" = 2, "De 1500 a 2499 euros" = 3,
                  "De 2500 a 3499 euros" = 4, "De 3500 a 4999 euros" = 5, "5000 euros o más" = 6)
INGR_tmp <- unname(ingr_ord_map[dades$INGR_HOG])          # 'No contesta' -> NA
little <- naniar::mcar_test(data.frame(GRADO_SATISF = dades$GRADO_SATISF, INGR_HOG_ORD = INGR_tmp,
                                       NPERNOC = dades$NPERNOC, EDAD = dades$EDAD,
                                       MIEMV = dades$MIEMV, MH = dades$MH)[es_train, ])
print(little)
anotar(sprintf(paste("Test de Little: p-valor %s -> es rebutja MCAR. El missing de GRADO_SATISF/FIDELIDAD",
                     "depèn de variables observades (allotjament cedit: 68%% de NA) -> MAR -> imputació",
                     "justificada + indicador de missing (el patró és informatiu: el grup NA gasta menys)."),
               format.pval(little$p.value, eps = 1e-16)))

## 6.4 Imputació multivariant MICE (només amb el model ajustat a TRAIN) ---------
# Per imputar hem triat MICE perquè als apunts (mètode 3.9) el professor diu que
# és "el millor mètode", i a classe es va fer amb mice(data, m = 5, meth = 'pmm').
# Fem servir pmm per a les numèriques i regressió politòmica per a les
# categòriques (és el que mice tria per defecte).
# Detall important per no fer trampa: amb l'argument 'ignore', els models
# d'imputació s'ajusten NOMÉS amb les files de train, i les de test s'omplen amb
# aquests mateixos models. El target tampoc s'utilitza per imputar.
#
# Variables a imputar:
#   GRADO_SATISF (numèrica, 36.6%), INGR_HOG_ORD (ordinal numèrica dels ingressos,
#   'No contesta' 3.6%), NIVELEST i RELAECON (37 persones), SITPROF (dels mateixos 37).
dades$GRADO_SATISF_NA <- as.integer(is.na(dades$GRADO_SATISF))    # indicador de missing
dades$INGR_HOG_NC     <- as.integer(dades$INGR_HOG == "No contesta")
dades$INGR_HOG_ORD    <- INGR_tmp
dades$LOG_NPERNOC     <- log(dades$NPERNOC)
dades$ALOJA_MERCAT    <- as.integer(!dades$ALOJAPRIN %in% c(
  "Vivienda en propiedad", "Viviendas de familiares, amigos o empresa cedidas gratuitamente",
  "Otros alojamientos no de mercado", "Viviendas de uso compartido (multipropiedad)",
  "Viviendas intercambiadas"))
tamamu_map <- c("Menos de 10.000 habitantes" = 1, "De 10.000 a 19.999 habitantes" = 2,
                "De 20.000 a 49.999 habitantes" = 3, "De 50.000 a 99.999 habitantes" = 4,
                "100.000 o más habitantes" = 5)
dades$TAMAMU_ORD <- unname(tamamu_map[dades$TAMAMU])   # (espais dobles ja normalitzats a 3.2)
stopifnot(!anyNA(dades$TAMAMU_ORD))

vars_imp <- c("GRADO_SATISF", "INGR_HOG_ORD", "NIVELEST", "RELAECON", "SITPROF")
vars_aux <- c("LOG_NPERNOC", "EDAD", "MIEMV", "MH", "SEXO", "ECIVIL", "TIPHOGAR", "TAMAMU_ORD",
              "TIPOVIAJ", "ALOJA_MERCAT", "PAISDEST", "GASTO_ALOJA", "GASTO_ACT",
              "BLOQUE_ETAPAS", "VIVSEC", "PAQUETE")
dm <- dades[, c(vars_imp, vars_aux)]
for (v in names(dm)) if (is.character(dm[[v]])) dm[[v]] <- factor(dm[[v]])

cat("\nPatró de missings de les variables a imputar (train):\n")
print(mice::md.pattern(dm[es_train, vars_imp], plot = FALSE))
VIM::aggr(dm[es_train, vars_imp], col = c("navyblue", "yellow"), numbers = TRUE, sortVars = FALSE,
          labels = vars_imp, cex.axis = .7, gap = 3, ylab = c("Missings (train)", "Patró"))

ini  <- mice::mice(dm, maxit = 0, ignore = !es_train)
meth <- ini$method
cat("Mètodes MICE:\n"); print(meth[meth != ""])
imp <- mice::mice(dm, m = 5, maxit = 10, method = meth, predictorMatrix = ini$predictorMatrix,
                  ignore = !es_train, seed = 500, printFlag = FALSE)
if (!is.null(imp$loggedEvents)) {
  cat("Predictors descartats per MICE (col·linealitat) en algun model:\n")
  print(table(imp$loggedEvents$out))
}

# MICE genera m = 5 bases imputades. Per quedar-nos amb un sol valor fem com al
# lab 2-ImputationMethods.R amb aregImpute: mitjana de les 5 per a les numèriques
# i, per a les categòriques, la categoria que surt més vegades.
for (v in vars_imp) {
  falta <- is.na(dades[[v]])
  if (!any(falta)) next
  valors <- imp$imp[[v]]
  stopifnot(nrow(valors) == sum(falta))
  if (is.numeric(dm[[v]])) {
    dades[[v]][falta] <- rowMeans(valors)
  } else {
    dades[[v]][falta] <- apply(valors, 1, function(r) moda(as.character(r)))
  }
}
# Coherència SITPROF-RELAECON per a les files imputades
fix_no_ocupat <- dades$RELAECON != "Ocupado" & dades$SITPROF != "No aplica"
dades$SITPROF[fix_no_ocupat] <- "No aplica"
fix_ocupat <- dades$RELAECON == "Ocupado" & dades$SITPROF %in% c("No aplica", "No consta")
moda_sitprof <- moda(dades$SITPROF[es_train & dades$RELAECON == "Ocupado" & dades$SITPROF != "No aplica"])
dades$SITPROF[fix_ocupat] <- moda_sitprof
cat("Correccions de coherència SITPROF:", sum(fix_no_ocupat), "+", sum(fix_ocupat), "\n")
stopifnot(!anyNA(dades))

## 6.5 Validació de la imputació (comparació abans vs després) [Activity #2] ----
# "Activity #2 - Comparisson before vs after": la distribució dels valors imputats
# s'ha d'assemblar a la dels observats (densitats com al lab de kNN-Imputation).
# par(mfrow = c(1, 2))
obs <- !as.logical(dades$GRADO_SATISF_NA) & es_train
plot(density(dades$GRADO_SATISF[obs], bw = 0.5), lwd = 2, main = "GRADO_SATISF (train)",
     xlab = "Observat (negre) vs imputat (vermell)")
lines(density(dades$GRADO_SATISF[!obs & es_train], bw = 0.5), col = "red", lwd = 2)
obs2 <- dades$INGR_HOG_NC == 0 & es_train
plot(density(dades$INGR_HOG_ORD[obs2], bw = 0.5), lwd = 2, main = "INGR_HOG_ORD (train)",
     xlab = "Observat (negre) vs imputat (vermell)")
lines(density(dades$INGR_HOG_ORD[!obs2 & es_train], bw = 0.5), col = "red", lwd = 2)
par(mfrow = c(1, 1))
cat("GRADO_SATISF observat vs imputat (train):\n")
print(rbind(observat = summary(dades$GRADO_SATISF[obs]), imputat = summary(dades$GRADO_SATISF[!obs & es_train])))
anotar("MICE (m=5, maxit=10, pmm/polyreg, seed=500, model ajustat només amb train via 'ignore') per a GRADO_SATISF, INGR_HOG_ORD, NIVELEST, RELAECON i SITPROF. Es guarden els indicadors GRADO_SATISF_NA i INGR_HOG_NC.")


# 7. OUTLIERS (només train) ====================================================
titol("7. OUTLIERS")
# Preprocessing II i lab 02_deteccioOutliers.R. Primer els detectem amb
# diversos mètodes (univariants i multivariants) i després decidim què fer-ne
# segons la diapositiva "Practice of detecting outliers": eliminar, ponderar,
# estimació robusta o tractar-los com a missing. Només amb train.
tr <- dades[es_train, ]
tr$LOG_Y <- log(y)
tr$DESPESA_NIT <- y / tr$NPERNOC

## 7.1 Detecció univariant: IQR (lleus/extrems), Z-score i Hampel [Lab 02] -----
# Boxplot de Tukey (apunts, mètode 3.2): lleus fora de Q1 - 1.5·IQR i Q3 + 1.5·IQR,
# extrems amb 3·IQR. També el z-score (|z| > 3) i Hampel (mediana ± 3·MAD), que
# són al lab.
univariant <- function(x) {
  q <- quantile(x, c(.25, .75)); iqr <- q[2] - q[1]; md <- mad(x, constant = 1)
  c(IQR_lleus  = sum(x < q[1] - 1.5 * iqr | x > q[2] + 1.5 * iqr),
    IQR_extrems = sum(x < q[1] - 3 * iqr | x > q[2] + 3 * iqr),
    Z_3        = sum(abs(scale(x)) > 3),
    Hampel     = if (md > 0) sum(abs(x - median(x)) > 3 * md) else NA,
    min = min(x), max = max(x))
}
vars_out <- c("GASTOFI_TOTAL", "LOG_Y", "DESPESA_NIT", "NPERNOC", "LOG_NPERNOC", "EDAD",
              "MIEMV", "MIEMV_15MENOS", "MH")
tr$GASTOFI_TOTAL <- y
taula_out <- t(sapply(tr[, vars_out], univariant))
print(round(taula_out, 2))
par(mfrow = c(1, 4))
for (v in c("GASTOFI_TOTAL", "LOG_Y", "NPERNOC", "LOG_NPERNOC")) boxplot(tr[[v]], main = v, col = "skyblue")
par(mfrow = c(1, 1))

# Test de Rosner (lab 02): detecta diversos outliers alhora, però assumeix
# normalitat. Per això l'apliquem al log del target, que és gairebé simètric.
ros <- EnvStats::rosnerTest(tr$LOG_Y, k = 10)
cat("Test de Rosner sobre log(target): outliers detectats =", sum(ros$all.stats$Outlier), "\n")
print(ros$all.stats[, c("i", "Value", "R.i+1", "lambda.i+1", "Outlier")])

## 7.2 Detecció multivariant: Mahalanobis i LOF [Teoria: Preprocessing II] ------
X_mv <- as.matrix(tr[, c("LOG_Y", "LOG_NPERNOC", "EDAD", "MIEMV", "MH", "GRADO_SATISF", "INGR_HOG_ORD")])
d_mah  <- mahalanobis(X_mv, colMeans(X_mv), cov(X_mv))
cutoff <- qchisq(p = 0.99, df = ncol(X_mv))
cat(sprintf("Mahalanobis: %d observacions per sobre de chi2(0.99, %d) = %.2f\n",
            sum(d_mah > cutoff), ncol(X_mv), cutoff))
plot(density(d_mah), main = "Distància de Mahalanobis (train)", xlab = "D^2")
abline(v = cutoff, col = "red", lty = 2)

# LOF (apunts, mètode 3.4): compara la densitat local d'un punt amb la dels seus
# veïns. Si el LOF és més gran que 1, el punt és en una zona més buida.
lof_scores <- suppressWarnings(Rlof::lof(scale(X_mv), k = 10))
lof_scores[!is.finite(lof_scores)] <- 1       # empats exactes (duplicats) -> densitat com els veïns
cat("LOF (k=10): observacions amb LOF > 1.5 =", sum(lof_scores > 1.5), "\n")
cat("Top 10 LOF:\n")
print(head(cbind(tr[order(-lof_scores), c("ID", "NPERNOC", "TIPOVIAJ", "ALOJAPRIN")],
                 GASTOFI_TOTAL = y[order(-lof_scores)], LOF = round(sort(lof_scores, decreasing = TRUE), 2)), 10))
plot(density(lof_scores), main = "Local Outlier Factor (train, k=10)", xlab = "LOF")
abline(v = 1.5, col = "red", lty = 2)

cat("Top 10 despeses (train):\n")
print(head(cbind(tr[order(-y), c("NPERNOC", "TIPOVIAJ", "TRANSPRIN", "ALOJAPRIN", "PAISDEST")],
                 GASTOFI_TOTAL = sort(y, decreasing = TRUE)), 10))

## 7.3 Indicadors d'outlier (per a anàlisis de sensibilitat als models) ---------
# Decisió: no n'eliminem cap. Els viatges més cars són reals (vols llargs, estades
# llargues) i a la teoria es diu que eliminar-los "no és la millor solució" i que
# només es treuen els casos clarament falsos. A l'Informe Tècnic, aquests casos
# serien "esdeveniments rars informatius": es mantenen i es documenten. Guardem
# igualment els indicadors per si els volem fer servir als models.
q_y <- quantile(y, c(.25, .75)); iqr_y <- diff(q_y)
q_l <- quantile(log(y), c(.25, .75)); iqr_l <- diff(q_l)
outliers_train <- data.frame(
  ID              = tr$ID,
  OUT_Y_EXTREM    = as.integer(y > q_y[2] + 3 * iqr_y),
  OUT_LOGY_IQR    = as.integer(log(y) < q_l[1] - 1.5 * iqr_l | log(y) > q_l[2] + 1.5 * iqr_l),
  OUT_ROSNER      = as.integer(seq_along(y) %in% ros$all.stats$Obs.Num[ros$all.stats$Outlier]),
  OUT_MAHALANOBIS = as.integer(d_mah > cutoff),
  OUT_LOF         = as.integer(lof_scores > 1.5))
outliers_train$N_CRITERIS <- rowSums(outliers_train[, -1])
cat("Outliers per criteri (train):\n"); print(colSums(outliers_train[, -1] > 0))
anotar(paste("Outliers: les despeses extremes són plausibles (viatges en avió, a l'estranger, llargs o",
             "per feina) i NO s'han detectat errors -> es MANTENEN (esdeveniments rars informatius;",
             "eliminar-los no és la millor solució i el test també en tindrà). Tractament: transformació",
             "logarítmica (NPERNOC i target) i indicadors d'outlier a 'outliers_train' per provar als",
             "scripts de models (amb CV) si convé ponderar-los o excloure'ls de l'entrenament."))
rm(tr)


# 8. FEATURE ENGINEERING =======================================================
titol("8. FEATURE ENGINEERING")
## 8.1 Extracció de característiques (agregats, indicadors sintètics i binaris) --
# Apunts, mètode 3.14 i diapositiva "Feature Extraction": agregats (sumes de
# variables), indicadors sintètics i indicadors binaris basats en el coneixement
# del problema. Per exemple, ALOJA_MERCAT diu si l'allotjament és de pagament,
# i MATEIXA_CCAA si el viatge és dins la pròpia comunitat (sol ser més barat).
dades$N_ACTIVITATS    <- rowSums(dades[, vars_acti] == "Sí")              # agregat d'activitats
vars_gasto <- c("GASTO_ALOJA", "GASTO_TRANS", "GASTO_BAREST", "GASTO_ACT", "GASTO_BIENDUR", "GASTO_RESTO")
dades$N_TIPUS_DESPESA <- rowSums(dades[, vars_gasto] == "Sí") + (dades$PAQUETE == "Sí")
dades$N_TIPUS_ACOMP   <- rowSums(dades[, setdiff(vars_viaja, "VIAJA_SOLO")] == "Sí")
dades$MATEIXA_CCAA    <- as.integer(dades$CCAA_RESIDENCIA == dades$CCAADEST)   # viatge dins la CCAA
dades$PROP_LLAR_VIATJA <- dades$MIEMV / dades$MH                             # part de la llar que viatja
dades$ACTI_NA         <- as.integer(dades$ACTI_GOLF %in% c("No consta"))      # bloc de no-resposta

## 8.2 Quantificació de variables ordinals (categòrica -> numèrica) -------------
# Diapositiva "Preprocessing Steps" (Preprocessing I): "Quantifying a nominal
# variable (categ. -> numeric)". Per a variables ordenades (estudis, mida del
# municipi...) un número respecta l'ordre i al KNN li va millor que 4 dummies.
nivelest_map <- c("Educación primaria o inferior" = 1, "Educación secundaria, primera etapa" = 2,
                  "Educación secundaria, segunda etapa" = 3, "Educación superior" = 4)
urba_map     <- c("Zona escasamente poblada" = 1, "Zona media" = 2, "Zona muy poblada" = 3)
dades$NIVELEST_ORD <- unname(nivelest_map[dades$NIVELEST])
dades$URBA_ORD     <- unname(urba_map[dades$URBA])
stopifnot(!anyNA(dades[, c("NIVELEST_ORD", "URBA_ORD", "INGR_HOG_ORD", "TAMAMU_ORD")]))

## 8.3 Recodificació: agrupar modalitats minoritàries -------------------------
# Diapositiva "Transformación de Características" (PPT-MissingFE): "Recodificación:
# agrupar categorías minoritarias". Una categoria amb 5 viatges no s'aprèn bé i, a
# més, pot no sortir en algun fold de la CV. Els llindars es calculen NOMÉS amb
# train (n < N_MIN_NIVELL); qualsevol modalitat de test no vista també va a "Altres".
# El llindar és un hiperparàmetre: el vam triar comparant 30, 20, 10 i 5 amb la CV
# per grups. Amb 30, "Crucero" (21 viatges i 2.215 EUR de mitjana) acabava a
# "Altres" amb el multipropietat (211 EUR) i l'error en creuers es disparava; amb
# 10 es manté com a modalitat pròpia i l'RMSE baixa d'1 a 2 euros a cada repetició.
# Ordinals amb agrupació semàntica (per no trencar l'ordre):
dades$NESTR_PPAL[dades$NESTR_PPAL %in% c("1 estrella", "2 estrellas")] <- "1-2 estrellas"
dades$ANT_PAQ[dades$ANT_PAQ %in% c("En el mismo día", "de 2 a 7 días", "de 8 a 15 días",
                                   "de 16 a 30 días")] <- "30 días o menos"
vars_agrupar <- c("MOTIV", "TIPOVIAJ", "ALOJAPRIN", "TRANSPRIN", "PROVDEST", "CCAADEST",
                  "RESERV_TRANSP", "RESERV_ALOJA", "RESERV_PAQ", "ANT_PAQ", "ANT_TRANSP",
                  "ANT_ALOJA", "PAGO_ALOJA", "PAGO_TRANS", "PAGO_MANUT", "SITPROF", "ECIVIL",
                  "CCAA_RESIDENCIA", "PAISDEST", "NESTR_PPAL")
nivells_agrupats <- list()
for (v in vars_agrupar) {
  freq <- table(dades[[v]][es_train])
  rars <- names(freq)[freq < N_MIN_NIVELL]
  if (length(rars) == 0 && all(dades[[v]][!es_train] %in% names(freq))) next
  mantenir <- setdiff(names(freq), rars)
  dades[[v]] <- ifelse(dades[[v]] %in% mantenir, dades[[v]], "Altres")
  nivells_agrupats[[v]] <- rars
}
cat("Modalitats agrupades a 'Altres' (n train <", N_MIN_NIVELL, "):\n"); str(nivells_agrupats)
anotar(sprintf("Modalitats amb menys de %d casos a train agrupades a 'Altres' (llindars calculats amb train); estrelles 1-2 i antelació del paquet <=30 dies agrupades semànticament.", N_MIN_NIVELL))

## 8.4 Transformacions --------------------------------------------------------
# LOG_NPERNOC ja està creada (les nits són molt asimètriques: "logaritmos para
# corregir sesgos"). L'estandardització z-score NO la fem aquí: la fa cada model
# dins de la validació creuada (p. ex. preProcess center/scale al KNN), així la
# mitjana i la desviació típica no surten mai de dades de validació.
cat(sprintf("Asimetria NPERNOC: %.2f -> LOG_NPERNOC: %.2f\n",
            e1071::skewness(dades$NPERNOC[es_train]), e1071::skewness(dades$LOG_NPERNOC[es_train])))
anotar("Noves variables: N_ACTIVITATS, N_TIPUS_DESPESA, N_TIPUS_ACOMP, MATEIXA_CCAA, PROP_LLAR_VIATJA, ALOJA_MERCAT, ACTI_NA, LOG_NPERNOC i ordinals NIVELEST_ORD, INGR_HOG_ORD, TAMAMU_ORD, URBA_ORD.")


# 9. CONJUNT FINAL: TIPUS, CODIFICACIÓ I SELECCIÓ PER FILTRES ==================
titol("9. CONJUNT FINAL I CODIFICACIÓ")
## 9.1 Factors amb els nivells de train ---------------------------------------
vars_pred <- setdiff(names(dades), "ID")
vars_fac  <- vars_pred[sapply(dades[, vars_pred], is.character)]
vars_num  <- setdiff(vars_pred, vars_fac)
for (v in vars_fac) {
  niv <- sort(unique(dades[[v]][es_train]))
  fora <- !dades[[v]] %in% niv
  if (any(fora)) {                       # seguretat: modalitat de test no vista a train
    dades[[v]][fora] <- if ("Altres" %in% niv) "Altres" else moda(dades[[v]][es_train])
    cat("  Avís:", sum(fora), "valors de test de", v, "recodificats\n")
  }
  dades[[v]] <- factor(dades[[v]], levels = niv)
}

train <- data.frame(dades[es_train, vars_pred], GASTOFI_TOTAL = y, check.names = FALSE)
test  <- data.frame(ID = id_test, dades[!es_train, vars_pred], check.names = FALSE)
rownames(train) <- rownames(test) <- NULL
stopifnot(!anyNA(train), !anyNA(test), identical(names(train)[-ncol(train)], names(test)[-1]))
cat("Train final:", dim(train), " | Test final:", dim(test), "\n")

## 9.2 Selecció per filtres (informativa) [Teoria: filters / embedded] ---------
# Apunts 3.6.1 (mètode 3.13): filtres (tests estadístics, correlacions),
# wrappers i embedded. Aquí només fem rànquings per entendre quines variables
# pesen més. La selecció de debò la fan els models amb validació creuada.
# (a) Relació individual amb el target: Spearman (numèriques) i Kruskal-Wallis
#     (categòriques; epsilon^2 = H/(n-1)). Només amb train.
rel_num <- sapply(vars_num, function(v) abs(cor(train[[v]], y, method = "spearman")))
rel_fac <- sapply(vars_fac, function(v) unname(kruskal.test(x = y, g = train[[v]])$statistic) / (length(y) - 1))
ranking_filtres <- data.frame(variable = c(vars_num, vars_fac),
                              tipus = c(rep("numèrica", length(vars_num)), rep("factor", length(vars_fac))),
                              mesura = c(rep("|rho Spearman|", length(vars_num)), rep("epsilon2 Kruskal", length(vars_fac))),
                              valor = round(c(rel_num, rel_fac), 4))
ranking_filtres <- ranking_filtres[order(-ranking_filtres$valor), ]
cat("Top 20 variables segons filtres estadístics:\n"); print(head(ranking_filtres, 20), row.names = FALSE)

# (b) Associació entre predictors categòrics (V de Cramér > 0.9)
parelles <- combn(vars_fac, 2)
vc <- apply(parelles, 2, function(p) cramerV(train[[p[1]]], train[[p[2]]]))
alta_assoc <- data.frame(var1 = parelles[1, ], var2 = parelles[2, ], V = round(vc, 3))
alta_assoc <- alta_assoc[alta_assoc$V > 0.9, ]
alta_assoc <- alta_assoc[order(-alta_assoc$V), ]
cat("Parelles de factors amb V de Cramér > 0.9 (la majoria comparteixen el filtre 'No aplica'):\n")
print(head(alta_assoc, 25), row.names = FALSE)

# (c) Mètode 'embedded': importància d'un Random Forest (ranger) [Lab 4-FE]
rf_imp <- ranger::ranger(GASTOFI_TOTAL ~ ., data = train, num.trees = 500,
                         importance = "impurity", seed = SEED)
importancia <- sort(rf_imp$variable.importance, decreasing = TRUE)
importancia <- round(100 * importancia / sum(importancia), 2)
cat("Top 20 importància Random Forest (% impuresa):\n"); print(head(importancia, 20))
par(mar = c(4, 12, 3, 1))
barplot(rev(head(importancia, 25)), horiz = TRUE, las = 1, cex.names = .7, col = "skyblue",
        main = "Importància (ranger, impuresa) - top 25", xlab = "%")
par(mar = c(5, 4, 4, 2) + .1)
anotar("Selecció de variables: només s'eliminen constants i redundants exactes. Els rànquings (filtres i RF) es desen; la selecció final la fan els models (02-06) amb validació creuada.")

## 9.3 Versió numèrica one-hot (per a KNN i XGBoost) [Teoria: fastDummies] -----
# KNN i XGBoost necessiten una matriu numèrica. Convertim cada factor en
# indicadors 0/1 amb fastDummies::dummy_cols(), la funció que surt a l'apunt
# 3.6.2 (mètode 3.14). Traiem la primera categoria per no tenir columnes
# redundants.
a_dummies <- function(df) {
  d <- fastDummies::dummy_cols(df, select_columns = vars_fac, remove_first_dummy = TRUE,
                               remove_selected_columns = TRUE)
  d
}
train_num <- a_dummies(train[, vars_pred])
test_num  <- a_dummies(test[, vars_pred])
stopifnot(identical(names(train_num), names(test_num)))
names(train_num) <- names(test_num) <- make.names(names(train_num), unique = TRUE)
# Columnes constants a train i combinacions lineals exactes (calculat només amb train)
zv <- caret::nearZeroVar(train_num, saveMetrics = TRUE)$zeroVar
lc <- caret::findLinearCombos(as.matrix(train_num[, !zv]))
treure <- unique(c(names(train_num)[zv], names(train_num[, !zv])[lc$remove]))
train_num <- train_num[, setdiff(names(train_num), treure)]
test_num  <- test_num[, names(train_num)]
cat("One-hot: ", ncol(train_num), " columnes (eliminades ", length(treure),
    " constants o combinacions lineals exactes)\n", sep = "")
stopifnot(!anyNA(train_num), !anyNA(test_num), identical(names(train_num), names(test_num)))


# 10. PARTICIONS PER A LA VALIDACIÓ (Tema 3) ===================================
titol("10. PARTICIONS DE VALIDACIÓ")
# Fixem aquí les particions perquè TOTS els models es comparin amb les mateixes:
# (a) Hold-out intern 80/20 estratificat pel target (createDataPartition, com al
#     lab de KNN regressió). El 20% és el "test intern" per detectar overfitting,
#     que és el que ens demanen ensenyar a la defensa.
# (b) 10-fold CV (apunts, mètode 2.2; "valors habituals són 5 o 10") sobre el
#     train intern, per triar hiperparàmetres, i sobre tot el train, per a les
#     prediccions fora de fold. Es guarden en el format 'index' de caret.
# (c) Els viatges idèntics (secció 4) van sempre junts. Si un viatge és a
#     validació i el seu bessó a entrenament, el model ja l'ha vist i l'error de
#     validació surt massa optimista, sobretot per als models que memoritzen
#     (KNN amb pesos 1/d, arbres molt profunds). Els Tips de boosting ho diuen
#     clar: cal "un conjunto de validación independiente del de entrenamiento".
#     Per això el hold-out es fa per grups (estratificat pel target mitjà del
#     grup) i els folds amb caret::groupKFold (k-fold on cada grup va sencer a
#     un sol fold). A test, els viatges idèntics a train els resol la regla de
#     duplicats de 07; per a la resta, aquesta validació és la que s'hi assembla.
grup_y <- tapply(y, grup_dup, mean)                   # target mitjà de cada grup
set.seed(SEED)
grups_intern <- as.integer(names(grup_y))[caret::createDataPartition(as.vector(grup_y), p = 0.8, list = FALSE)[, 1]]
idx_train_intern <- which(grup_dup %in% grups_intern)
set.seed(SEED)
folds_intern <- caret::groupKFold(grup_dup[idx_train_intern], k = 10)
set.seed(SEED)
folds_complet <- caret::groupKFold(grup_dup, k = 10)
# Comprovació: cap grup queda partit entre entrenament i validació
creua <- function(grups, folds) sum(sapply(folds, function(tr)
  length(intersect(grups[tr], grups[-tr]))))
stopifnot(!length(intersect(grup_dup[idx_train_intern], grup_dup[-idx_train_intern])),
          creua(grup_dup[idx_train_intern], folds_intern) == 0, creua(grup_dup, folds_complet) == 0)
cat("Train intern:", length(idx_train_intern), " | Test intern:", length(y) - length(idx_train_intern), "\n")
cat("Mitjana target train intern vs test intern:",
    round(mean(y[idx_train_intern]), 1), "vs", round(mean(y[-idx_train_intern]), 1), "\n")
anotar(paste0("Particions per grups: els ", sum(table(grup_dup) > 1), " grups de viatges idèntics van sencers ",
              "a un sol costat (hold-out 80/20 i 10 folds amb groupKFold), perquè la validació sigui independent."))


# 11. METADADES I DESAR ========================================================
titol("11. DESAR RESULTATS")
derivades <- c("GRADO_SATISF_NA", "INGR_HOG_NC", "INGR_HOG_ORD", "LOG_NPERNOC", "ALOJA_MERCAT",
               "TAMAMU_ORD", "N_ACTIVITATS", "N_TIPUS_DESPESA", "N_TIPUS_ACOMP", "MATEIXA_CCAA",
               "PROP_LLAR_VIATJA", "ACTI_NA", "NIVELEST_ORD", "URBA_ORD")
tractament <- setNames(rep("", length(vars_pred)), vars_pred)
afegir <- function(vars, txt) {
  vars <- intersect(vars, vars_pred)
  tractament[vars] <<- ifelse(tractament[vars] == "", txt, paste0(tractament[vars], "; ", txt))
}
afegir(names(n_corregides)[n_corregides > 0], "tipografies corregides")
afegir(resum_estr$variable[resum_estr$no_aplica + resum_estr$no_consta > 0],
       "missing estructural -> 'No aplica'; no-resposta -> 'No consta'")
afegir(names(nivells_agrupats), sprintf("modalitats amb n<%d a train -> 'Altres'", N_MIN_NIVELL))
tractament[tractament == ""] <- "Sense canvis"
tractament[c("GRADO_SATISF", "INGR_HOG_ORD", "NIVELEST", "RELAECON")] <- "Imputada amb MICE (model ajustat amb train)"
tractament["SITPROF"] <- "No aplica si no ocupat; imputada amb MICE (37 casos)"
tractament["CCAA_RESIDENCIA"] <- "Codi numèric -> nom de la CCAA (nominal)"
tractament[derivades] <- "Variable derivada (feature engineering)"
tractament["INGR_HOG_ORD"] <- "Derivada (ordinal d'INGR_HOG); 'No contesta' imputat amb MICE"
metadata <- data.frame(
  variable = vars_pred,
  tipus    = ifelse(vars_pred %in% vars_fac, "factor", "numèrica"),
  nivells_o_rang = sapply(vars_pred, function(v) if (v %in% vars_fac) as.character(nlevels(train[[v]]))
                          else paste0("[", round(min(train[[v]]), 2), ", ", round(max(train[[v]]), 2), "]")),
  origen   = ifelse(vars_pred %in% derivades, "derivada", "original"),
  tractament = unname(tractament[vars_pred]),
  stringsAsFactors = FALSE)
metadata <- rbind(metadata, data.frame(variable = TARGET, tipus = "numèrica (resposta)",
                                       nivells_o_rang = paste0("[", min(y), ", ", max(y), "]"),
                                       origen = "original", tractament = "Sense canvis; es desa també log(y)"))

dades_preprocessades <- list(
  train = train, test = test,                       # versió amb factors (arbres, RF, ...)
  train_num = train_num, test_num = test_num,       # versió numèrica one-hot (KNN, XGBoost)
  y = y, y_log = log(y), id_train = train_raw$ID, id_test = id_test,
  particions = list(idx_train_intern = idx_train_intern, folds_intern = folds_intern,
                    folds_complet = folds_complet, grup_dup = grup_dup, seed = SEED),
  outliers_train = outliers_train,
  vars = list(factors = vars_fac, numeriques = vars_num, derivades = derivades,
              eliminades = c("ID (identificador)", vars_eliminar), one_hot_eliminades = treure),
  ranking_filtres = ranking_filtres, importancia_rf = importancia,
  nivells_agrupats = nivells_agrupats, missings_estructurals = resum_estr,
  metadata = metadata, decisions = decisions,
  info = list(data = Sys.time(), R = R.version.string, mice = as.character(packageVersion("mice"))))

saveRDS(dades_preprocessades, file.path(DIR_DADES, "dades_preprocessades.rds"))
write.csv(train, file.path(DIR_DADES, "train_preprocessat.csv"), row.names = FALSE, fileEncoding = "UTF-8")
write.csv(test,  file.path(DIR_DADES, "test_preprocessat.csv"),  row.names = FALSE, fileEncoding = "UTF-8")
write.csv(metadata, file.path(DIR_DADES, "metadata_preprocessat.csv"), row.names = FALSE, fileEncoding = "UTF-8")
invisible(dev.off())

cat("\nFitxers desats a:", DIR_DADES, "\n",
    " - dades_preprocessades.rds\n  - train_preprocessat.csv / test_preprocessat.csv\n",
    " - metadata_preprocessat.csv\n  - informe_preprocessing.pdf\n")
titol("RESUM DE DECISIONS")
cat(paste0(seq_along(decisions), ". ", decisions, collapse = "\n"), "\n")
