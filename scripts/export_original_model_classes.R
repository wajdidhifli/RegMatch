# Read-only export of stored published class assignments; no new classifier or mapping.
args <- commandArgs(trailingOnly=TRUE)
root <- if(length(args)) args[1] else '.'
source(file.path(root,'../GBMcRegMap/R/fct_defineClasses.R'))
load(file.path(root,'../GBMcRegMap/data/ccleRMO.rda'))
ids <- colnames(ccleRMO@influence)
stopifnot(all(ids %in% names(ccleRMO@classificationInfluence1)))
classes <- data.frame(cRegMap.k7=as.character(ccleRMO@classificationInfluence1[ids]),
                     Verhaak=as.character(ccleRMO@classificationSota[ids]),row.names=ids)
out <- file.path(root,'data/quality/original_model_class_export.csv')
dir.create(dirname(out),recursive=TRUE,showWarnings=FALSE)
write.csv(classes,out)
