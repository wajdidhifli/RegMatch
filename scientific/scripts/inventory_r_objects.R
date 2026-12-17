args <- commandArgs(trailingOnly=TRUE)
root <- normalizePath(if(length(args))args[1] else '.')
cregmap <- Sys.getenv("GBM_CREGMAP_ROOT", unset = if (dir.exists(file.path(root, "../GBMcRegMap"))) dirname(root) else file.path(dirname(root), "gbm-cregmap"))
if (!dir.exists(file.path(cregmap, "GBMcRegMap"))) stop("Set GBM_CREGMAP_ROOT to the checkout containing GBMcRegMap/")
source(file.path(cregmap, 'GBMcRegMap/R/fct_defineClasses.R'))
rows <- list()
for(path in list.files(file.path(cregmap, 'GBMcRegMap/data'),pattern='\\.rda$',full.names=TRUE)) {
  env <- new.env()
  ids <- load(path,envir=env)
  for(id in ids) {
    x <- env[[id]]
    expr <- if(isS4(x) && 'expression' %in% slotNames(x)) slot(x,'expression') else NULL
    rows[[length(rows)+1]] <- data.frame(file=basename(path),object=id,
      class=paste(class(x),collapse=';'),dimensions=paste(dim(x),collapse='x'),
      slots=if(isS4(x))paste(slotNames(x),collapse=';') else '',
      expression_dimensions=paste(dim(expr),collapse='x'),
      expression_all_na=if(is.null(expr))NA else all(is.na(expr)))
  }
}
write.csv(do.call(rbind,rows),file.path(root,'scientific/reports/g1/r_object_inventory.csv'),row.names=FALSE)
load(file.path(cregmap, 'GBMcRegMap/data/mchRMO.rda'))
writeLines(capture.output(str(mchRMO,max.level=1)),file.path(root,'scientific/reports/g1/patient_object_structure.txt'))
write.csv(mchRMO@seuratObject@meta.data,file.path(root,'scientific/reports/g1/patient_seurat_metadata.csv'))
