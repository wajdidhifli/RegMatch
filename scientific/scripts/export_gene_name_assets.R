# Export the repository's stored mapping snapshot; no live annotation replacement.
args <- commandArgs(trailingOnly=TRUE)
root <- normalizePath(if(length(args))args[1] else '.')
cregmap <- Sys.getenv("GBM_CREGMAP_ROOT", unset = if (dir.exists(file.path(root, "../GBMcRegMap"))) dirname(root) else file.path(dirname(root), "gbm-cregmap"))
if (!dir.exists(file.path(cregmap, "GBMcRegMap"))) stop("Set GBM_CREGMAP_ROOT to the checkout containing GBMcRegMap/")
load(file.path(cregmap, 'GBMcRegMap/data/geneConversionDB.rda'))
out<-file.path(root,'scientific/reports/gene_names')
dir.create(out,recursive=TRUE,showWarnings=FALSE)
for(n in c('external_synonym','hgnc_symbol.1')){
  x<-geneConversionDB[[n]]
  write.csv(data.frame(approved_symbol=x[,1],source_identifier=x[,2]),
            file.path(out,paste0(n,'.csv')),row.names=FALSE)
}
writeLines(capture.output(sessionInfo()),file.path(out,'sessionInfo.txt'))
