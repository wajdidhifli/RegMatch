args<-commandArgs(trailingOnly=TRUE)
root<-normalizePath(if(length(args))args[1] else '.')
cregmap <- Sys.getenv("GBM_CREGMAP_ROOT", unset = if (dir.exists(file.path(root, "../GBMcRegMap"))) dirname(root) else file.path(dirname(root), "gbm-cregmap"))
if (!dir.exists(file.path(cregmap, "GBMcRegMap"))) stop("Set GBM_CREGMAP_ROOT to the checkout containing GBMcRegMap/")
load(file.path(cregmap, 'GBMcRegMap/data/geneConversionDB.rda'))
edges<-read.csv(file.path(root,'scientific/reports/g1/r_assets/network_edges.csv'))
symbols<-unique(c(geneConversionDB[['hgnc_symbol.1']][,1],
                 geneConversionDB[['external_synonym']][,1],
                 geneConversionDB[['external_synonym']][,2],edges$regulator,edges$target))
symbols<-symbols[!is.na(symbols)&nzchar(symbols)]
write.csv(data.frame(original_symbol=symbols,R_name=make.names(symbols,unique=FALSE)),
 file.path(root,'scientific/reports/published_pipeline/R_name_registry.csv'),row.names=FALSE)
