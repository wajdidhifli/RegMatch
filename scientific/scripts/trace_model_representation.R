# Point 1: trace stored raw/joint discrepancies without changing either source.
args <- commandArgs(trailingOnly=TRUE)
root <- normalizePath(if(length(args))args[1] else '.')
cregmap <- Sys.getenv("GBM_CREGMAP_ROOT", unset = if (dir.exists(file.path(root, "../GBMcRegMap"))) dirname(root) else file.path(dirname(root), "gbm-cregmap"))
if (!dir.exists(file.path(cregmap, "GBMcRegMap"))) stop("Set GBM_CREGMAP_ROOT to the checkout containing GBMcRegMap/")
out <- file.path(root,'scientific/reports/point1_model_representation')
dir.create(out,recursive=TRUE,showWarnings=FALSE)
source(file.path(cregmap, 'GBMcRegMap/R/fct_defineClasses.R'))
load(file.path(cregmap, 'GBMcRegMap/data/mchRMO.rda'))
load(file.path(cregmap, 'GBMcRegMap/data/ccleRMO.rda'))
s <- mchRMO@seuratObject
a <- s@assays$RNA
raw <- ccleRMO@influence
features <- intersect(rownames(a@data),rownames(raw))
models <- colnames(raw)
checks <- data.frame(
  check=c('joint_counts_vs_data_all_samples','joint_counts_vs_raw_models_shared_rows',
          'joint_data_vs_raw_models_shared_rows','joint_data_patients_vs_patient_influence'),
  max_absolute_error=c(max(abs(a@counts-a@data)),
    max(abs(as.matrix(a@counts[features,models])-raw[features,models])),
    max(abs(as.matrix(a@data[features,models])-raw[features,models])),
    max(abs(as.matrix(a@data[rownames(mchRMO@influence),colnames(mchRMO@influence)])-mchRMO@influence))))
write.csv(checks,file.path(out,'source_slot_checks.csv'),row.names=FALSE)
write.csv(as.matrix(a@counts[,models]),file.path(out,'stored_joint_model_counts.csv'))
write.csv(as.matrix(a@data[,models]),file.path(out,'stored_joint_model_data.csv'))
writeLines(capture.output(lapply(s@commands,function(x)x@params)),file.path(out,'stored_seurat_commands.txt'))
write.csv(mchRMO@descriptiveData,file.path(out,'atlas_studies.csv'),row.names=FALSE)
write.csv(ccleRMO@descriptiveData,file.path(out,'model_descriptive_data.csv'),row.names=FALSE)
writeLines(capture.output(sessionInfo()),file.path(out,'sessionInfo.txt'))
