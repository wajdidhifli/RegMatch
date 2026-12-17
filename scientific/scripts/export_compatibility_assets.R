# Read-only source-object audit. Never changes the application or original CSVs.
args <- commandArgs(trailingOnly=TRUE)
root <- normalizePath(if(length(args)) args[1] else '.')
cregmap <- Sys.getenv("GBM_CREGMAP_ROOT", unset = if (dir.exists(file.path(root, "../GBMcRegMap"))) dirname(root) else file.path(dirname(root), "gbm-cregmap"))
if (!dir.exists(file.path(cregmap, "GBMcRegMap"))) stop("Set GBM_CREGMAP_ROOT to the checkout containing GBMcRegMap/")
out <- file.path(root, 'scientific/reports/g1/r_assets')
dir.create(out, recursive=TRUE, showWarnings=FALSE)
suppressPackageStartupMessages(library(CoRegNet))
source(file.path(cregmap, 'GBMcRegMap/R/fct_defineClasses.R'))
for(n in c('mchRMO','ccleRMO','refinedGRN','ccleExpression'))
  load(file.path(cregmap, 'GBMcRegMap/data', paste0(n,'.rda')))
writeLines(capture.output(sessionInfo()), file.path(out,'sessionInfo.txt'))
writeLines(deparse(CoRegNet::regulatorInfluence),file.path(out,'regulatorInfluence_generic.R'))
method <- selectMethod('regulatorInfluence', c('coregnet','matrix'))
writeLines(deparse(method),file.path(out,'regulatorInfluence_method.R'))
x <- as.matrix(ccleExpression)
original_ids <- colnames(x)
canonical_ids <- gsub('[^[:alnum:]]','',original_ids)
if(anyDuplicated(canonical_ids))stop('Ambiguous expression identifiers')
colnames(x) <- canonical_ids
write.csv(data.frame(expression_id=original_ids,normalized_id=canonical_ids,
                    stored_influence_match=canonical_ids %in% colnames(ccleRMO@influence)),
          file.path(out,'ccle_identity_crosswalk.csv'),row.names=FALSE)
write.csv(x,file.path(out,'ccle_expression.csv'))
write.csv(mchRMO@influence,file.path(out,'patient_influence.csv'))
write.csv(ccleRMO@influence,file.path(out,'ccle_raw_influence.csv'))
joint <- mchRMO@seuratObject@assays$RNA@data
write.csv(as.matrix(joint[rownames(mchRMO@influence),colnames(ccleRMO@influence),drop=FALSE]),
          file.path(out,'ccle_joint_influence.csv'))
write.csv(data.frame(sample=colnames(joint),is_patient=colnames(joint) %in% colnames(mchRMO@influence),
                    is_ccle=colnames(joint) %in% colnames(ccleRMO@influence)),
          file.path(out,'joint_membership.csv'),row.names=FALSE)
adj <- refinedGRN@adjacencyList$bytf
edges <- do.call(rbind,lapply(names(adj),function(tf)do.call(rbind,lapply(c('act','rep'),function(s)
  data.frame(regulator=rep(tf,length(adj[[tf]][[s]])),target=adj[[tf]][[s]],
             sign=rep(ifelse(s=='act',1,-1),length(adj[[tf]][[s]])))))))
write.csv(edges,file.path(out,'network_edges.csv'),row.names=FALSE)
writeLines(capture.output(str(refinedGRN@inferenceParameters)),file.path(out,'network_parameters.txt'))
writeLines(capture.output(str(mchRMO@expression)),file.path(out,'patient_expression_slot.txt'))
for(setting in c('cohort_centered','uncentered')) {
  pred <- regulatorInfluence(refinedGRN,x,minTarg=1,is.scaled=(setting=='uncentered'))
  write.csv(pred,file.path(out,paste0('ccle_',setting,'.csv')))
}
# Fixed-mean single-sample sanity check uses CCLE means, explicitly NOT patient means.
single <- sweep(x[,'A1207',drop=FALSE],1,rowMeans(x),'-')
single_pred <- regulatorInfluence(refinedGRN,single,minTarg=1,is.scaled=TRUE)
write.csv(single_pred,file.path(out,'ccle_single_fixed_ccle_mean.csv'))
# A plausible setting is a reproduction candidate, not a recovered patient protocol.
writeLines('minTarg=1; cohort-centered and uncentered candidates; no patient means invented',
           file.path(out,'candidate_settings.txt'))
