# Export the published stored representation and joint coordinates without refitting.
args <- commandArgs(trailingOnly=TRUE)
root <- if(length(args)) args[1] else '.'
source(file.path(root,'../GBMcRegMap/R/fct_defineClasses.R'))
load(file.path(root,'../GBMcRegMap/data/mchRMO.rda'))
load(file.path(root,'../GBMcRegMap/data/ccleRMO.rda'))
out <- file.path(root,'data/published');dir.create(out,recursive=TRUE,showWarnings=FALSE)
write.csv(mchRMO@influence,file.path(out,'patient_influence.csv'))
joint <- mchRMO@seuratObject@assays$RNA@data
features <- rownames(mchRMO@influence)
if(!all(features %in% rownames(joint)) || !all(colnames(ccleRMO@influence) %in% colnames(joint))) stop('Published joint profiles missing')
if(max(abs(as.matrix(joint[features,colnames(mchRMO@influence)])-mchRMO@influence))>1e-10) stop('Patient representation mismatch')
write.csv(as.matrix(joint[features,colnames(ccleRMO@influence),drop=FALSE]),file.path(out,'model_influence.csv'))
write.csv(data.frame(regulator=features,available_in_joint=TRUE,present_in_raw_model_object=features %in% rownames(ccleRMO@influence)),file.path(out,'feature_coverage.csv'),row.names=FALSE)
message('Using all 539 stored joint-map model features. Raw model object is not substituted for the joint representation.')
patient_ids <- colnames(mchRMO@influence); model_ids <- colnames(ccleRMO@influence)
classes <- function(x,ids) {
 if(is.null(names(x)) || !all(ids %in% names(x))) stop('Class labels must have matching named sample identifiers')
 as.character(x[ids])
}
p <- data.frame(cRegMap.k7=classes(mchRMO@classificationInfluence1,patient_ids),row.names=patient_ids)
m <- data.frame(cRegMap.k7=classes(ccleRMO@classificationInfluence1,model_ids),Model_Type='Cell Line',
 Source='Published GBM-cRegMap CCLE object',Class_Provenance='Stored published classificationInfluence1',row.names=model_ids)
write.csv(p,file.path(out,'patient_metadata.csv'));write.csv(m,file.path(out,'model_metadata.csv'))
coords <- mchRMO@seuratObject@reductions$umap@cell.embeddings
if(!all(c(patient_ids,model_ids) %in% rownames(coords)))stop('Joint map identifiers missing')
colnames(coords)<-c('Map1','Map2')
write.csv(coords[c(patient_ids,model_ids),],file.path(out,'joint_coordinates.csv'))
message('Exported original influence, stored classes and joint coordinates; no new normalization or embedding fit.')
