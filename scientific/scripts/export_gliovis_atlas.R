# Export pinned public GlioVis sources separately; never concatenate incompatible units.
args<-commandArgs(trailingOnly=TRUE)
root<-normalizePath(if(length(args))args[1] else '.')
src<-file.path(root,'scientific/sources/gliovis')
out<-file.path(root,'scientific/reports/published_pipeline/gliovis')
dir.create(out,recursive=TRUE,showWarnings=FALSE)
atlas<-colnames(read.csv(file.path(root,'patient_influence_full.csv'),row.names=1,check.names=FALSE,nrows=1))
canonical<-function(x)gsub('[^[:alnum:]]','',x)
if(anyDuplicated(canonical(atlas)))stop('Ambiguous normalized atlas sample IDs')
studies<-c('Bao','Donson','Ducray','Gill','Gravendeel','Grzmil','Ivy_GAP','Kwom',
 'Li','Murat','Oh','Reifenberger','Rembrandt','TCGA_GBM','Vital','Walsh')
inventory<-list();links<-list()
for(study in studies){
 x<-readRDS(file.path(src,paste0(study,'.Rds')))
 if(!all(c('pData','expr') %in% names(x)))stop(paste('Unexpected source schema',study))
 phenotype<-x$pData;expression<-x$expr
 if(!'Sample' %in% names(expression))stop('No explicit expression sample IDs')
 source_ids<-as.character(expression$Sample)
 if(anyDuplicated(source_ids))stop('Duplicate source sample IDs')
 # Remove named phenotype covariates, including the expression table's generic Subtype.
 genes<-setdiff(names(expression),union(names(phenotype),'Subtype'))
 if(any(!vapply(expression[genes],is.numeric,logical(1))))stop(paste('Unrecognized nonnumeric gene columns',study))
 matrix<-t(as.matrix(expression[genes]));colnames(matrix)<-source_ids
 if(anyDuplicated(rownames(matrix)))stop('Duplicate expression feature IDs')
 write.csv(phenotype,file.path(out,paste0(study,'_phenotype.csv')))
 exact<-match(source_ids,atlas)
 normalized<-match(canonical(source_ids),canonical(atlas))
 hit<-ifelse(!is.na(exact),exact,normalized)
 valid<-which(!is.na(hit))
 if(anyDuplicated(hit[valid]))stop(paste('Ambiguous source-to-atlas matching',study))
 metadata_ids<-if('Sample' %in% names(phenotype))as.character(phenotype$Sample) else rownames(phenotype)
 for(i in valid){
  annotation<-match(source_ids[i],metadata_ids)
  donor<-if(!is.na(annotation)&&'Patient_ID' %in% names(phenotype))as.character(phenotype$Patient_ID[annotation]) else NA_character_
  links[[length(links)+1]]<-data.frame(study=study,source_sample_id=source_ids[i],atlas_id=atlas[hit[i]],
   match_type=if(!is.na(exact[i]))'exact' else 'unique punctuation-normalized sample identifier',
   source_patient_id=donor,patient_id_status=if(is.na(donor))'not available' else 'deposited Patient_ID; clinical grouping audit pending')
 }
 file<-file.path(out,paste0(study,'_expression.csv.gz'))
 con<-gzfile(file,'wt');write.csv(matrix,con);close(con)
 inventory[[study]]<-data.frame(study=study,source_profiles=ncol(matrix),gene_columns=nrow(matrix),
  atlas_profiles_linked=length(valid),exact_links=sum(!is.na(exact)),
  normalized_id_links=sum(is.na(exact)&!is.na(normalized)),
  minimum=min(matrix,na.rm=TRUE),maximum=max(matrix,na.rm=TRUE),
  missing_values=sum(is.na(matrix)),metadata_columns=paste(names(phenotype),collapse=';'))
 cat(study,':',length(valid),'atlas links;',nrow(matrix),'expression columns\n')
 rm(x,phenotype,expression,matrix);gc(verbose=FALSE)
}
write.csv(do.call(rbind,inventory),file.path(out,'source_inventory.csv'),row.names=FALSE)
write.csv(do.call(rbind,links),file.path(out,'atlas_sample_links.csv'),row.names=FALSE)
writeLines(capture.output(sessionInfo()),file.path(out,'sessionInfo.txt'))
