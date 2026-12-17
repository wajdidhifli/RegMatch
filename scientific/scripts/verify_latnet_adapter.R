# Independent reference implementation fixture using unmodified published source.
source('scientific/sources/published_methods/LatNet.R')
out<-'scientific/reports/published_pipeline'
dir.create(out,recursive=TRUE,showWarnings=FALSE)
set.seed(20261115)
ref<-data.frame(A=rnorm(40),B=rnorm(40),R=rnorm(40))
ref$Y<-2*ref$A-0.7*ref$B-1.2*ref$R+0.4*ref$A*ref$B+rnorm(40,sd=0.05)
rownames(ref)<-paste0('reference_',seq_len(nrow(ref)))
query<-data.frame(A=c(0.3,-1,0.8),B=c(-0.2,0.7,-0.4),R=c(0.5,0.2,-0.6),Y=NA_real_)
rownames(query)<-paste0('query_',seq_len(nrow(query)))
result<-.estimatePerturbation(c('Y','A B','R'),ref,query)
single<-.estimatePerturbation(c('Y','A B','R'),ref,query[1,,drop=FALSE])
stopifnot(abs(single$Target.pred-result$Target.pred[1])<1e-12)
write.csv(t(ref),file.path(out,'latnet_fixture_reference.csv'))
write.csv(t(query[,c('A','B','R')]),file.path(out,'latnet_fixture_query.csv'))
write.csv(data.frame(sample=rownames(query),prediction=as.numeric(result$Target.pred)),
          file.path(out,'latnet_original_predictions.csv'),row.names=FALSE)
