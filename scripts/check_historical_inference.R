suppressPackageStartupMessages(library(CoRegNet))
source('../GBMcRegMap/R/fct_defineClasses.R')
load('../GBMcRegMap/data/refinedGRN.rda')
load('../GBMcRegMap/data/ccleExpression.rda')
load('../GBMcRegMap/data/ccleRMO.rda')
x<-as.matrix(ccleExpression)
colnames(x)<-gsub('[^[:alnum:]]','',colnames(x))
cat('Expression dimensions',dim(x),'\n')
tryCatch({
 pred<-regulatorInfluence(refinedGRN,x,minTarg=1,is.scaled=FALSE)
 regs<-intersect(rownames(pred),rownames(ccleRMO@influence))
 ids<-intersect(colnames(pred),colnames(ccleRMO@influence))
 a<-as.matrix(pred[regs,ids,drop=FALSE]);b<-as.matrix(ccleRMO@influence[regs,ids,drop=FALSE])
 good<-is.finite(a)&is.finite(b)
 report<-data.frame(setting='minTarg=1; original cohort centering',inferred_regulators=nrow(pred),
 compared_regulators=length(regs),compared_samples=length(ids),
 max_absolute_error=max(abs(a[good]-b[good])),mean_absolute_error=mean(abs(a[good]-b[good])),
 correlation=cor(a[good],b[good]))
 write.csv(report,'data/quality/historical_inference_comparison.csv',row.names=FALSE)
 print(report)
},error=function(e){cat('Historical reproduction failed:',conditionMessage(e),'\n');quit(status=1)})
