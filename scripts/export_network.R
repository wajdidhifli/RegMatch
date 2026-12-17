# Export the exact signed adjacency lists used by the installed CoRegNet model.
suppressPackageStartupMessages(library(CoRegNet))
args <- commandArgs(trailingOnly=TRUE)
if (length(args) != 2) stop('Usage: Rscript scripts/export_network.R network.rda edges.csv')
load(args[1])
if (!exists('refinedGRN')) stop('Expected refinedGRN object')
a <- refinedGRN@adjacencyList$bytf
rows <- lapply(names(a), function(tf) do.call(rbind, lapply(c('act','rep'), function(s) {
  targets <- a[[tf]][[s]]
  data.frame(regulator=rep(tf,length(targets)),target=targets,
             sign=rep(ifelse(s=='act',1,-1),length(targets)))
})))
write.csv(do.call(rbind,rows),args[2],row.names=FALSE)
