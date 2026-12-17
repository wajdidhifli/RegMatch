function (sigrns, genes) 
{
    subtg = intersect(names(sigrns$bygene), genes)
    subtf = intersect(names(sigrns$bytf), genes)
    subsigrns = list()
    subsigrns$bytf = lapply(sigrns$bytf[subtf], function(subr) {
        subn = list()
        subn$act = intersect(subr$act, subtg)
        subn$rep = intersect(subr$rep, subtg)
        return(subn)
    })
    subsigrns$bygene = lapply(sigrns$bygene[subtg], function(subr) {
        subn = list()
        subn$act = intersect(subr$act, subtf)
        subn$rep = intersect(subr$rep, subtf)
        return(subn)
    })
    return(subsigrns)
}
