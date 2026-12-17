# ==============================================================================
# RegMatch: Super-Smart GEO Fetcher (R)
# Handles SuperSeries, RNA-seq placeholders, and Symbol Mapping.
# ==============================================================================

if (!requireNamespace("BiocManager", quietly = TRUE)) install.packages("BiocManager", repos="https://cran.rstudio.com")
if (!requireNamespace("GEOquery", quietly = TRUE)) BiocManager::install("GEOquery")

library(GEOquery)
library(Biobase)

args <- commandArgs(trailingOnly = TRUE)
if(length(args) < 2) {
  stop("Usage: Rscript fetch_and_map_geo.R <GEO_ID> <output_csv>")
}

geo_acc <- args[1]
out_path <- args[2]

message(paste("Fetching GEO Data for", geo_acc, "..."))

# 1. First attempt: Direct GSM/GSE fetch
gse <- tryCatch({
    getGEO(geo_acc, destdir = ".", getGPL = TRUE)
}, error = function(e) {
    message("Direct fetch failed. Trying parent-based fetch...")
    return(NULL)
})

# 2. Handle object types
if (is(gse, "GSM")) {
    message("Object is a GSM. Automatically fetching parent GSE to obtain full matrix and annotations...")
    series_ids <- gse@header$series_id
    gse <- NULL
    for (sid in series_ids) {
        message(paste("Trying associated series:", sid))
        sub_gse <- try(getGEO(sid, destdir=".", getGPL=TRUE), silent=TRUE)
        if (!inherits(sub_gse, "try-error")) {
            if (is.list(sub_gse)) {
                for (s in sub_gse) {
                    if (is(s, "ExpressionSet") && nrow(exprs(s)) > 0 && geo_acc %in% colnames(exprs(s))) {
                        gse <- s
                        break
                    }
                }
            } else if (is(sub_gse, "ExpressionSet") && nrow(exprs(sub_gse)) > 0 && geo_acc %in% colnames(exprs(sub_gse))) {
                gse <- sub_gse
            }
        }
        if (!is.null(gse)) break
    }
} else if (is.list(gse)) {
    # Find the one that actually contains data
    data_idx <- which(sapply(gse, function(x) if(is(x, "ExpressionSet")) nrow(exprs(x)) else 0) > 0)[1]
    
    if (is.na(data_idx)) {
        message("The Series Matrix is empty.")
        gse <- NULL
    } else {
        gse <- gse[[data_idx]]
    }
}

if (is.null(gse) || !is(gse, "ExpressionSet") || nrow(exprs(gse)) == 0) {
    message("Standard Series Matrix is empty. Attempting Deep Recovery...")
    
    # 1. Try GSM Table fallback
    target_gsm <- getGEO(geo_acc, destdir=".")
    if (is.list(target_gsm)) target_gsm <- target_gsm[[1]]
    
    gsm_table <- try(Table(target_gsm), silent=TRUE)
    if (!inherits(gsm_table, "try-error") && nrow(gsm_table) > 0) {
        message("Success! Found expression data in GSM Table.")
        val_col <- grep("VALUE", colnames(gsm_table), ignore.case = TRUE, value = TRUE)
        if (length(val_col) == 0) val_col <- colnames(gsm_table)[2]
        raw_vals <- as.matrix(as.numeric(gsm_table[[val_col]]))
        rownames(raw_vals) <- as.character(gsm_table$ID)
        colnames(raw_vals) <- geo_acc
        gpl_id <- Meta(target_gsm)$platform_id[1]
        gpl <- getGEO(gpl_id, destdir=".")
        if (is.list(gpl)) gpl <- gpl[[1]]
        gse <- ExpressionSet(assayData = raw_vals, featureData = AnnotatedDataFrame(fData(gpl)[rownames(raw_vals), , drop=FALSE]))
    } else {
        # 2. RNA-seq Supplementary Recovery Fallback
        message("GSM Table also empty. Checking for Supplementary Files in parent GSE...")
        series_id <- Meta(target_gsm)$series_id[1]
        supp_files <- getGEOSuppFiles(series_id, makeDirectory = FALSE, fetch_files = TRUE)
        
        # Look for FPKM/Counts text files
        file_list <- rownames(supp_files)[grep("FPKM|counts|matrix", rownames(supp_files), ignore.case=TRUE)]
        
        gse <- NULL
        for (target_file in file_list) {
            message(paste("Checking file:", target_file))
            # Read counts/FPKM matrix
            supp_data <- try(read.table(target_file, header=TRUE, sep="\t", check.names=FALSE, stringsAsFactors=FALSE), silent=TRUE)
            if (inherits(supp_data, "try-error")) supp_data <- try(read.csv(target_file, header=TRUE, check.names=FALSE), silent=TRUE)
            if (inherits(supp_data, "try-error")) next
            
            # Find the ID column
            id_col <- grep("ID|Symbol|Gene|probe", colnames(supp_data), ignore.case=TRUE)[1]
            if (is.na(id_col)) id_col <- 1
            
            # Extract identifiers and metadata for matching
            gsm_meta_str <- paste(Meta(target_gsm)$title[1], paste(Meta(target_gsm)$characteristics_ch1, collapse=" "), sep=" ")
            
            # Search for sample column
            best_col <- NULL
            for (cn in colnames(supp_data)) {
                if (cn == colnames(supp_data)[id_col]) next
                if (grepl(cn, gsm_meta_str, fixed=TRUE) || cn == geo_acc) {
                    best_col <- cn
                    break
                }
            }
            
            if (!is.null(best_col)) {
                message(paste("Match found in column:", best_col))
                # --- NEW: Aggregation to fix duplicate row names ---
                raw_subset <- supp_data[, c(id_col, which(colnames(supp_data) == best_col))]
                colnames(raw_subset) <- c("ID", "Value")
                # Average duplicates
                clean_subset <- aggregate(Value ~ ID, data=raw_subset, FUN=mean, na.action=na.pass)
                
                raw_vals <- as.matrix(as.numeric(clean_subset$Value))
                rownames(raw_vals) <- as.character(clean_subset$ID)
                colnames(raw_vals) <- geo_acc
                
                # Create mock ExpressionSet
                gse <- ExpressionSet(assayData = raw_vals)
                fData(gse) <- data.frame(ID=rownames(raw_vals), Symbol=rownames(raw_vals), row.names=rownames(raw_vals))
                break # Found the right file!
            }
        }
        
        if (is.null(gse)) stop("Could not find a matching sample column across all supplementary files.")
    }
}

# --- 3. Unified Mapping Pipe (The Bulletproof Way) ---
raw_exprs <- exprs(gse)

# Search for Best ID Source
symbol_patterns <- c("SYMBOL", "GENE_SYMBOL", "GENE SYMBOL", "Gene Symbol", "gene_symbol", "Gene.Symbol", "GENE_ASSIGNMENT", "Gene_Assignment", "GENE")
entrez_patterns <- c("ENTREZ_GENE_ID", "ENTREZ_ID", "ENTREZID", "ENTREZ")

symbol_col <- NULL
for (pat in symbol_patterns) {
    found <- grep(paste0("^", pat, "$"), colnames(fData(gse)), ignore.case = TRUE, value = TRUE)
    if (length(found) > 0) { symbol_col <- found[1]; break }
}

entrez_col <- NULL
if (is.null(symbol_col)) {
    for (pat in entrez_patterns) {
        found <- grep(paste0("^", pat, "$"), colnames(fData(gse)), ignore.case = TRUE, value = TRUE)
        if (length(found) > 0) { entrez_col <- found[1]; break }
    }
}

# 1. Build Mapping Table
if (!is.null(symbol_col) && length(as.character(fData(gse)[[symbol_col]])) == nrow(raw_exprs)) {
    mapping <- data.frame(ID = rownames(raw_exprs), Symbol = as.character(fData(gse)[[symbol_col]]), stringsAsFactors=FALSE)
} else if (!is.null(entrez_col) && length(as.character(fData(gse)[[entrez_col]])) == nrow(raw_exprs)) {
    # Map Entrez IDs to Symbols
    ids <- as.character(fData(gse)[[entrez_col]])
    mapping <- data.frame(ID = rownames(raw_exprs), Entrez = ids, stringsAsFactors=FALSE)
    if (!requireNamespace("org.Hs.eg.db", quietly = TRUE)) BiocManager::install("org.Hs.eg.db", update=FALSE, ask=FALSE)
    library(org.Hs.eg.db)
    map_res <- try(select(org.Hs.eg.db, keys=ids, columns="SYMBOL", keytype="ENTREZID"), silent=TRUE)
    if (!inherits(map_res, "try-error")) {
        map_res <- map_res[!duplicated(map_res$ENTREZID), ]
        mapping$Symbol <- map_res$SYMBOL[match(mapping$Entrez, map_res$ENTREZID)]
    } else {
        mapping$Symbol <- mapping$Entrez
    }
} else {
    # Brainarray Fallback (Parse IDs from RowNames)
    ids <- gsub("_at$|_s_at$|_x_at$", "", rownames(raw_exprs))
    mapping <- data.frame(ID = rownames(raw_exprs), Entrez = ids, stringsAsFactors=FALSE)
    if (!requireNamespace("org.Hs.eg.db", quietly = TRUE)) BiocManager::install("org.Hs.eg.db", update=FALSE, ask=FALSE)
    library(org.Hs.eg.db)
    map_res <- try(select(org.Hs.eg.db, keys=ids, columns="SYMBOL", keytype="ENTREZID"), silent=TRUE)
    if (!inherits(map_res, "try-error")) {
        map_res <- map_res[!duplicated(map_res$ENTREZID), ]
        mapping$Symbol <- map_res$SYMBOL[match(mapping$Entrez, map_res$ENTREZID)]
    } else {
        mapping$Symbol <- ids
    }
}

# 2. Clean Mapping
mapping$Symbol <- as.character(mapping$Symbol)
mapping$Symbol[mapping$Symbol == "" | mapping$Symbol == "---" | mapping$Symbol == "NA" | is.na(mapping$Symbol)] <- NA
# Handle split labels
nas <- !is.na(mapping$Symbol)
if (any(grepl(" // ", head(mapping$Symbol[nas])))) {
    mapping$Symbol[nas] <- sapply(strsplit(mapping$Symbol[nas], " // "), function(x) x[2])
}

# 3. Join, Filter, and Aggregate
# Combine expression with symbols into one big table
expr_df <- as.data.frame(raw_exprs)
expr_df$ID <- rownames(expr_df)
merged <- merge(mapping, expr_df, by="ID")

# Drop any unmappable features
merged <- merged[!is.na(merged$Symbol), ]
if (nrow(merged) == 0) stop("Zero genes successfully mapped to HUGO symbols.")

# Drop ID and Entrez columns for aggregation
merged$ID <- NULL
if ("Entrez" %in% colnames(merged)) merged$Entrez <- NULL

# Average by Symbol
final_data <- aggregate(. ~ Symbol, data=merged, FUN=mean, na.action=na.pass)
rownames(final_data) <- final_data$Symbol
final_data$Symbol <- NULL

# 4. Final Formatting
# 4. Final Formatting
# Ensure we keep ALL samples if it is a GSE, otherwise pick the specific GSM
if (geo_acc %in% colnames(final_data)) {
    final_data <- final_data[, geo_acc, drop=FALSE]
} else {
    # Keep all numeric columns (valid for full GSE panels)
    # We remove 'Symbol' if it was kept (it shouldn't be here since aggregate drops it, but safe check)
    final_data <- final_data[, sapply(final_data, is.numeric), drop=FALSE]
}

if(max(final_data, na.rm=TRUE) > 100) final_data <- log2(final_data + 1)

write.csv(final_data, out_path, row.names = TRUE)
message(paste("Successfully mapped", nrow(final_data), "unique genes."))
