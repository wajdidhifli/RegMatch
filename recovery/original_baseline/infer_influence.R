# ==============================================================================
# RegMatch: Patient Data Inference Wrapper
# This script projects patient bulk RNA-seq data into the Regulatory Influence
# Space using the pre-computed CoRegNet model from GBM-cRegMap.
# ==============================================================================

# Ensure CoRegNet is installed
if (!requireNamespace("CoRegNet", quietly = TRUE)) {
  stop("Please install CoRegNet via BiocManager")
}
library(CoRegNet)

# 1. Load the pre-defined GBM Regulatory Network (the Model)
# This requires the path to `refinedGRN.rda` from the GBMcRegMap data.
args <- commandArgs(trailingOnly = TRUE)
if(length(args) < 3) {
  stop("Usage: Rscript infer_influence.R <path_to_refinedGRN.rda> <path_to_patient_expression.csv> <output_influence.csv>")
}

grn_path <- args[1]
expr_path <- args[2]
out_path <- args[3]

message("Loading GBM Regulatory Network...")
load(grn_path) 
# Assumes the loaded object is named 'refinedGRN'
if (!exists("refinedGRN")) {
    stop("The provided RDA file does not contain 'refinedGRN'")
}

# 2. Load Patient Expression Data
# We expect a CSV where rows are Genes and columns are Samples (Patient ID)
# The row names must be HUGO gene symbols to match the GRN.
message("Loading Patient Expression Matrix...")
expr_data <- read.csv(expr_path, row.names = 1, check.names = FALSE)
expr_matrix <- as.matrix(expr_data)

# 3. Infer Regulatory Influence
# The regulatorInfluence function will project the patient's transcriptomic
# profile into the high-dimensional Influence Space defined by the network.
message("Inferring Master Regulator Influence Scores...")
if (ncol(expr_matrix) == 1) {
    message("Single sample detected. Bypassing inter-sample scaling (is.scaled=TRUE)...")
    patient_influence <- regulatorInfluence(object = refinedGRN, expData = expr_matrix, is.scaled = TRUE)
} else {
    patient_influence <- regulatorInfluence(object = refinedGRN, expData = expr_matrix)
}

# 4. Save to CSV for RegMatch.py
message(paste("Saving Influence Vectors to", out_path))
write.csv(patient_influence, out_path, row.names = TRUE)
message("Success! The data is now ready for RegMatch similarity mapping.")
