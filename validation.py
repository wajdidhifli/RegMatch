import pandas as pd
import numpy as np
from typing import List, Tuple

class BiologyValidator:
    """
    Automates biological validation of RegMatch predictions using CRISPR DepMap and Transcriptomic Subtypes.
    """
    def __init__(self, crispr_path: str, ccle_subtypes_path: str, patient_metadata_path: str):
        self.crispr_df = pd.read_csv(crispr_path, index_col=0)
        self.ccle_subtypes = pd.read_csv(ccle_subtypes_path, index_col=0)
        self.patient_metadata = pd.read_csv(patient_metadata_path, index_col=0)

    def assess_subtype_concordance(self, patient_id: str, recommended_cell_lines: pd.DataFrame, schema: str = "cRegMap.k7") -> pd.DataFrame:
        """
        Validates if the algorithm correctly recommended a cell line of the same Subtype as the patient.
        """
        if patient_id not in self.patient_metadata.index:
             return pd.DataFrame({"Error": [f"Patient {patient_id} metadata not found."]})

        p_subtype = self.patient_metadata.loc[patient_id, schema]
        
        results = []
        for cell_line in recommended_cell_lines.index:
            c_subtype = "Unknown"
            if cell_line in self.ccle_subtypes.index:
                if schema in self.ccle_subtypes.columns:
                    c_subtype = self.ccle_subtypes.loc[cell_line, schema]
                elif "Subtype" in self.ccle_subtypes.columns:
                    c_subtype = self.ccle_subtypes.loc[cell_line, "Subtype"]
            match = (str(p_subtype) == str(c_subtype))
            
            results.append({
                "Cell_Line": cell_line,
                "Affinity_Score": recommended_cell_lines.loc[cell_line, "Affinity_Score"],
                "Patient_Subtype": p_subtype,
                "CellLine_Subtype": c_subtype,
                "Subtype_Concordance": "Yes" if match else "No"
            })
            
        return pd.DataFrame(results)

    def validate_dependency_vulnerabilities(self, patient_vector: pd.Series, cell_line: str, top_n: int = 5) -> pd.DataFrame:
        """
        Extracts the patient's top active Master Regulators and checks if the recommended
        cell line is highly dependent on those specific genes according to DepMap.
        """
        top_drivers = patient_vector.sort_values(ascending=False).head(top_n).index
        
        # Check if CRISPR is long format
        if 'cell_line' in self.crispr_df.columns and 'gene_name' in self.crispr_df.columns:
            cell_crispr = self.crispr_df[self.crispr_df['cell_line'] == cell_line]
            if cell_crispr.empty:
                return pd.DataFrame({"Error": [f"CRISPR data missing for {cell_line}"], "Therapeutic_Target": ["Unknown"]})
                
            results = []
            for driver in top_drivers:
                gene_data = cell_crispr[cell_crispr['gene_name'] == driver]
                score = np.nan
                if not gene_data.empty:
                    score = gene_data['dependency'].values[0]
                    
                is_dependent = score < -0.5 if not pd.isna(score) else "Unknown"
                    
                results.append({
                    "Patient_Master_Regulator": driver,
                    "Influence_Score": patient_vector[driver],
                    f"{cell_line}_CRISPR_Effect": score,
                    "Therapeutic_Target": "Yes" if is_dependent == True else ("No" if is_dependent == False else "Unknown")
                })
        else:
            # Fallback if matrix
            if cell_line not in self.crispr_df.columns:
                return pd.DataFrame({"Error": [f"CRISPR data missing for {cell_line}"], "Therapeutic_Target": ["Unknown"]})
                
            cell_crispr = self.crispr_df[cell_line]
            results = []
            for driver in top_drivers:
                score = np.nan
                if driver in cell_crispr.index:
                    score = cell_crispr[driver]
                    
                is_dependent = score < -0.5 if not pd.isna(score) else "Unknown"
                    
                results.append({
                    "Patient_Master_Regulator": driver,
                    "Influence_Score": patient_vector[driver],
                    f"{cell_line}_CRISPR_Effect": score,
                    "Therapeutic_Target": "Yes" if is_dependent == True else ("No" if is_dependent == False else "Unknown")
                })
            
        return pd.DataFrame(results)
