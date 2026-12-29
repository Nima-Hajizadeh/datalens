"""DataLens v3 Scientific & Bioassay Engines (`backend.bio`)."""

from backend.bio.clustering import run_kmeans, run_tsne
from backend.bio.common import (
    BROWSER_GSEA_MAX_PERMS,
    BROWSER_GSEA_MAX_SETS,
    BROWSER_KMEANS_SILHOUETTE_MAX_ROWS,
    BROWSER_TSNE_MAX_ROWS,
    LOCAL_TSNE_MAX_ROWS,
    RANDOM_SEED,
    BioAssayError,
    RuntimeMode,
    assert_json_finite,
    bh_adjust,
    sanitize_json,
)
from backend.bio.curves import (
    fit_dose_response,
    fit_enzyme_kinetics,
    fit_growth_curve,
    fit_standard_curve,
)
from backend.bio.gsea import parse_gmt, run_ora, run_preranked_gsea
from backend.bio.plates import (
    analyze_plate,
    infer_plate_format,
    parse_well_id,
    reshape_plate_grid,
    validate_plate_layout,
)
from backend.bio.qpcr import efficiency_from_standard_slope, run_qpcr_ddct
from backend.bio.synergy import run_drug_synergy

__all__ = [
    "BROWSER_GSEA_MAX_PERMS",
    "BROWSER_GSEA_MAX_SETS",
    "BROWSER_KMEANS_SILHOUETTE_MAX_ROWS",
    "BROWSER_TSNE_MAX_ROWS",
    "LOCAL_TSNE_MAX_ROWS",
    "RANDOM_SEED",
    "BioAssayError",
    "RuntimeMode",
    "analyze_plate",
    "assert_json_finite",
    "bh_adjust",
    "efficiency_from_standard_slope",
    "fit_dose_response",
    "fit_enzyme_kinetics",
    "fit_growth_curve",
    "fit_standard_curve",
    "infer_plate_format",
    "parse_gmt",
    "parse_well_id",
    "reshape_plate_grid",
    "run_drug_synergy",
    "run_kmeans",
    "run_ora",
    "run_preranked_gsea",
    "run_qpcr_ddct",
    "run_tsne",
    "sanitize_json",
    "validate_plate_layout",
]
