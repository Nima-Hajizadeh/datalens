/**
 * DataLens v3 — Bio & Scientific Assays Workbench (V3-12..V3-20, V3-27..V3-33).
 *
 * Pure native ES module — zero build step, zero raw HTML sinks, zero external URLs.
 * Covers all 27 /api/bio/* scientific endpoints in 5 intuitive task groups:
 *   1. Curves & Assays (4PL/5PL Dose-Response, ELISA/Bradford Standard Curve,
 *      Michaelis-Menten / Hill Enzyme Kinetics, Growth Curves, qPCR ddCt, Drug Synergy)
 *   2. Plates (96/384-Well Plate Layout Editor + Z'/SSMD/Edge-Effect Heatmap)
 *   3. Survival & Regression (Kaplan-Meier, Log-Rank, Cox PH, OLS, Logistic, ROC/AUC)
 *   4. Clustering, Embedding & Pathways (k-Means++ w/ Save-as-Column, t-SNE, ORA, Preranked GSEA)
 *   5. Advanced Bio-Stats (SuperPlots/Nested, Two-Way ANOVA + Dunnett/Sidak, RM/Mixed ANOVA,
 *      Bland-Altman, Deming, ROUT/Grubbs Outliers, Pilot Power Planner, UpSet, Cytometry, Markers)
 */

import { fetchJson } from "./api.js";
import {
  byId,
  clearChildren,
  clearError,
  el,
  extractFilenameStem,
  formatInt,
  showError,
  showToast,
  triggerBlobDownload,
  writeTextToClipboard,
} from "./dom.js";
import {
  JOURNAL_PRESETS,
  dataUrlToBlob,
  deepCloneJson,
  exportPlotToPngBlob,
  exportTracesToSvgDataUrl,
  getCanvasExportDimensions,
} from "./export_media.js";
import { createPlateEditor, getPlateLayout } from "./plate_editor.js";
import { buildValidFilterState, emit, on, state } from "./state.js";
import { applyTransformStep } from "./transforms.js";

const MAX_COMPOSER_PANELS = 6;
const MAX_TABLE_ROWS_DISPLAY = 200;

export const BIO_ANALYSIS_GROUPS = Object.freeze([
  { id: "curves", label: "Curves & Assays" },
  { id: "plates", label: "Plates (96/384)" },
  { id: "survival_regression", label: "Survival & Regression" },
  { id: "clustering_pathways", label: "Clustering & Pathways" },
  { id: "advanced_stats", label: "Advanced Bio-Stats" },
]);

/**
 * Authoritative registry of all 27 /api/bio/* analyses matching backend/bio/router_specs.py 1:1.
 * Exported so Command Palette (ux.js) and Start Screen (main.js) can jump to any analysis in <= 2 steps.
 */
export const BIO_ANALYSES = Object.freeze([
  // === 1. Curves & Assays ===
  {
    id: "dose_response",
    group: "curves",
    endpoint: "/api/bio/dose-response",
    label: "Dose-Response Curve (4PL / 5PL)",
    keywords: "ic50 ec50 hill slope sigmoidal inhibition curve fit",
    help: {
      answers: "Estimates IC50/EC50, Hill slope, top/bottom asymptotes, and optionally compares EC50 across groups via an extra-sum-of-squares F-test.",
      requires: "1 numeric dose/concentration column, 1 numeric response column, and an optional grouping column.",
      read: "Inspect EC50 with 95% CI, Hill slope, and R\u00b2. If curves look asymmetric, switch from 4PL to 5PL.",
    },
    fields: [
      { key: "dose_col", label: "Dose / Concentration", kind: "col_num", required: true, hint: /dose|conc|log.?conc|molar|ug|nm|um/i },
      { key: "response_col", label: "Response", kind: "col_num", required: true, hint: /resp|viab|inhib|effect|signal|score|expr/i },
      { key: "group_col", label: "Group / Compound (optional)", kind: "col_cat_opt", hint: /comp|drug|treat|group|cat|arm/i },
      { key: "model", label: "Model", kind: "select", default: "4pl", options: [["4pl", "4PL (Symmetric)"], ["5pl", "5PL (Asymmetric)"]] },
      { key: "dose_is_log10", label: "Dose is already log10-transformed", kind: "checkbox", default: false },
      { key: "bottom_fixed", label: "Fix Bottom (optional)", kind: "number_opt", placeholder: "Auto" },
      { key: "top_fixed", label: "Fix Top (optional)", kind: "number_opt", placeholder: "Auto" },
    ],
  },
  {
    id: "standard_curve",
    group: "curves",
    endpoint: "/api/bio/standard-curve",
    label: "ELISA / Bradford Standard Curve",
    keywords: "elisa bradford bca standard curve back calculate unknown interpolation",
    help: {
      answers: "Fits a calibration curve to known standards and analytically back-calculates unknown sample concentrations with dilution factors and OOR flags.",
      requires: "Concentration and signal columns; optional sample-type column distinguishing standards vs unknowns, sample ID, and dilution column.",
      read: "Check standard recovery (%RE), R\u00b2, replicate %CV (>20% flagged), and any out-of-range (<LLOQ / >ULOQ) unknowns.",
    },
    fields: [
      { key: "conc_col", label: "Standard Concentration", kind: "col_num", required: true, hint: /conc|std|dose|amount/i },
      { key: "signal_col", label: "Assay Signal (OD / RFU)", kind: "col_num", required: true, hint: /od|abs|signal|rfu|lum|val|score|expr/i },
      { key: "sample_type_col", label: "Sample Type Column (optional)", kind: "col_cat_opt", hint: /type|role|kind|cat/i },
      { key: "standard_label", label: "Standard Label", kind: "text", default: "standard" },
      { key: "unknown_label", label: "Unknown Label", kind: "text", default: "unknown" },
      { key: "sample_id_col", label: "Sample ID Column (optional)", kind: "col_all_opt", hint: /sample|id|name/i },
      { key: "dilution_col", label: "Dilution Column (optional)", kind: "col_num_opt", hint: /dil/i },
      { key: "default_dilution", label: "Default Dilution Factor", kind: "number", default: 1.0, min: 0.0001, step: "any" },
      { key: "model", label: "Curve Model", kind: "select", default: "4pl", options: [["4pl", "4PL"], ["5pl", "5PL"], ["linear", "Linear"], ["quadratic", "Quadratic"]] },
      { key: "weighting", label: "Weighting", kind: "select", default: "none", options: [["none", "Unweighted"], ["1/y", "1 / y"], ["1/y2", "1 / y\u00b2"]] },
      { key: "cv_flag_pct", label: "%CV Warning Threshold", kind: "number", default: 20.0, min: 1, step: 1 },
    ],
  },
  {
    id: "enzyme_kinetics",
    group: "curves",
    endpoint: "/api/bio/enzyme-kinetics",
    label: "Enzyme Kinetics (Michaelis\u2013Menten / Hill)",
    keywords: "michaelis menten hill vmax km kcat lineweaver burk eadie hofstee enzyme",
    help: {
      answers: "Fits nonlinear Michaelis\u2013Menten or cooperative Hill kinetics to estimate Vmax, Km (or K0.5), Hill coefficient nH, and kcat when [E] is provided.",
      requires: "1 numeric substrate concentration [S] column and 1 numeric initial velocity column (plus optional group column).",
      read: "Review Vmax and Km with standard errors and 95% CIs alongside Lineweaver\u2013Burk and Eadie\u2013Hofstee diagnostic views.",
    },
    fields: [
      { key: "substrate_col", label: "Substrate [S]", kind: "col_num", required: true, hint: /sub|conc|s_|dose/i },
      { key: "velocity_col", label: "Initial Velocity (v)", kind: "col_num", required: true, hint: /vel|rate|v0|activity|resp|score/i },
      { key: "group_col", label: "Enzyme / Condition (optional)", kind: "col_cat_opt", hint: /group|enz|cond|cat|treat/i },
      { key: "model", label: "Kinetic Model", kind: "select", default: "michaelis_menten", options: [["michaelis_menten", "Michaelis\u2013Menten"], ["hill", "Allosteric / Hill"]] },
      { key: "enzyme_conc", label: "Enzyme Conc [E] for kcat (optional)", kind: "number_opt", placeholder: "Optional" },
    ],
  },
  {
    id: "growth_curve",
    group: "curves",
    endpoint: "/api/bio/growth-curve",
    label: "Growth Curves (Gompertz / Logistic)",
    keywords: "growth curve od600 doubling time lag phase carrying capacity auc gompertz logistic",
    help: {
      answers: "Fits Zwietering Modified Gompertz or Logistic growth curves to extract maximum growth rate (\u03bcmax), doubling time, lag phase (\u03bb), carrying capacity (K), and AUC.",
      requires: "1 numeric time column and 1 numeric growth readout column (e.g., OD600 or cell count), plus optional strain/group column.",
      read: "Compare doubling time, lag phase duration, and empirical vs fitted AUC across strains or treatments.",
    },
    fields: [
      { key: "time_col", label: "Time Column", kind: "col_num", required: true, hint: /time|hour|hr|day|min/i },
      { key: "value_col", label: "Growth Signal (OD / Count)", kind: "col_num", required: true, hint: /od|cell|count|growth|val|expr|score/i },
      { key: "group_col", label: "Strain / Group (optional)", kind: "col_cat_opt", hint: /strain|group|treat|cat/i },
      { key: "model", label: "Growth Model", kind: "select", default: "gompertz", options: [["gompertz", "Modified Gompertz"], ["logistic", "Modified Logistic"]] },
      { key: "y_scale", label: "Y Scale Transform", kind: "select", default: "ln", options: [["ln", "Natural log ln(y/y0)"], ["log10", "log10"], ["linear", "Linear"]] },
    ],
  },
  {
    id: "qpcr",
    group: "curves",
    endpoint: "/api/bio/qpcr",
    label: "qPCR \u0394\u0394Ct (Livak / Pfaffl)",
    keywords: "qpcr rt-pcr ddct ct cq livak pfaffl housekeeping fold change efficiency",
    help: {
      answers: "Computes \u0394Ct, \u0394\u0394Ct, log2 fold change, and relative expression using Livak (2^\u2212\u0394\u0394Ct) or efficiency-corrected Pfaffl with technical replicate SD QC.",
      requires: "Sample ID, group, gene, and Ct/Cq columns, plus at least one reference (housekeeping) gene and a calibrator control group.",
      read: "Inspect fold-change error bars, BH-adjusted p-values on linear \u0394Ct, and any flagged technical replicates (SD > 0.5).",
    },
    fields: [
      { key: "sample_col", label: "Sample ID Column", kind: "col_all", required: true, hint: /sample|bio|id/i },
      { key: "group_col", label: "Condition / Group Column", kind: "col_cat", required: true, hint: /group|cond|treat|cat/i },
      { key: "gene_col", label: "Gene / Target Column", kind: "col_all", required: true, hint: /gene|target|assay/i },
      { key: "ct_col", label: "Ct / Cq Column", kind: "col_num", required: true, hint: /ct|cq|cycle/i },
      { key: "reference_genes", label: "Reference Gene(s) (comma-separated)", kind: "csv_list", required: true, placeholder: "e.g. GAPDH, ACTB" },
      { key: "calibrator_group", label: "Calibrator / Control Group", kind: "text", required: true, placeholder: "e.g. Control" },
      { key: "method", label: "Method", kind: "select", default: "livak", options: [["livak", "Livak (2^\u2212\u0394\u0394Ct)"], ["pfaffl", "Pfaffl (Efficiency-Corrected)"]] },
      { key: "efficiencies", label: "Gene Efficiencies (optional, Pfaffl)", kind: "kv_num_map", placeholder: "e.g. GAPDH=2.0, MYC=1.95" },
      { key: "replicate_sd_threshold", label: "Replicate SD QC Flag", kind: "number", default: 0.5, min: 0.01, step: 0.1 },
      { key: "ct_max", label: "Max Valid Ct Cutoff", kind: "number", default: 40.0, min: 1, step: 1 },
    ],
  },
  {
    id: "drug_synergy",
    group: "curves",
    endpoint: "/api/bio/synergy",
    label: "Drug Combination Synergy (HSA / Bliss / Loewe / ZIP)",
    keywords: "synergy combination hsa bliss loewe zip matrix antagonism",
    help: {
      answers: "Quantifies drug-pair synergy vs antagonism across a 2D dose matrix using HSA, Bliss Independence, Loewe Additivity, and ZIP reference models.",
      requires: "Numeric Concentration A, Concentration B, and Response (inhibition or viability) columns.",
      read: "Positive scores (> +10) indicate synergy, near-zero (\u221210 to +10) additivity, and negative (< \u221210) antagonism.",
    },
    fields: [
      { key: "conc_a_col", label: "Drug A Concentration", kind: "col_num", required: true, hint: /conc.?a|drug.?a|dose.?a/i },
      { key: "conc_b_col", label: "Drug B Concentration", kind: "col_num", required: true, hint: /conc.?b|drug.?b|dose.?b/i },
      { key: "response_col", label: "Response Column", kind: "col_num", required: true, hint: /resp|inhib|viab|effect|score/i },
      { key: "response_type", label: "Response Type", kind: "select", default: "inhibition", options: [["inhibition", "Inhibition (higher = stronger)"], ["viability", "Viability (lower = stronger)"]] },
      { key: "response_scale", label: "Response Scale", kind: "select", default: "percent", options: [["percent", "Percent (0\u2013100%)"], ["fraction", "Fraction (0\u20131)"]] },
    ],
  },

  // === 2. Plates ===
  {
    id: "plate",
    group: "plates",
    endpoint: "/api/bio/plate",
    label: "96 / 384-Well Plate Workbench (Z' / SSMD / Edge QC)",
    keywords: "plate 96 well 384 z-prime z' ssmd heatmap edge effect blank subtraction",
    hasPlateEditor: true,
    help: {
      answers: "Visualizes 96- or 384-well plates, subtracts blanks, computes Zhang Z'-factor, robust MAD Z', SSMD hit tiers, replicate %CV, and perimeter edge-effect drift.",
      requires: "Either tidy well + value columns OR a raw 8\u00d712 / 16\u00d724 plate matrix (leave Well & Value blank to auto-reshape). Paint roles in the editor below or map columns.",
      read: "Z' \u2265 0.5 and |SSMD| \u2265 5 confirm an excellent assay window. Check edge-effect p-value for evaporation drift.",
    },
    fields: [
      { key: "well_col", label: "Well Column (blank = auto 8\u00d712 / 16\u00d724 grid)", kind: "col_all_opt", hint: /well|coord|pos/i },
      { key: "value_col", label: "Readout Value Column (blank = auto grid)", kind: "col_num_opt", hint: /val|read|od|rfu|signal|lum|score/i },
      { key: "plate_format", label: "Plate Format", kind: "select", default: "auto", options: [["auto", "Auto-detect (96 / 384)"], ["96", "96-well (8\u00d712)"], ["384", "384-well (16\u00d724)"]] },
      { key: "use_editor_layout", label: "Apply Interactive Plate Editor Layout", kind: "checkbox", default: true },
      { key: "role_col", label: "Role Column Fallback (optional)", kind: "col_cat_opt", hint: /role|ctrl|control|type/i },
      { key: "group_col", label: "Group Column Fallback (optional)", kind: "col_cat_opt", hint: /group|treat|cat/i },
      { key: "sample_id_col", label: "Sample ID Fallback (optional)", kind: "col_all_opt", hint: /sample|cmpd|id/i },
      { key: "blank_method", label: "Blank Subtraction", kind: "select", default: "mean", options: [["mean", "Subtract Blank Mean"], ["median", "Subtract Blank Median"], ["none", "None"]] },
      { key: "cv_flag_pct", label: "%CV Warning Threshold", kind: "number", default: 20.0, min: 1, step: 1 },
    ],
  },

  // === 3. Survival & Regression ===
  {
    id: "kaplan_meier",
    group: "survival_regression",
    endpoint: "/api/bio/survival/kaplan-meier",
    label: "Kaplan\u2013Meier Survival Curves",
    keywords: "kaplan meier km survival censor median at risk log rank",
    help: {
      answers: "Estimates non-parametric survival probability over time with Greenwood 95% CIs, censoring ticks, at-risk counts, median survival, and log-rank group comparison.",
      requires: "Numeric time-to-event column, event indicator column (1/0 or True/False), and optional arm/group column.",
      read: "Compare median survival times, 95% CIs, and the omnibus log-rank p-value across treatment arms.",
    },
    fields: [
      { key: "time_col", label: "Time-to-Event Column", kind: "col_num", required: true, hint: /time|os|pfs|day|month|surv/i },
      { key: "event_col", label: "Event / Status Column", kind: "col_all", required: true, hint: /event|status|censor|dead|death/i },
      { key: "group_col", label: "Arm / Group Column (optional)", kind: "col_cat_opt", hint: /arm|group|treat|cat/i },
      { key: "event_value", label: "Event Value (blank = 1 / True)", kind: "text_opt", placeholder: "Auto (1 / True)" },
      { key: "log_rank_method", label: "Log-Rank Weighting", kind: "select", default: "mantel_cox", options: [["mantel_cox", "Mantel\u2013Cox (Standard)"], ["gehan_breslow", "Gehan\u2013Breslow (Early)"], ["tarone_ware", "Tarone\u2013Ware"]] },
      { key: "n_at_risk_ticks", label: "At-Risk Table Ticks", kind: "number", default: 6, min: 2, max: 15, step: 1 },
      { key: "alpha", label: "Alpha (\u03b1)", kind: "number", default: 0.05, min: 0.001, max: 0.25, step: 0.01 },
    ],
  },
  {
    id: "log_rank",
    group: "survival_regression",
    endpoint: "/api/bio/survival/log-rank",
    label: "Log-Rank / Gehan\u2013Breslow Test",
    keywords: "log rank mantel cox gehan breslow tarone ware survival test",
    help: {
      answers: "Tests whether survival distributions differ significantly between two or more groups using weighted observed-vs-expected event counts.",
      requires: "Numeric time column, binary event column, and categorical group column (2+ groups).",
      read: "Mantel\u2013Cox weights all timepoints equally; Gehan\u2013Breslow emphasizes early differences when more subjects are at risk.",
    },
    fields: [
      { key: "time_col", label: "Time-to-Event Column", kind: "col_num", required: true, hint: /time|os|pfs|day|month|surv/i },
      { key: "event_col", label: "Event / Status Column", kind: "col_all", required: true, hint: /event|status|censor|dead/i },
      { key: "group_col", label: "Group Column", kind: "col_cat", required: true, hint: /arm|group|treat|cat/i },
      { key: "event_value", label: "Event Value (blank = 1 / True)", kind: "text_opt", placeholder: "Auto (1 / True)" },
      { key: "weight_type", label: "Test Weighting", kind: "select", default: "mantel_cox", options: [["mantel_cox", "Mantel\u2013Cox"], ["gehan_breslow", "Gehan\u2013Breslow"], ["tarone_ware", "Tarone\u2013Ware"]] },
    ],
  },
  {
    id: "cox_ph",
    group: "survival_regression",
    endpoint: "/api/bio/survival/cox",
    label: "Cox Proportional Hazards Regression",
    keywords: "cox ph hazard ratio survival multivariable c-index schoenfeld",
    help: {
      answers: "Models multivariable hazard ratios (HR) with 95% CIs, Harrell's C-index, and Schoenfeld proportional-hazards assumption checks.",
      requires: "Time column, event indicator column, and 1 or more numeric/binary covariate columns.",
      read: "HR < 1 indicates reduced hazard (better survival); HR > 1 increased hazard. Check Schoenfeld p > 0.05 for PH validity.",
    },
    fields: [
      { key: "time_col", label: "Time-to-Event Column", kind: "col_num", required: true, hint: /time|os|pfs|day|month|surv/i },
      { key: "event_col", label: "Event / Status Column", kind: "col_all", required: true, hint: /event|status|censor|dead/i },
      { key: "covariate_cols", label: "Covariates", kind: "cols_multi_all", required: true, defaultCount: 2 },
      { key: "event_value", label: "Event Value (blank = 1 / True)", kind: "text_opt", placeholder: "Auto (1 / True)" },
      { key: "ties", label: "Ties Handling", kind: "select", default: "efron", options: [["efron", "Efron (Recommended)"], ["breslow", "Breslow"]] },
      { key: "alpha", label: "Alpha (\u03b1)", kind: "number", default: 0.05, min: 0.001, max: 0.25, step: 0.01 },
    ],
  },
  {
    id: "ols_regression",
    group: "survival_regression",
    endpoint: "/api/bio/regression/ols",
    label: "OLS Multiple Linear Regression + Diagnostics",
    keywords: "ols linear regression vif cooks distance breusch pagan residuals r2",
    help: {
      answers: "Fits ordinary least-squares regression with coefficients, 95% CIs, R\u00b2/Adjusted R\u00b2, VIF multicollinearity, Shapiro/Breusch\u2013Pagan checks, and Cook's distance.",
      requires: "1 numeric outcome (Y) column and 1+ numeric predictor columns.",
      read: "Check R\u00b2, individual predictor p-values, VIF (< 5 healthy), and residual diagnostic plots for heteroscedasticity or influential points.",
    },
    fields: [
      { key: "target_col", label: "Outcome / Target (Y)", kind: "col_num", required: true, hint: /score|expr|resp|y|outcome/i },
      { key: "feature_cols", label: "Predictor Columns (X)", kind: "cols_multi_num", required: true, defaultCount: 2 },
      { key: "include_intercept", label: "Include Intercept", kind: "checkbox", default: true },
      { key: "alpha", label: "Alpha (\u03b1)", kind: "number", default: 0.05, min: 0.001, max: 0.25, step: 0.01 },
    ],
  },
  {
    id: "logistic_regression",
    group: "survival_regression",
    endpoint: "/api/bio/regression/logistic",
    label: "Logistic Regression (Odds Ratios)",
    keywords: "logistic regression odds ratio binary classification mcfadden hosmer lemeshow",
    help: {
      answers: "Models a binary outcome to report Odds Ratios (OR) with 95% CIs, McFadden pseudo-R\u00b2, Hosmer\u2013Lemeshow goodness of fit, and confusion matrix metrics.",
      requires: "1 binary target column and 1+ numeric predictor columns.",
      read: "OR > 1 increases odds of the positive class per unit increase in the predictor; inspect sensitivity, specificity, and calibration.",
    },
    fields: [
      { key: "target_col", label: "Binary Outcome Column", kind: "col_all", required: true, hint: /label|class|status|event|resp|cat/i },
      { key: "feature_cols", label: "Predictor Columns (X)", kind: "cols_multi_num", required: true, defaultCount: 2 },
      { key: "positive_class", label: "Positive Class (blank = auto)", kind: "text_opt", placeholder: "Auto" },
      { key: "threshold", label: "Classification Threshold", kind: "number", default: 0.5, min: 0.01, max: 0.99, step: 0.05 },
      { key: "alpha", label: "Alpha (\u03b1)", kind: "number", default: 0.05, min: 0.001, max: 0.25, step: 0.01 },
    ],
  },
  {
    id: "roc_auc",
    group: "survival_regression",
    endpoint: "/api/bio/roc",
    label: "ROC Curve & DeLong AUC Comparison",
    keywords: "roc auc delong sensitivity specificity youden biomarker classifier",
    help: {
      answers: "Evaluates one or more biomarker scores against a binary truth label with exact Fast DeLong 95% CIs, optimal Youden's J cutoff, and pairwise DeLong p-values.",
      requires: "1 binary truth/label column and 1+ numeric score/biomarker columns.",
      read: "AUC = 0.5 is chance; > 0.8 strong discrimination. Select 2+ score columns to test whether one biomarker significantly beats another.",
    },
    fields: [
      { key: "label_col", label: "Binary Truth Label", kind: "col_all", required: true, hint: /label|class|truth|status|event|cat/i },
      { key: "score_cols", label: "Score / Biomarker Columns", kind: "cols_multi_num", required: true, defaultCount: 2 },
      { key: "positive_class", label: "Positive Class (blank = auto)", kind: "text_opt", placeholder: "Auto" },
      { key: "alpha", label: "Alpha (\u03b1)", kind: "number", default: 0.05, min: 0.001, max: 0.25, step: 0.01 },
    ],
  },

  // === 4. Clustering, Embedding & Pathways ===
  {
    id: "kmeans",
    group: "clustering_pathways",
    endpoint: "/api/bio/cluster/kmeans",
    label: "k-Means++ Clustering (Elbow & Silhouette)",
    keywords: "kmeans clustering elbow silhouette unsupervised save cluster column",
    localAdvisory: "Online mode caps exact Silhouette computation at N \u2264 3,000 rows; Local mode supports unlimited rows.",
    help: {
      answers: "Partitions observations into k clusters using k-Means++, computes exact Rousseeuw silhouette and optional elbow inertia curve, and lets you save clusters as a dataset column.",
      requires: "2 or more numeric feature columns.",
      read: "Higher silhouette (closer to 1.0) indicates better-separated clusters. Click 'Save Clusters as Column' to tag every row non-destructively.",
    },
    fields: [
      { key: "feature_cols", label: "Numeric Feature Columns", kind: "cols_multi_num", required: true, defaultCount: 3 },
      { key: "k", label: "Number of Clusters (k)", kind: "number", default: 3, min: 2, max: 30, step: 1 },
      { key: "k_max", label: "Elbow Curve Max k (optional)", kind: "number_opt", placeholder: "e.g. 8", min: 2, max: 20 },
      { key: "standardize", label: "Z-score standardize features", kind: "checkbox", default: true },
      { key: "compute_silhouette", label: "Compute Silhouette Score", kind: "checkbox", default: true },
      { key: "n_init", label: "Random Restarts (n_init)", kind: "number", default: 10, min: 1, max: 50, step: 1 },
      { key: "seed", label: "Random Seed", kind: "number", default: 42, step: 1 },
    ],
  },
  {
    id: "tsne",
    group: "clustering_pathways",
    endpoint: "/api/bio/cluster/tsne",
    label: "t-SNE 2D Nonlinear Embedding",
    keywords: "tsne t-sne embedding dimensionality reduction nonlinear clusters",
    localAdvisory: "Local-only for N > 1,500 rows in Online browser mode (runs natively in Local Mode for larger cohorts).",
    help: {
      answers: "Projects high-dimensional numeric features into 2D while preserving local neighborhoods for cluster discovery.",
      requires: "2+ numeric feature columns and an optional categorical column for coloring points.",
      read: "Focus on local clusters rather than global distances between separated islands; perplexity (5\u201350) tunes local vs broader neighborhood scale.",
    },
    fields: [
      { key: "feature_cols", label: "Numeric Feature Columns", kind: "cols_multi_num", required: true, defaultCount: 3 },
      { key: "color_col", label: "Color Points By (optional)", kind: "col_all_opt", hint: /cat|group|cluster|treat/i },
      { key: "perplexity", label: "Perplexity", kind: "number", default: 30, min: 2, max: 100, step: 1 },
      { key: "n_iter", label: "Iterations", kind: "number", default: 500, min: 100, max: 2000, step: 50 },
      { key: "learning_rate", label: "Learning Rate", kind: "number", default: 200, min: 10, max: 1000, step: 10 },
      { key: "init", label: "Initialization", kind: "select", default: "pca", options: [["pca", "PCA (Deterministic, Recommended)"], ["random", "Random"]] },
      { key: "standardize", label: "Z-score standardize features", kind: "checkbox", default: true },
      { key: "seed", label: "Random Seed", kind: "number", default: 42, step: 1 },
    ],
  },
  {
    id: "gsea_ora",
    group: "clustering_pathways",
    endpoint: "/api/bio/gsea/ora",
    label: "Pathway Over-Representation Analysis (ORA, .gmt)",
    keywords: "ora pathway enrichment gmt hypergeometric fisher gene ontology kegg",
    help: {
      answers: "Tests whether your gene list is statistically enriched in pathways from a local MSigDB/GO/KEGG .gmt file using exact hypergeometric tests + BH FDR.",
      requires: "A gene symbol column (from current filtered rows) or pasted gene list, plus a local .gmt file.",
      read: "Prioritize pathways with FDR q < 0.05 and inspect overlapping hit genes and fold enrichment.",
    },
    fields: [
      { key: "gene_col", label: "Gene Symbol Column (uses filtered rows)", kind: "col_all_opt", hint: /gene|symbol|id|hgnc/i },
      { key: "gene_list", label: "Or Paste Gene List (optional override)", kind: "line_list", placeholder: "TP53, BRCA1, EGFR, MYC..." },
      { key: "gmt_text", label: "Gene Sets (.gmt file upload or paste)", kind: "gmt", required: true },
      { key: "min_set_size", label: "Min Set Size", kind: "number", default: 5, min: 1, step: 1 },
      { key: "max_set_size", label: "Max Set Size", kind: "number", default: 500, min: 5, step: 10 },
      { key: "uppercase", label: "Match gene symbols case-insensitively (UPPER)", kind: "checkbox", default: true },
    ],
  },
  {
    id: "gsea_preranked",
    group: "clustering_pathways",
    endpoint: "/api/bio/gsea/preranked",
    label: "Preranked GSEA (.gmt Enrichment Score)",
    keywords: "gsea preranked nes fdr leading edge pathway enrichment gmt",
    localAdvisory: "Online mode caps permutations/gene sets for responsiveness; Local mode supports full MSigDB libraries.",
    help: {
      answers: "Detects coordinated up- or down-regulation across an entire ranked gene list (e.g., log2FC or t-stat) without an arbitrary p-value cutoff.",
      requires: "1 gene symbol column, 1 numeric ranking score column, and a local .gmt pathway file.",
      read: "Normalized Enrichment Score (NES) > 0 means enriched at the top of the ranked list; < 0 at the bottom. Check FDR q < 0.25 and leading-edge genes.",
    },
    fields: [
      { key: "gene_col", label: "Gene Symbol Column", kind: "col_all", required: true, hint: /gene|symbol|id|hgnc/i },
      { key: "score_col", label: "Ranking Metric Column", kind: "col_num", required: true, hint: /log2|fc|stat|t_stat|score|rank/i },
      { key: "gmt_text", label: "Gene Sets (.gmt file upload or paste)", kind: "gmt", required: true },
      { key: "weight_p", label: "Weight Exponent (p)", kind: "number", default: 1.0, min: 0, max: 2, step: 0.5 },
      { key: "n_perm", label: "Permutations", kind: "number", default: 1000, min: 50, max: 5000, step: 100 },
      { key: "min_set_size", label: "Min Set Size", kind: "number", default: 5, min: 1, step: 1 },
      { key: "max_set_size", label: "Max Set Size", kind: "number", default: 500, min: 5, step: 10 },
      { key: "seed", label: "Random Seed", kind: "number", default: 42, step: 1 },
      { key: "uppercase", label: "Uppercase gene symbols", kind: "checkbox", default: true },
    ],
  },

  // === 5. Advanced Bio-Stats ===
  {
    id: "nested_test",
    group: "advanced_stats",
    endpoint: "/api/bio/stats/nested",
    label: "SuperPlots & Nested t-test / ANOVA",
    keywords: "superplot nested t-test anova pseudoreplication biological replicate mixed",
    help: {
      answers: "Prevents pseudoreplication by plotting individual cells/technical points colored by biological replicate while testing treatment effects at the biological-replicate level.",
      requires: "1 numeric value column, 1 treatment/group column, and 1 biological replicate/donor/batch column.",
      read: "Large summary symbols show replicate means; the nested p-value reflects true biological N rather than inflated cell count.",
    },
    fields: [
      { key: "value_col", label: "Measurement Column", kind: "col_num", required: true, hint: /val|score|expr|area|intensity/i },
      { key: "group_col", label: "Treatment / Group Column", kind: "col_cat", required: true, hint: /group|treat|cond|cat/i },
      { key: "replicate_col", label: "Biological Replicate / Batch", kind: "col_all", required: true, hint: /rep|donor|batch|exp|plate/i },
      { key: "alpha", label: "Alpha (\u03b1)", kind: "number", default: 0.05, min: 0.001, max: 0.25, step: 0.01 },
    ],
  },
  {
    id: "two_way_anova",
    group: "advanced_stats",
    endpoint: "/api/bio/stats/two-way-anova",
    label: "Two-Way ANOVA (+ Dunnett / \u0160\u00edd\u00e1k Post-Hoc)",
    keywords: "two-way anova interaction dunnett sidak post-hoc factorial",
    help: {
      answers: "Tests main effects of Factor A, Factor B, and their A\u00d7B interaction (Type II or III SS), plus Š\u00edd\u00e1k pairwise or Dunnett vs-control post-hoc comparisons.",
      requires: "1 numeric measurement column and 2 categorical factor columns.",
      read: "Always check the A\u00d7B interaction p-value first: a significant interaction means the effect of Factor A depends on Factor B.",
    },
    fields: [
      { key: "value_col", label: "Measurement Column", kind: "col_num", required: true, hint: /val|score|expr|resp/i },
      { key: "factor_a_col", label: "Factor A Column", kind: "col_cat", required: true, hint: /cat|treat|drug|factor_a|group/i },
      { key: "factor_b_col", label: "Factor B Column", kind: "col_cat", required: true, hint: /geno|time|batch|factor_b|sex/i },
      { key: "anova_type", label: "Sum of Squares Type", kind: "select", default: "2", options: [["2", "Type II (Recommended)"], ["3", "Type III (Unbalanced Interaction)"]] },
      { key: "posthoc", label: "Post-Hoc Correction", kind: "select", default: "sidak", options: [["sidak", "\u0160\u00edd\u00e1k Pairwise"], ["dunnett", "Dunnett vs Control"], ["none", "None"]] },
      { key: "control_group", label: "Control Group (for Dunnett)", kind: "text_opt", placeholder: "e.g. Control" },
    ],
  },
  {
    id: "rm_mixed_anova",
    group: "advanced_stats",
    endpoint: "/api/bio/stats/rm-mixed",
    label: "Repeated-Measures / Mixed-Effects ANOVA",
    keywords: "repeated measures rm-anova mixed model sphericity mauchly geisser greenhouse longitudinal",
    help: {
      answers: "Analyzes longitudinal measurements taken on the same subjects across timepoints or conditions, reporting Geisser\u2013Greenhouse \u03b5 and missing-tolerant MixedLM fallback.",
      requires: "1 numeric value column, 1 subject/patient ID column, and 1 within-subject condition/time column.",
      read: "If Mauchly's sphericity test is violated (p < 0.05), use the Geisser\u2013Greenhouse corrected p-value.",
    },
    fields: [
      { key: "value_col", label: "Measurement Column", kind: "col_num", required: true, hint: /val|score|expr|resp/i },
      { key: "subject_col", label: "Subject / Patient ID", kind: "col_all", required: true, hint: /subj|patient|mouse|donor|id/i },
      { key: "within_col", label: "Within-Subject Time / Condition", kind: "col_cat", required: true, hint: /time|visit|cond|treat|cat/i },
    ],
  },
  {
    id: "bland_altman",
    group: "advanced_stats",
    endpoint: "/api/bio/stats/bland-altman",
    label: "Bland\u2013Altman Method Agreement",
    keywords: "bland altman agreement bias limits of agreement loa assay comparison",
    help: {
      answers: "Evaluates systematic bias and 95% Limits of Agreement (LoA) between two assays or measurement instruments, plus proportional-bias slope testing.",
      requires: "2 numeric columns representing paired measurements by Method A and Method B.",
      read: "Check whether the 95% LoA span is clinically/analytically acceptable and whether differences grow with magnitude (proportional bias).",
    },
    fields: [
      { key: "method_a_col", label: "Method A Column", kind: "col_num", required: true, hint: /method.?a|ref|score|old/i },
      { key: "method_b_col", label: "Method B Column", kind: "col_num", required: true, hint: /method.?b|new|test|expr/i },
      { key: "difference_mode", label: "Difference Mode", kind: "select", default: "absolute", options: [["absolute", "Absolute (A \u2212 B)"], ["percent", "Percent (%)"]] },
      { key: "alpha", label: "Alpha (\u03b1)", kind: "number", default: 0.05, min: 0.001, max: 0.25, step: 0.01 },
    ],
  },
  {
    id: "deming_regression",
    group: "advanced_stats",
    endpoint: "/api/bio/stats/deming",
    label: "Deming Errors-in-Variables Regression",
    keywords: "deming regression method comparison errors in variables slope intercept",
    help: {
      answers: "Compares two quantitative assays when BOTH X and Y carry measurement noise (unlike OLS which assumes noiseless X).",
      requires: "2 numeric paired measurement columns and the variance ratio \u03bb = Var(eY) / Var(eX) (default 1.0 = orthogonal).",
      read: "If the slope 95% CI includes 1.0 and intercept 95% CI includes 0.0, the two methods show no significant proportional or constant bias.",
    },
    fields: [
      { key: "x_col", label: "Reference Method (X)", kind: "col_num", required: true, hint: /ref|method.?a|score/i },
      { key: "y_col", label: "Test Method (Y)", kind: "col_num", required: true, hint: /test|method.?b|expr/i },
      { key: "error_ratio", label: "Error Variance Ratio (\u03bb)", kind: "number", default: 1.0, min: 0.0001, step: 0.1 },
      { key: "alpha", label: "Alpha (\u03b1)", kind: "number", default: 0.05, min: 0.001, max: 0.25, step: 0.01 },
    ],
  },
  {
    id: "outlier_detection",
    group: "advanced_stats",
    endpoint: "/api/bio/stats/outliers",
    label: "Outlier Detection (ROUT / Grubbs / Rosner ESD)",
    keywords: "outlier rout grubbs rosner esd anomaly motulsky brown",
    help: {
      answers: "Identifies statistical outliers using Prism-grade Motulsky\u2013Brown ROUT (Q FDR), single-outlier Grubbs, or multi-outlier Rosner Generalized ESD.",
      requires: "1 numeric measurement column (and optional X column for regression residuals in ROUT).",
      read: "Review flagged row indices and values before excluding; Q = 1% (0.01) is the standard ROUT false-discovery threshold.",
    },
    fields: [
      { key: "value_col", label: "Numeric Column", kind: "col_num", required: true, hint: /val|score|expr|resp/i },
      { key: "method", label: "Detection Method", kind: "select", default: "rout", options: [["rout", "ROUT (Motulsky\u2013Brown)"], ["grubbs", "Grubbs (Single Outlier)"], ["rosner_esd", "Rosner Generalized ESD"]] },
      { key: "q_fdr", label: "ROUT Q (FDR)", kind: "number", default: 0.01, min: 0.0001, max: 0.2, step: 0.005 },
      { key: "alpha", label: "Grubbs / Rosner Alpha (\u03b1)", kind: "number", default: 0.05, min: 0.001, max: 0.25, step: 0.01 },
      { key: "max_outliers", label: "Max Outliers (Rosner, optional)", kind: "number_opt", placeholder: "Auto", min: 1 },
      { key: "x_col", label: "Optional X Column (ROUT residual)", kind: "col_num_opt" },
    ],
  },
  {
    id: "power_analysis",
    group: "advanced_stats",
    endpoint: "/api/bio/stats/power",
    label: "Sample-Size & Power Planner (Pilot Data)",
    keywords: "power sample size n per group cohen d pilot data planning",
    allowsNoDataset: true,
    help: {
      answers: "Computes required sample size per group, achieved statistical power, or minimum detectable effect size — optionally estimating effect size directly from your active pilot data.",
      requires: "Either manual effect size / n / power OR select pilot measurement + grouping columns from the active dataset.",
      read: "80% power at \u03b1 = 0.05 is standard; check the power curve to see sensitivity if true effect size is smaller than pilot estimates.",
    },
    fields: [
      { key: "test_type", label: "Study Design / Test", kind: "select", default: "two_sample_t", options: [["two_sample_t", "Two-Sample t-test"], ["paired_t", "Paired t-test"], ["one_way_anova", "One-Way ANOVA"], ["two_proportion", "Two Proportions"], ["correlation", "Pearson Correlation"]] },
      { key: "solve_for", label: "Solve For", kind: "select", default: "sample_size", options: [["sample_size", "Required Sample Size (n / group)"], ["power", "Achieved Power (1 \u2212 \u03b2)"], ["effect_size", "Minimum Detectable Effect"]] },
      { key: "effect_size", label: "Effect Size (d, f, or r; blank = use pilot)", kind: "number_opt", placeholder: "e.g. 0.5", step: 0.05 },
      { key: "alpha", label: "Alpha (\u03b1)", kind: "number", default: 0.05, min: 0.001, max: 0.25, step: 0.01 },
      { key: "power", label: "Target Power (1 \u2212 \u03b2)", kind: "number_opt", default: 0.8, min: 0.1, max: 0.999, step: 0.05 },
      { key: "n_per_group", label: "Sample Size per Group (n)", kind: "number_opt", placeholder: "When solving power/effect", min: 2 },
      { key: "k_groups", label: "Number of Groups (ANOVA)", kind: "number", default: 3, min: 2, max: 20, step: 1 },
      { key: "ratio", label: "Allocation Ratio (n2 / n1)", kind: "number", default: 1.0, min: 0.1, step: 0.1 },
      { key: "alternative", label: "Alternative Hypothesis", kind: "select", default: "two-sided", options: [["two-sided", "Two-sided"], ["larger", "One-sided (larger)"], ["smaller", "One-sided (smaller)"]] },
      { key: "p1", label: "Proportion 1 (Two Proportions)", kind: "number_opt", placeholder: "e.g. 0.30", min: 0.001, max: 0.999, step: 0.05 },
      { key: "p2", label: "Proportion 2 (Two Proportions)", kind: "number_opt", placeholder: "e.g. 0.55", min: 0.001, max: 0.999, step: 0.05 },
      { key: "pilot_value_col", label: "Pilot Measurement Col (optional)", kind: "col_num_opt", hint: /score|val|expr/i },
      { key: "pilot_group_col", label: "Pilot Group Col (optional)", kind: "col_cat_opt", hint: /cat|group|treat/i },
    ],
  },
  {
    id: "upset",
    group: "advanced_stats",
    endpoint: "/api/bio/upset",
    label: "Multi-Set UpSet Intersections",
    keywords: "upset venn intersection sets overlap membership",
    help: {
      answers: "Replaces cluttered 4+ Venn diagrams with an exact exclusive-intersection UpSet plot conserving every item count.",
      requires: "2 or more binary/boolean (or non-empty) membership columns.",
      read: "Connected dots below each bar show the exact exclusive set combination; bars are ordered by intersection size.",
    },
    fields: [
      { key: "set_cols", label: "Set Membership Columns (2+)", kind: "cols_multi_all", required: true, defaultCount: 3 },
      { key: "max_intersections", label: "Max Intersections Shown", kind: "number", default: 30, min: 2, max: 100, step: 5 },
    ],
  },
  {
    id: "cytometry_gate",
    group: "advanced_stats",
    endpoint: "/api/bio/cytometry",
    label: "Flow / Mass Cytometry Arcsinh & 2D Gating",
    keywords: "cytometry facs cytof arcsinh cofactor gate mfi density population",
    help: {
      answers: "Applies arcsinh(x / cofactor) scaling (CyTOF cofactor 5, fluorescence 150), builds a 2D event density map, and calculates gated % of parent and channel MFI.",
      requires: "2 numeric channel columns (e.g., CD4, CD8, FSC, SSC).",
      read: "Leave rectangle bounds blank to gate the default upper-right quadrant at channel medians, or specify custom bounds / polygon vertices.",
    },
    fields: [
      { key: "x_col", label: "X Channel", kind: "col_num", required: true, hint: /cd|fsc|ch1|score|log2/i },
      { key: "y_col", label: "Y Channel", kind: "col_num", required: true, hint: /cd|ssc|ch2|expr|p_val/i },
      { key: "transform", label: "Channel Scale", kind: "select", default: "arcsinh", options: [["arcsinh", "arcsinh(x / cofactor)"], ["none", "Linear (none)"]] },
      { key: "cofactor", label: "Arcsinh Cofactor (5 CyTOF / 150 Flow)", kind: "number", default: 5.0, min: 0.01, step: 1 },
      { key: "gate_type", label: "Gate Shape", kind: "select", default: "rect", options: [["rect", "Rectangular Gate"], ["polygon", "Polygon Gate"]] },
      { key: "rect_x_min", label: "Rect X Min (blank = median)", kind: "number_opt", placeholder: "Auto" },
      { key: "rect_x_max", label: "Rect X Max (blank = max)", kind: "number_opt", placeholder: "Auto" },
      { key: "rect_y_min", label: "Rect Y Min (blank = median)", kind: "number_opt", placeholder: "Auto" },
      { key: "rect_y_max", label: "Rect Y Max (blank = max)", kind: "number_opt", placeholder: "Auto" },
      { key: "polygon_text", label: "Polygon Vertices (x1,y1; x2,y2; x3,y3)", kind: "text_opt", placeholder: "e.g. 0,0; 3,0; 3,3; 0,3" },
      { key: "grid_bins", label: "Density Grid Bins", kind: "number", default: 40, min: 10, max: 120, step: 5 },
    ],
  },
  {
    id: "marker_selection",
    group: "advanced_stats",
    endpoint: "/api/bio/markers",
    label: "Morpheus SNR Marker Selection",
    keywords: "marker selection morpheus snr signal to noise differential features bh fdr",
    help: {
      answers: "Ranks numeric features distinguishing Group A vs Group B by Signal-to-Noise Ratio (SNR = (\u03bcA \u2212 \u03bcB) / (\u03c3A + \u03c3B)) with Welch t-test and BH FDR.",
      requires: "1 grouping column, Group A & Group B labels, and 1+ numeric feature columns (blank = all numeric).",
      read: "Top positive SNR features are elevated in Group A; top negative SNR features are elevated in Group B.",
    },
    fields: [
      { key: "group_col", label: "Grouping Column", kind: "col_cat", required: true, hint: /cat|group|treat|class/i },
      { key: "group_a", label: "Group A Label", kind: "text", required: true, placeholder: "e.g. Treatment_A" },
      { key: "group_b", label: "Group B Label", kind: "text", required: true, placeholder: "e.g. Control" },
      { key: "feature_cols", label: "Feature Columns (leave empty = all numeric)", kind: "cols_multi_num", required: false, defaultCount: 0 },
    ],
  },
]);

const ANALYSIS_MAP = new Map(BIO_ANALYSES.map((a) => [a.id, a]));

// === Local Module State ===

const bioState = {
  activeGroup: "curves",
  activeAnalysis: "dose_response",
  paramValues: {}, // keyed by analysisId -> { fieldKey: value }
  pubMode: false,
  journalPreset: "",
  exportDpi: 300,
  isLoading: false,
  lastDatasetId: null,
  lastResult: null,
  lastAnalysisId: null,
  lastPlotPayload: null,
  lastRawPlot: null,
  lastParamsSent: null,
  initialized: false,
  mounted: false,
  controlsDirty: true,
};

let plateEditorCtrl = null;
let plotCanvasEl = null;

/** Public accessor for tests, project persistence, and window.DataLens. */
export function getBioState() {
  return bioState;
}

// === Schema & Smart Column Defaults ===

function getColumnsByKind(kind) {
  const cols = Array.isArray(state.columns) ? state.columns : [];
  if (kind === "col_num" || kind === "col_num_opt" || kind === "cols_multi_num") {
    return cols.filter((c) => c.type === "numeric").map((c) => c.name);
  }
  if (kind === "col_cat" || kind === "col_cat_opt") {
    const cats = cols.filter((c) => c.type === "categorical").map((c) => c.name);
    return cats.length > 0 ? cats : cols.filter((c) => c.type !== "numeric").map((c) => c.name);
  }
  return cols.map((c) => c.name);
}

function pickSmartColumn(candidates, hintRegex, usedSet) {
  if (!candidates || candidates.length === 0) {
    return "";
  }
  if (hintRegex instanceof RegExp) {
    const matched = candidates.find((c) => hintRegex.test(c) && !usedSet.has(c));
    if (matched) {
      return matched;
    }
    const matchedAny = candidates.find((c) => hintRegex.test(c));
    if (matchedAny) {
      return matchedAny;
    }
  }
  const unused = candidates.find((c) => !usedSet.has(c));
  return unused || candidates[0];
}

function ensureParamsInitialized(analysisId, forceReset = false) {
  const spec = ANALYSIS_MAP.get(analysisId);
  if (!spec) {
    return {};
  }
  if (!forceReset && bioState.paramValues[analysisId]) {
    // Still ensure column values remain valid if schema changed
    const cur = bioState.paramValues[analysisId];
    const allNames = new Set((state.columns || []).map((c) => c.name));
    let valid = true;
    for (const f of spec.fields) {
      if ((f.kind === "col_num" || f.kind === "col_cat" || f.kind === "col_all") && cur[f.key] && !allNames.has(cur[f.key])) {
        valid = false;
        break;
      }
    }
    if (valid) {
      return cur;
    }
  }

  const vals = {};
  const usedCols = new Set();
  for (const f of spec.fields) {
    if (f.kind === "col_num" || f.kind === "col_cat" || f.kind === "col_all") {
      const cands = getColumnsByKind(f.kind);
      const picked = pickSmartColumn(cands, f.hint, usedCols);
      vals[f.key] = picked;
      if (picked) usedCols.add(picked);
    } else if (f.kind === "col_num_opt" || f.kind === "col_cat_opt" || f.kind === "col_all_opt") {
      const cands = getColumnsByKind(f.kind);
      // Only auto-pick optional columns when hint matches clearly (keeps plate auto-grid / optional fields clean)
      const matched = f.hint instanceof RegExp ? cands.find((c) => f.hint.test(c) && !usedCols.has(c)) : "";
      vals[f.key] = matched || "";
      if (matched) usedCols.add(matched);
    } else if (f.kind === "cols_multi_num" || f.kind === "cols_multi_all") {
      const cands = getColumnsByKind(f.kind).filter((c) => !usedCols.has(c));
      const count = typeof f.defaultCount === "number" ? f.defaultCount : 2;
      vals[f.key] = count > 0 ? cands.slice(0, count) : [];
    } else if (f.kind === "checkbox") {
      vals[f.key] = Boolean(f.default);
    } else if (f.default !== undefined) {
      vals[f.key] = String(f.default);
    } else {
      vals[f.key] = "";
    }
  }

  // Smart preset defaults for research_sample.tsv (Control / Treatment_A)
  if (analysisId === "marker_selection" && (state.columns || []).some((c) => c.name === "category")) {
    vals.group_a = vals.group_a || "Treatment_A";
    vals.group_b = vals.group_b || "Control";
  }

  bioState.paramValues[analysisId] = vals;
  return vals;
}

// === Payload Construction (1:1 with backend/bio/router_specs.py) ===

function parseOptionalFloat(raw) {
  if (raw === undefined || raw === null || String(raw).trim() === "") {
    return null;
  }
  const n = Number(String(raw).trim());
  return Number.isFinite(n) ? n : null;
}

function buildBackendParams(spec, rawVals) {
  const params = {};

  for (const f of spec.fields) {
    const val = rawVals[f.key];
    if (f.key === "use_editor_layout" || f.key.startsWith("rect_") || f.key === "polygon_text") {
      continue;
    }

    if (f.kind === "checkbox") {
      params[f.key] = Boolean(val);
    } else if (f.kind === "number") {
      const n = parseOptionalFloat(val);
      if (n !== null) {
        params[f.key] = Number.isInteger(f.default) ? Math.round(n) : n;
      }
    } else if (f.kind === "number_opt") {
      const n = parseOptionalFloat(val);
      if (n !== null) {
        params[f.key] = n;
      }
    } else if (f.kind === "cols_multi_num" || f.kind === "cols_multi_all") {
      params[f.key] = Array.isArray(val) ? val.filter(Boolean) : [];
    } else if (f.kind === "csv_list") {
      params[f.key] = String(val || "")
        .split(/[,\n]+/)
        .map((s) => s.trim())
        .filter(Boolean);
    } else if (f.kind === "line_list") {
      const items = String(val || "")
        .split(/[,\n\t;]+/)
        .map((s) => s.trim())
        .filter(Boolean);
      if (items.length > 0) {
        params[f.key] = items;
      }
    } else if (f.kind === "kv_num_map") {
      const text = String(val || "").trim();
      if (text) {
        const mapObj = {};
        for (const pair of text.split(/[,\n;]+/)) {
          const [k, v] = pair.split("=").map((s) => (s || "").trim());
          const num = Number(v);
          if (k && Number.isFinite(num)) {
            mapObj[k] = num;
          }
        }
        if (Object.keys(mapObj).length > 0) {
          params[f.key] = mapObj;
        }
      }
    } else if (f.kind === "select") {
      if (f.key === "anova_type") {
        params[f.key] = Number(val) === 3 ? 3 : 2;
      } else if (f.key === "plate_format") {
        if (val === "96" || val === "384") {
          params[f.key] = Number(val);
        }
      } else {
        params[f.key] = String(val ?? f.default ?? "");
      }
    } else if (f.kind === "col_num_opt" || f.kind === "col_cat_opt" || f.kind === "col_all_opt" || f.kind === "text_opt") {
      const s = String(val || "").trim();
      if (s) {
        params[f.key] = s;
      }
    } else {
      params[f.key] = String(val || "").trim();
    }
  }

  // Special case: Plate Editor layout attachment
  if (spec.id === "plate" && rawVals.use_editor_layout) {
    const layout = getPlateLayout();
    if (layout && layout.wells && Object.keys(layout.wells).length > 0) {
      params.layout = layout;
      if (!params.plate_format) {
        params.plate_format = layout.format;
      }
    }
  }

  // Special case: Cytometry rect_bounds / polygon_vertices
  if (spec.id === "cytometry_gate") {
    if (params.gate_type === "rect") {
      const xMin = parseOptionalFloat(rawVals.rect_x_min);
      const xMax = parseOptionalFloat(rawVals.rect_x_max);
      const yMin = parseOptionalFloat(rawVals.rect_y_min);
      const yMax = parseOptionalFloat(rawVals.rect_y_max);
      if (xMin !== null && xMax !== null && yMin !== null && yMax !== null) {
        params.rect_bounds = { x_min: xMin, x_max: xMax, y_min: yMin, y_max: yMax };
      }
    } else if (params.gate_type === "polygon") {
      const verts = [];
      for (const seg of String(rawVals.polygon_text || "").split(/[;\n]+/)) {
        const parts = seg.split(",").map((s) => Number(s.trim()));
        if (parts.length === 2 && Number.isFinite(parts[0]) && Number.isFinite(parts[1])) {
          verts.push([parts[0], parts[1]]);
        }
      }
      if (verts.length >= 3) {
        params.polygon_vertices = verts;
      }
    }
  }

  // Special case: marker_selection empty feature_cols -> send all numeric columns
  if (spec.id === "marker_selection" && (!params.feature_cols || params.feature_cols.length === 0)) {
    params.feature_cols = getColumnsByKind("cols_multi_num");
  }

  // Special case: power_analysis omit the target being solved for so backend does not conflict
  if (spec.id === "power_analysis") {
    if (params.solve_for === "sample_size") {
      delete params.n_per_group;
    } else if (params.solve_for === "power") {
      delete params.power;
    } else if (params.solve_for === "effect_size") {
      delete params.effect_size;
    }
  }

  return params;
}

// === Plotly Surface Adaptation (Dark / Light / Publication Mode) ===

function adaptBioPlotForTheme(rawPlot) {
  const payload = deepCloneJson(rawPlot);
  const effectiveLight = bioState.pubMode || state.theme === "light";
  const layout = payload.layout || {};

  if (effectiveLight) {
    layout.paper_bgcolor = "#FFFFFF";
    layout.plot_bgcolor = "#FFFFFF";
    layout.font = Object.assign({}, layout.font, { color: "#0F172A" });
  } else {
    layout.paper_bgcolor = "#16161A";
    layout.plot_bgcolor = "#16161A";
    layout.font = Object.assign({}, layout.font, { color: "#F4F4F5" });
  }

  for (const key of Object.keys(layout)) {
    if (/^[xy]axis\d*$/.test(key) && layout[key] && typeof layout[key] === "object") {
      layout[key].gridcolor = effectiveLight ? "#E2E8F0" : "#27272A";
      layout[key].zerolinecolor = effectiveLight ? "#CBD5E1" : "#3F3F46";
      layout[key].linecolor = effectiveLight ? "#94A3B8" : "#3F3F46";
    }
  }

  payload.layout = layout;
  return payload;
}

async function renderBioPlot(rawPlot, chartTypeLabel) {
  if (!plotCanvasEl || !rawPlot || !Array.isArray(rawPlot.traces) || rawPlot.traces.length === 0) {
    return;
  }
  if (!window.Plotly || typeof window.Plotly.newPlot !== "function") {
    plotCanvasEl.textContent = "Plotly library unavailable.";
    return;
  }

  const adapted = adaptBioPlotForTheme(rawPlot);
  adapted.chartType = chartTypeLabel;
  bioState.lastRawPlot = deepCloneJson(rawPlot);
  bioState.lastPlotPayload = adapted;

  const plotLayout = deepCloneJson(adapted.layout || {});
  plotLayout.autosize = true;

  try {
    if (plotCanvasEl.classList.contains("js-plotly-plot")) {
      window.Plotly.purge(plotCanvasEl);
    }
    await window.Plotly.newPlot(plotCanvasEl, deepCloneJson(adapted.traces), plotLayout, {
      responsive: true,
      displaylogo: false,
      modeBarButtonsToRemove: ["sendDataToCloud"],
    });

    // Forward lasso/box brushed row_indices (V3-23 M3 contract)
    if (typeof plotCanvasEl.on === "function") {
      plotCanvasEl.on("plotly_selected", (evtData) => {
        if (!evtData || !Array.isArray(evtData.points) || evtData.points.length === 0) {
          return;
        }
        const indices = [];
        for (const pt of evtData.points) {
          const cd = Array.isArray(pt.customdata) ? pt.customdata[0] : pt.customdata;
          if (typeof cd === "number" && Number.isInteger(cd) && cd >= 0) {
            indices.push(cd);
          }
        }
        if (indices.length > 0) {
          emit("bio-plot-brushed", {
            analysis: bioState.lastAnalysisId,
            row_indices: Array.from(new Set(indices)),
          });
        }
      });
    }
  } catch (err) {
    showError(err && err.message ? `Plot render failed: ${err.message}` : "Failed to render scientific plot.");
  }
}

// === Export Helpers (SVG, PNG 300/600 DPI, Composer Pin, Save Clusters) ===

async function exportBioPlotSvg() {
  if (!plotCanvasEl || !bioState.lastPlotPayload) {
    return;
  }
  try {
    const dims = getCanvasExportDimensions(plotCanvasEl);
    const svgDataUrl = await exportTracesToSvgDataUrl(plotCanvasEl, bioState.lastPlotPayload, dims.width, dims.height);
    const blob = dataUrlToBlob(svgDataUrl, "image/svg+xml;charset=utf-8");
    const stem = extractFilenameStem(state.filename || "datalens");
    triggerBlobDownload(blob, `${stem}_${bioState.lastAnalysisId || "bio"}.svg`);
    showToast("Exported vector SVG figure.", { variant: "success", duration: 2600 });
  } catch (err) {
    showError(err && err.message ? `SVG export failed: ${err.message}` : "SVG export failed.");
  }
}

async function exportBioPlotPng() {
  if (!plotCanvasEl || !bioState.lastPlotPayload) {
    return;
  }
  try {
    const blob = await exportPlotToPngBlob(plotCanvasEl, bioState.lastPlotPayload, {
      presetId: bioState.journalPreset || "",
      dpi: bioState.exportDpi || 300,
    });
    const stem = extractFilenameStem(state.filename || "datalens");
    triggerBlobDownload(blob, `${stem}_${bioState.lastAnalysisId || "bio"}_${bioState.exportDpi}dpi.png`);
    showToast(`Exported ${bioState.exportDpi} DPI PNG figure.`, { variant: "success", duration: 2600 });
  } catch (err) {
    showError(err && err.message ? `PNG export failed: ${err.message}` : "PNG export failed.");
  }
}

async function pinBioPlotToComposer() {
  if (!plotCanvasEl || !bioState.lastPlotPayload) {
    return;
  }
  if (!Array.isArray(state.composerPanels)) {
    state.composerPanels = [];
  }
  if (state.composerPanels.length >= MAX_COMPOSER_PANELS) {
    showToast(`Figure Composer holds up to ${MAX_COMPOSER_PANELS} panels. Remove one first.`, {
      variant: "warning",
      duration: 3200,
    });
    return;
  }
  try {
    const dims = getCanvasExportDimensions(plotCanvasEl);
    const svgDataUrl = await exportTracesToSvgDataUrl(plotCanvasEl, bioState.lastPlotPayload, dims.width, dims.height);
    const spec = ANALYSIS_MAP.get(bioState.lastAnalysisId);
    const title = spec ? spec.label : "Bio Analysis";
    state.composerPanels.push({
      id: `panel_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`,
      title,
      chartType: bioState.lastAnalysisId || "bio",
      svgDataUrl,
      width: dims.width,
      height: dims.height,
      pubMode: bioState.pubMode || state.theme === "light",
      presetId: bioState.journalPreset || "",
    });
    emit("composer-changed", state.composerPanels);
    showToast(`Pinned "${title}" to Figure Composer (${state.composerPanels.length}/${MAX_COMPOSER_PANELS}).`, {
      variant: "success",
      duration: 3000,
    });
  } catch (err) {
    showError(err && err.message ? `Pin failed: ${err.message}` : "Failed to pin chart to composer.");
  }
}

async function saveKmeansClustersAsColumn(result) {
  if (!state.datasetId || !result || !Array.isArray(result.row_indices) || !Array.isArray(result.cluster_names)) {
    return;
  }
  const colName = `kmeans_k${result.k || 3}`;
  const groups = new Map();
  for (let i = 0; i < result.row_indices.length; i += 1) {
    const rIdx = result.row_indices[i];
    const lbl = String(result.cluster_names[i] || `Cluster_${(result.labels?.[i] ?? 0) + 1}`);
    if (!groups.has(lbl)) {
      groups.set(lbl, []);
    }
    groups.get(lbl).push(rIdx);
  }
  const entries = Array.from(groups.entries()).sort((a, b) => a[0].localeCompare(b[0]));
  if (entries.length === 0) {
    return;
  }

  for (let idx = 0; idx < entries.length; idx += 1) {
    const [clusterLabel, indices] = entries[idx];
    const res = await applyTransformStep(
      "tag_selection",
      {
        new_column: colName,
        match_mode: "row_indices",
        selected_indices: indices,
        selected_label: clusterLabel,
        unselected_label: "Unassigned",
        merge_into_existing: idx > 0,
      },
      `Save ${clusterLabel} -> ${colName}`
    );
    if (!res) {
      return;
    }
  }
  showToast(`Saved ${entries.length} k-Means clusters into column "${colName}".`, {
    variant: "success",
    duration: 3500,
  });
}

// === Summary KPI & Structured Table Extraction ===

function fmtNum(v, digits = 4) {
  if (v === null || v === undefined || v === "") {
    return "\u2014";
  }
  if (typeof v === "boolean") {
    return v ? "Yes" : "No";
  }
  if (typeof v === "number") {
    if (!Number.isFinite(v)) return String(v);
    if (Math.abs(v) > 0 && (Math.abs(v) < 0.001 || Math.abs(v) >= 1e6)) {
      return v.toExponential(3);
    }
    return Number(v.toFixed(digits)).toString();
  }
  return String(v);
}

function extractKpiCards(analysisId, r) {
  const cards = [];
  const add = (label, value, sub = "") => {
    if (value !== undefined && value !== null && value !== "") {
      cards.push({ label, value: String(value), sub: String(sub || "") });
    }
  };

  if (analysisId === "dose_response") {
    const c0 = Array.isArray(r.curves) && r.curves[0] ? r.curves[0] : null;
    add("Model", String(r.model || "4pl").toUpperCase(), `${(r.curves || []).length} curve(s)`);
    if (c0) {
      add("EC50 / IC50", fmtNum(c0.ec50), c0.group ? `Group: ${c0.group}` : "");
      add("Hill Slope", fmtNum(c0.hill_slope), c0.r_squared !== undefined ? `R\u00b2 = ${fmtNum(c0.r_squared)}` : "");
    }
    if (r.ec50_comparison && r.ec50_comparison.p_value !== undefined) {
      add("EC50 F-test p", fmtNum(r.ec50_comparison.p_value), `F = ${fmtNum(r.ec50_comparison.f_statistic)}`);
    }
  } else if (analysisId === "standard_curve") {
    const m = r.metrics || r.fit || {};
    add("Model", String(r.model || "4pl").toUpperCase(), `Weight: ${r.weighting || "none"}`);
    if (m.r_squared !== undefined || m.r2 !== undefined) {
      add("R\u00b2", fmtNum(m.r_squared ?? m.r2), `Standards: ${formatInt((r.standards_qc || []).length)}`);
    }
    const unk = r.unknowns || [];
    const nOor = unk.filter((u) => u && u.oor_flag).length;
    add("Unknowns", formatInt(unk.length), `OOR flagged: ${formatInt(nOor)}`);
  } else if (analysisId === "enzyme_kinetics") {
    const fits = r.fits || r.curves || [];
    const c0 = fits[0] || null;
    add("Model", r.model === "hill" ? "Hill" : "Michaelis\u2013Menten", `${fits.length} fit(s)`);
    if (c0) {
      add("Vmax", fmtNum(c0.vmax), c0.vmax_se !== undefined ? `SE ${fmtNum(c0.vmax_se)}` : "");
      add(r.model === "hill" ? "K0.5" : "Km", fmtNum(c0.km ?? c0.k_half), c0.r_squared !== undefined ? `R\u00b2 = ${fmtNum(c0.r_squared)}` : "");
      if (c0.kcat !== undefined && c0.kcat !== null) add("kcat", fmtNum(c0.kcat));
    }
  } else if (analysisId === "growth_curve") {
    const fits = r.fits || r.curves || [];
    const c0 = fits[0] || null;
    add("Model", String(r.model || "gompertz"), `${fits.length} fit(s)`);
    if (c0) {
      add("Max Rate (\u03bcmax)", fmtNum(c0.mu_max), c0.doubling_time ? `Doubling: ${fmtNum(c0.doubling_time)}` : "");
      add("Lag Phase (\u03bb)", fmtNum(c0.lag_time), `K = ${fmtNum(c0.carrying_capacity ?? c0.asymptote)}`);
      add("Empirical AUC", fmtNum(c0.auc_empirical), c0.r_squared !== undefined ? `R\u00b2 = ${fmtNum(c0.r_squared)}` : "");
    }
  } else if (analysisId === "qpcr") {
    add("Method", r.method === "pfaffl" ? "Pfaffl" : "Livak 2^\u2212\u0394\u0394Ct", `Calibrator: ${r.calibrator_group || ""}`);
    add("Target Genes", formatInt((r.target_genes || r.group_summaries || []).length), `Refs: ${(r.reference_genes || []).join(", ")}`);
    add("QC Flagged Reps", formatInt((r.flagged_replicate_groups || []).length));
  } else if (analysisId === "plate") {
    const qc = r.qc || r;
    add("Plate Format", `${r.plate_format || 96}-well`, `Blank: ${r.blank_method || "mean"}`);
    add("Z'-Factor", fmtNum(qc.z_prime), qc.z_prime_tier || "");
    add("SSMD QC", fmtNum(qc.ssmd ?? qc.ssmd_qc), qc.ssmd_tier || qc.ssmd_qc_tier || "");
    if (r.edge_effect) {
      add("Edge Drift", r.edge_effect.pct_drift !== undefined ? `${fmtNum(r.edge_effect.pct_drift, 2)}%` : "\u2014", r.edge_effect.p_value !== undefined ? `p = ${fmtNum(r.edge_effect.p_value)}` : "");
    }
  } else if (analysisId === "kaplan_meier" || analysisId === "log_rank") {
    const lr = r.log_rank || r;
    if (lr.chi2 !== undefined || lr.statistic !== undefined) {
      add("Log-Rank \u03c7\u00b2", fmtNum(lr.chi2 ?? lr.statistic), `p = ${fmtNum(lr.p_value)}`);
    }
    const grps = r.curves || r.groups || [];
    if (Array.isArray(grps) && grps.length > 0) {
      add("Arms", formatInt(grps.length), `N = ${formatInt(r.n_total || 0)}`);
      if (grps[0]) add(`Median (${grps[0].group})`, fmtNum(grps[0].median_survival));
    }
  } else if (analysisId === "cox_ph") {
    const ms = r.model_summary || r;
    add("N / Events", `${formatInt(r.n_total || 0)} / ${formatInt(r.n_events || 0)}`, `Ties: ${r.ties || "efron"}`);
    add("Harrell C-Index", fmtNum(ms.concordance_index ?? r.c_index));
    if (ms.lrt_p !== undefined) add("Omnibus LRT p", fmtNum(ms.lrt_p), `AIC ${fmtNum(ms.aic, 1)}`);
  } else if (analysisId === "ols_regression") {
    const ms = r.model_summary || r;
    const diag = r.diagnostics || {};
    add("R\u00b2 / Adj R\u00b2", `${fmtNum(ms.r2 ?? ms.r_squared)} / ${fmtNum(ms.adj_r2 ?? ms.adj_r_squared)}`, `N = ${formatInt(r.n_total || r.n_obs || 0)}`);
    add("F-Statistic", fmtNum(ms.f_stat ?? ms.f_statistic), `p = ${fmtNum(ms.f_p ?? ms.f_p_value)}`);
    if (ms.rmse !== undefined) add("RMSE", fmtNum(ms.rmse), ms.durbin_watson !== undefined ? `DW = ${fmtNum(ms.durbin_watson, 3)}` : "");
    if (diag.max_cooks_d !== undefined || r.max_cooks_distance !== undefined) {
      add("Max Cook's D", fmtNum(diag.max_cooks_d ?? r.max_cooks_distance));
    }
  } else if (analysisId === "logistic_regression") {
    const ms = r.model_summary || r;
    const cm = r.confusion_matrix || r.metrics || {};
    add("McFadden R\u00b2", fmtNum(ms.mcfadden_r2), `N = ${formatInt(r.n_total || 0)}`);
    if (ms.auc !== undefined) add("ROC AUC", fmtNum(ms.auc), `95% CI [${fmtNum(ms.auc_ci_low, 3)}, ${fmtNum(ms.auc_ci_high, 3)}]`);
    if (cm.accuracy !== undefined) {
      add("Accuracy", fmtNum(cm.accuracy), `Sens ${fmtNum(cm.sensitivity, 3)} / Spec ${fmtNum(cm.specificity, 3)}`);
    }
    if (r.hosmer_lemeshow) add("Hosmer\u2013Lemeshow p", fmtNum(r.hosmer_lemeshow.p_value));
  } else if (analysisId === "roc_auc") {
    const c0 = Array.isArray(r.curves) && r.curves[0] ? r.curves[0] : null;
    if (c0) {
      add(`AUC (${c0.score_col})`, fmtNum(c0.auc), `95% CI [${fmtNum(c0.ci_low, 3)}, ${fmtNum(c0.ci_high, 3)}]`);
      add("Optimal Cutoff (Youden)", fmtNum(c0.optimal_threshold), `J = ${fmtNum(c0.youden_j, 3)}`);
    }
    const cmp = r.delong_comparisons || r.pairwise_delong || [];
    if (Array.isArray(cmp) && cmp[0]) {
      add("DeLong Comparison p", fmtNum(cmp[0].p_value));
    }
  } else if (analysisId === "kmeans") {
    add("Clusters (k)", formatInt(r.k || 0), `N = ${formatInt(r.n_total || 0)}`);
    add("Silhouette", fmtNum(r.silhouette_score), r.silhouette_status || "");
    add("Inertia (SSE)", fmtNum(r.inertia), `${formatInt(r.n_iter || 0)} iters`);
  } else if (analysisId === "tsne") {
    add("Embedded Points", formatInt(r.n_total || 0), `Perplexity: ${r.perplexity}`);
    add("Final KL Divergence", fmtNum(r.kl_final ?? r.kl_divergence), `${formatInt(r.n_iter || 0)} iters`);
  } else if (analysisId === "gsea_ora" || analysisId === "gsea_preranked") {
    const rows = r.results || r.pathways || [];
    const sig = r.n_significant_fdr_05 ?? r.n_significant_fdr_25 ?? rows.filter((x) => (x.fdr_q ?? x.p_adj ?? 1) < 0.05).length;
    add("Tested Gene Sets", formatInt(r.n_pathways_tested ?? rows.length), `Significant: ${formatInt(sig)}`);
    if (rows[0]) {
      add("Top Pathway", String(rows[0].pathway || rows[0].term || ""), `q = ${fmtNum(rows[0].fdr_q ?? rows[0].p_adj)}`);
    }
  } else if (analysisId === "drug_synergy") {
    const s = r.summary || r;
    add("Mean HSA", fmtNum(s.hsa_mean ?? s.mean_hsa));
    add("Mean Bliss", fmtNum(s.bliss_mean ?? s.mean_bliss));
    add("Mean Loewe", fmtNum(s.loewe_mean ?? s.mean_loewe));
    add("Mean ZIP", fmtNum(s.zip_mean ?? s.mean_zip));
  } else if (analysisId === "nested_test") {
    const na = r.nested_anova || r.mixed_model || r;
    add("Nested Test", r.test_label || "Nested", `Bio N: ${formatInt(r.n_biological_total || 0)} (Tech: ${formatInt(r.n_technical_total || 0)})`);
    add("Test Statistic", fmtNum(na.f_statistic ?? na.statistic), `p = ${fmtNum(na.p_value)}`);
    if (r.variance_components && r.variance_components.icc !== undefined) {
      add("Replicate ICC", fmtNum(r.variance_components.icc));
    }
  } else if (analysisId === "two_way_anova") {
    add("ANOVA Type", `Type ${r.anova_type || 2}`, `N = ${formatInt(r.n_total || 0)}`);
    add("Terms", formatInt((r.anova_table || []).length), `Post-hoc pairs: ${formatInt((r.post_hoc || []).length)}`);
  } else if (analysisId === "rm_mixed_anova") {
    const rm = r.rm_anova || r.mixed_effects || r;
    add("Missing Cells", r.has_missing_cells ? "Yes (MixedLM)" : "Balanced RM");
    if (rm.gg_epsilon !== undefined) add("GG Epsilon (\u03b5)", fmtNum(rm.gg_epsilon), rm.gg_p_value !== undefined ? `GG p = ${fmtNum(rm.gg_p_value)}` : "");
    if (rm.f_statistic !== undefined) add("RM F-Statistic", fmtNum(rm.f_statistic), `p = ${fmtNum(rm.p_value)}`);
  } else if (analysisId === "bland_altman") {
    add("Mean Bias", fmtNum(r.bias), `SD = ${fmtNum(r.sd_diff)}`);
    add("95% LoA", `[${fmtNum(r.loa_low ?? r.loa_lower, 3)}, ${fmtNum(r.loa_high ?? r.loa_upper, 3)}]`, `N = ${formatInt(r.n_total || r.n_pairs || 0)}`);
    if (r.proportional_bias && r.proportional_bias.p_value !== undefined) {
      add("Proportional Bias p", fmtNum(r.proportional_bias.p_value));
    }
  } else if (analysisId === "deming_regression") {
    add("Slope", fmtNum(r.slope), `95% CI [${fmtNum(r.slope_ci_low, 3)}, ${fmtNum(r.slope_ci_high, 3)}]`);
    add("Intercept", fmtNum(r.intercept), `95% CI [${fmtNum(r.intercept_ci_low, 3)}, ${fmtNum(r.intercept_ci_high, 3)}]`);
    add("Error Ratio (\u03bb)", fmtNum(r.error_ratio), `N = ${formatInt(r.n_total || 0)}`);
  } else if (analysisId === "outlier_detection") {
    add("Method", String(r.method || "rout").toUpperCase(), `N = ${formatInt(r.n_total || 0)}`);
    add("Outliers Flagged", formatInt(r.n_outliers ?? (r.outliers || []).length));
  } else if (analysisId === "power_analysis") {
    add("Solved For", String(r.solve_for || ""), String(r.test_type || ""));
    add("n / Group", fmtNum(r.n_per_group, 1), r.n_per_group_exact ? `Exact: ${fmtNum(r.n_per_group_exact, 2)}` : "");
    add("Power (1 \u2212 \u03b2)", fmtNum(r.power, 4), `\u03b1 = ${fmtNum(r.alpha, 3)}`);
    add("Effect Size", fmtNum(r.effect_size, 4), r.pilot_estimate ? "From pilot data" : "Specified");
  } else if (analysisId === "upset") {
    add("Total Items", formatInt(r.n_rows || r.n_total || 0), `Union: ${formatInt(r.union_size || 0)}`);
    add("Non-Empty Intersections", formatInt(r.n_total_intersections ?? (r.intersections || []).length));
  } else if (analysisId === "cytometry_gate") {
    add("Gated Events", formatInt(r.n_gated ?? r.gated_count ?? 0), `${fmtNum(r.pct_parent, 2)}% of ${formatInt(r.n_parent || 0)}`);
    if (r.x_stats_gated) add("X MFI (Gated)", fmtNum(r.x_stats_gated.median ?? r.x_stats_gated.mean));
    if (r.y_stats_gated) add("Y MFI (Gated)", fmtNum(r.y_stats_gated.median ?? r.y_stats_gated.mean));
  } else if (analysisId === "marker_selection") {
    const m = r.markers || r.results || [];
    add("Features Ranked", formatInt(r.n_features ?? m.length), `${r.group_a} vs ${r.group_b}`);
    if (m[0]) add("Top Marker", String(m[0].feature || ""), `SNR = ${fmtNum(m[0].snr, 3)}`);
  }

  return cards;
}

const PREFERRED_TABLE_KEYS = [
  ["curves", "Fitted Curve Parameters"],
  ["fits", "Fitted Model Parameters"],
  ["unknowns", "Back-Calculated Unknowns"],
  ["standards_qc", "Calibration Standards QC"],
  ["group_summaries", "Group Summary"],
  ["statistical_tests", "Statistical Comparisons"],
  ["replicates", "Replicate Summary & Hit Tiers"],
  ["replicate_summaries", "Biological Replicate Summaries"],
  ["condition_summaries", "Condition Summaries"],
  ["cell_summaries", "Factor Cell Summaries"],
  ["groups", "Group Summary"],
  ["coefficients", "Model Coefficients"],
  ["delong_comparisons", "Pairwise DeLong AUC Comparisons"],
  ["clusters", "Cluster Centroids & Sizes"],
  ["results", "Analysis Results"],
  ["anova_table", "ANOVA Table"],
  ["post_hoc", "Post-Hoc Comparisons"],
  ["outliers", "Flagged Outliers"],
  ["intersections", "Exclusive Set Intersections"],
  ["markers", "Ranked Marker Features"],
  ["attrition_table", "Sample Size with Attrition"],
  ["ph_assumption", "Schoenfeld PH Assumption Check"],
];

function renderObjectArrayTable(title, rows) {
  if (!Array.isArray(rows) || rows.length === 0 || typeof rows[0] !== "object" || rows[0] === null) {
    return null;
  }

  // Filter out large nested arrays/objects (like curve_x / curve_y coordinates) so tables stay crisp & readable
  const colSet = new Set();
  for (const row of rows.slice(0, 20)) {
    for (const [k, v] of Object.entries(row)) {
      if (v === null || v === undefined || typeof v !== "object") {
        colSet.add(k);
      } else if (Array.isArray(v) && v.length <= 4 && v.every((x) => typeof x !== "object")) {
        colSet.add(k);
      }
    }
  }
  const cols = Array.from(colSet).slice(0, 12);
  if (cols.length === 0) {
    return null;
  }

  const displayRows = rows.slice(0, MAX_TABLE_ROWS_DISPLAY);
  const theadRow = el(
    "tr",
    {},
    cols.map((c) => el("th", { scope: "col", text: c.replace(/_/g, " ") }))
  );
  const tbodyRows = displayRows.map((row) =>
    el(
      "tr",
      {},
      cols.map((c) => {
        const val = row[c];
        const text = Array.isArray(val) ? val.map((x) => fmtNum(x, 3)).join(", ") : fmtNum(val, 4);
        return el("td", { text, title: text });
      })
    )
  );

  const card = el("div", { className: "bio-result-card" }, [
    el("div", { className: "bio-result-card-head" }, [
      el("h3", { className: "bio-result-card-title", text: title }),
      el("span", {
        className: "bio-result-count",
        text: rows.length > displayRows.length ? `Showing ${displayRows.length} of ${formatInt(rows.length)}` : `${formatInt(rows.length)} row${rows.length === 1 ? "" : "s"}`,
      }),
    ]),
    el("div", { className: "bio-table-wrap" }, [
      el("table", { className: "bio-summary-table" }, [
        el("thead", {}, [theadRow]),
        el("tbody", {}, tbodyRows),
      ]),
    ]),
  ]);

  return card;
}

// === Execute Analysis ===

export async function runCurrentBioAnalysis() {
  const spec = ANALYSIS_MAP.get(bioState.activeAnalysis);
  if (!spec) {
    return null;
  }
  if (!state.datasetId && !spec.allowsNoDataset) {
    showError("Upload a dataset or load the sample dataset first to run this analysis.");
    return null;
  }

  const rawVals = ensureParamsInitialized(spec.id);
  const params = buildBackendParams(spec, rawVals);

  // Friendly pre-flight validation on required fields
  for (const f of spec.fields) {
    if (!f.required) continue;
    const v = params[f.key];
    const empty =
      v === undefined ||
      v === null ||
      v === "" ||
      (Array.isArray(v) && v.length === 0);
    if (empty) {
      showError(`Please provide "${f.label}" before running ${spec.label}.`);
      return null;
    }
  }

  clearError();
  bioState.isLoading = true;
  setRunButtonLoading(true);

  const effectivePub = bioState.pubMode || state.theme === "light";
  const plotParams = {
    pub_mode: effectivePub,
  };
  if (bioState.journalPreset) {
    plotParams.journal_preset = bioState.journalPreset;
  }

  try {
    const res = await fetchJson(
      spec.endpoint,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          dataset_id: state.datasetId || null,
          filter_state: buildValidFilterState(),
          params,
          plot_params: plotParams,
          include_plot: true,
          include_code: true,
        }),
      },
      "stats",
      { progressLabel: `Running ${spec.label}...` }
    );

    if (!res || res.aborted || !res.data) {
      return null;
    }

    const data = res.data;
    bioState.lastResult = data;
    bioState.lastAnalysisId = spec.id;
    bioState.lastParamsSent = deepCloneJson(params);
    state.lastBioSpec = { analysis_type: spec.id, params: deepCloneJson(params) };
    state.lastBioResult = data;

    await renderResultsPane(spec, data);
    emit("bio-analysis-completed", { analysis: spec.id, result: data });
    return data;
  } catch (err) {
    if (!err.handled) {
      showError(err.detail || err.message || `Failed to run ${spec.label}.`);
    }
    return null;
  } finally {
    bioState.isLoading = false;
    setRunButtonLoading(false);
  }
}

function setRunButtonLoading(loading) {
  const btn = byId("btn-run-bio-assay");
  if (!btn) {
    return;
  }
  btn.disabled = loading;
  btn.textContent = loading ? "Running\u2026" : "Run Analysis";
}

// === Rendering: Controls Pane ===

function renderFieldControl(spec, f, vals) {
  const fieldId = `bio-param-${spec.id}-${f.key}`;

  if (f.kind === "checkbox") {
    const input = el("input", {
      type: "checkbox",
      id: fieldId,
      checked: Boolean(vals[f.key]),
      onChange: () => {
        vals[f.key] = input.checked;
      },
    });
    return el("label", { className: "bio-check-field", htmlFor: fieldId }, [
      input,
      el("span", { text: f.label }),
    ]);
  }

  if (f.kind === "gmt") {
    const textarea = el("textarea", {
      id: fieldId,
      className: "text-input bio-textarea",
      rows: "4",
      placeholder: "PATHWAY_A\tDescription\tGENE1\tGENE2\tGENE3",
      value: String(vals[f.key] || ""),
      "aria-label": f.label,
      onInput: () => {
        vals[f.key] = textarea.value;
      },
    });
    const fileInput = el("input", {
      type: "file",
      id: `${fieldId}-file`,
      accept: ".gmt,.tsv,.txt",
      hidden: true,
      onChange: async () => {
        const file = fileInput.files && fileInput.files[0];
        if (!file) return;
        const text = await file.text();
        vals[f.key] = text;
        textarea.value = text;
        showToast(`Loaded gene sets from ${file.name} (${text.split(/\r?\n/).filter(Boolean).length} sets).`, {
          variant: "success",
          duration: 2800,
        });
      },
    });
    return el("div", { className: "bio-field" }, [
      el("div", { className: "bio-field-row-head" }, [
        el("label", { className: "bio-field-label", htmlFor: fieldId, text: f.label }),
        el("button", {
          type: "button",
          className: "btn btn-secondary btn-xs",
          text: "Upload .gmt",
          onClick: () => fileInput.click(),
        }),
      ]),
      fileInput,
      textarea,
    ]);
  }

  if (f.kind === "line_list") {
    const ta = el("textarea", {
      id: fieldId,
      className: "text-input bio-textarea",
      rows: "2",
      placeholder: f.placeholder || "",
      value: String(vals[f.key] || ""),
      "aria-label": f.label,
      onInput: () => {
        vals[f.key] = ta.value;
      },
    });
    return el("label", { className: "bio-field", htmlFor: fieldId }, [
      el("span", { className: "bio-field-label", text: f.label }),
      ta,
    ]);
  }

  if (f.kind === "cols_multi_num" || f.kind === "cols_multi_all") {
    const cands = getColumnsByKind(f.kind);
    const selectedSet = new Set(Array.isArray(vals[f.key]) ? vals[f.key] : []);
    const listWrap = el("div", { className: "bio-multi-cols", role: "group", "aria-label": f.label });
    const capped = cands.slice(0, 60);
    if (capped.length === 0) {
      listWrap.appendChild(el("span", { className: "bio-muted-note", text: "No matching columns available." }));
    } else {
      for (const colName of capped) {
        const cb = el("input", {
          type: "checkbox",
          checked: selectedSet.has(colName),
          onChange: () => {
            if (cb.checked) {
              selectedSet.add(colName);
            } else {
              selectedSet.delete(colName);
            }
            vals[f.key] = Array.from(selectedSet);
          },
        });
        listWrap.appendChild(
          el("label", { className: "bio-multi-chip" }, [cb, el("span", { text: colName, title: colName })])
        );
      }
      if (cands.length > capped.length) {
        listWrap.appendChild(
          el("span", { className: "bio-muted-note", text: `Showing first ${capped.length} of ${cands.length} columns.` })
        );
      }
    }
    return el("div", { className: "bio-field" }, [
      el("span", { className: "bio-field-label", text: f.label }),
      listWrap,
    ]);
  }

  if (f.kind === "select") {
    const sel = el(
      "select",
      {
        id: fieldId,
        className: "select-control select-xs",
        "aria-label": f.label,
        onChange: () => {
          vals[f.key] = sel.value;
          if (spec.id === "cytometry_gate" || spec.id === "power_analysis" || spec.id === "two_way_anova") {
            renderControlsPane();
          }
        },
      },
      (f.options || []).map(([ov, ol]) =>
        el("option", { value: ov, text: ol, selected: String(vals[f.key]) === String(ov) })
      )
    );
    return el("label", { className: "bio-field", htmlFor: fieldId }, [
      el("span", { className: "bio-field-label", text: f.label }),
      sel,
    ]);
  }

  if (f.kind.startsWith("col_")) {
    const isOpt = f.kind.endsWith("_opt");
    const cands = getColumnsByKind(f.kind);
    const opts = [];
    if (isOpt) {
      opts.push(el("option", { value: "", text: "(None)", selected: !vals[f.key] }));
    } else if (cands.length === 0) {
      opts.push(el("option", { value: "", text: "(No matching columns)" }));
    }
    for (const c of cands.slice(0, 120)) {
      opts.push(el("option", { value: c, text: c, selected: vals[f.key] === c }));
    }
    const sel = el(
      "select",
      {
        id: fieldId,
        className: "select-control select-xs",
        "aria-label": f.label,
        onChange: () => {
          vals[f.key] = sel.value;
        },
      },
      opts
    );
    return el("label", { className: "bio-field", htmlFor: fieldId }, [
      el("span", { className: "bio-field-label", text: f.label }),
      sel,
    ]);
  }

  // Number / text / csv_list / kv_num_map
  const isNum = f.kind === "number" || f.kind === "number_opt";
  const input = el("input", {
    type: isNum ? "number" : "text",
    id: fieldId,
    className: "text-input",
    value: vals[f.key] !== undefined && vals[f.key] !== null ? String(vals[f.key]) : "",
    placeholder: f.placeholder || "",
    min: f.min !== undefined ? String(f.min) : undefined,
    max: f.max !== undefined ? String(f.max) : undefined,
    step: f.step !== undefined ? String(f.step) : isNum ? "any" : undefined,
    "aria-label": f.label,
    onInput: () => {
      vals[f.key] = input.value;
    },
  });
  return el("label", { className: "bio-field", htmlFor: fieldId }, [
    el("span", { className: "bio-field-label", text: f.label }),
    input,
  ]);
}

function renderControlsPane() {
  const pane = byId("bio-controls-pane");
  if (!pane) {
    return;
  }
  clearChildren(pane);

  const spec = ANALYSIS_MAP.get(bioState.activeAnalysis) || BIO_ANALYSES[0];
  bioState.activeGroup = spec.group;
  const vals = ensureParamsInitialized(spec.id);

  // 1. Task Group Pills
  const groupBar = el(
    "div",
    { className: "bio-group-pills", role: "tablist", "aria-label": "Scientific analysis categories" },
    BIO_ANALYSIS_GROUPS.map((g) => {
      const active = g.id === bioState.activeGroup;
      return el("button", {
        type: "button",
        role: "tab",
        id: `bio-group-${g.id}`,
        className: `bio-group-pill${active ? " active" : ""}`,
        "aria-selected": String(active),
        text: g.label,
        onClick: () => {
          bioState.activeGroup = g.id;
          const firstInGroup = BIO_ANALYSES.find((a) => a.group === g.id);
          if (firstInGroup && firstInGroup.id !== bioState.activeAnalysis) {
            bioState.activeAnalysis = firstInGroup.id;
            renderEmptyResultsState();
          }
          renderControlsPane();
        },
      });
    })
  );
  pane.appendChild(groupBar);

  // 2. Analysis Selector Dropdown (all 27 grouped cleanly by optgroup)
  const analysisSel = el("select", {
    id: "bio-analysis-select",
    className: "select-control",
    "aria-label": "Scientific analysis",
    onChange: () => {
      const next = ANALYSIS_MAP.get(analysisSel.value);
      if (next && next.id !== bioState.activeAnalysis) {
        bioState.activeAnalysis = next.id;
        bioState.activeGroup = next.group;
        renderEmptyResultsState();
        renderControlsPane();
      }
    },
  });
  for (const grp of BIO_ANALYSIS_GROUPS) {
    const og = el("optgroup", { label: grp.label });
    for (const a of BIO_ANALYSES.filter((x) => x.group === grp.id)) {
      og.appendChild(el("option", { value: a.id, text: a.label, selected: a.id === spec.id }));
    }
    analysisSel.appendChild(og);
  }
  pane.appendChild(
    el("label", { className: "bio-field", htmlFor: "bio-analysis-select" }, [
      el("span", { className: "bio-field-label", text: "Analysis (27 Scientific Engines)" }),
      analysisSel,
    ])
  );

  // 3. Collapsible Plain-Language Help Card (V3-08)
  const helpDetails = el("details", { className: "analysis-help-card", open: true }, [
    el("summary", { className: "analysis-help-summary", text: "Plain-Language Guide" }),
    el("p", { className: "analysis-help-line" }, [
      el("strong", { text: "What it answers: " }),
      spec.help.answers,
    ]),
    el("p", { className: "analysis-help-line" }, [
      el("strong", { text: "Required columns: " }),
      spec.help.requires,
    ]),
    el("p", { className: "analysis-help-line" }, [
      el("strong", { text: "How to read: " }),
      spec.help.read,
    ]),
  ]);
  pane.appendChild(helpDetails);

  // 4. Explicit Local-Only Advisory Banner (when applicable)
  if (spec.localAdvisory) {
    pane.appendChild(
      el("div", { className: "bio-local-advisory", role: "note" }, [
        el("span", { className: "bio-local-badge", text: "Local-only cap" }),
        el("span", { text: spec.localAdvisory }),
      ])
    );
  }

  // 5. Dynamic Parameter Fields
  const formHost = el("div", { className: "bio-params-form" });
  for (const f of spec.fields) {
    // Contextual field visibility to keep forms calm and minimal
    if (spec.id === "cytometry_gate") {
      if (f.key.startsWith("rect_") && vals.gate_type !== "rect") continue;
      if (f.key === "polygon_text" && vals.gate_type !== "polygon") continue;
    }
    if (spec.id === "two_way_anova" && f.key === "control_group" && vals.posthoc !== "dunnett") {
      continue;
    }
    if (spec.id === "power_analysis") {
      if ((f.key === "p1" || f.key === "p2") && vals.test_type !== "two_proportion") continue;
      if (f.key === "k_groups" && vals.test_type !== "one_way_anova") continue;
      if (f.key === "n_per_group" && vals.solve_for === "sample_size") continue;
      if (f.key === "power" && vals.solve_for === "power") continue;
    }
    formHost.appendChild(renderFieldControl(spec, f, vals));
  }

  // Pilot Power 1-click helper button
  if (spec.id === "power_analysis" && state.datasetId) {
    formHost.appendChild(
      el("button", {
        type: "button",
        id: "btn-bio-pilot-estimate",
        className: "btn btn-accent-subtle btn-xs",
        text: "Estimate Effect & Run from Active Pilot Data",
        onClick: () => {
          const numCols = getColumnsByKind("col_num");
          const catCols = getColumnsByKind("col_cat");
          if (!vals.pilot_value_col && numCols[0]) vals.pilot_value_col = numCols[0];
          if (!vals.pilot_group_col && catCols[0]) vals.pilot_group_col = catCols[0];
          vals.effect_size = "";
          renderControlsPane();
          runCurrentBioAnalysis();
        },
      })
    );
  }
  pane.appendChild(formHost);

  // 6. Plot Display & Publication Options
  const pubCb = el("input", {
    type: "checkbox",
    id: "bio-pub-mode-toggle",
    checked: bioState.pubMode,
    onChange: () => {
      bioState.pubMode = pubCb.checked;
      if (bioState.lastRawPlot) {
        renderBioPlot(bioState.lastRawPlot, bioState.lastAnalysisId);
      }
    },
  });
  const presetSel = el(
    "select",
    {
      id: "bio-journal-preset",
      className: "select-control select-xs",
      "aria-label": "Journal figure preset",
      onChange: () => {
        bioState.journalPreset = presetSel.value;
      },
    },
    [
      el("option", { value: "", text: "Screen Size", selected: !bioState.journalPreset }),
      ...Object.values(JOURNAL_PRESETS).map((p) =>
        el("option", { value: p.id, text: p.label, selected: bioState.journalPreset === p.id })
      ),
    ]
  );

  pane.appendChild(
    el("div", { className: "bio-plot-prefs" }, [
      el("label", { className: "bio-check-field", htmlFor: "bio-pub-mode-toggle" }, [
        pubCb,
        el("span", { text: "Publication Mode (White + Okabe\u2013Ito)" }),
      ]),
      el("label", { className: "bio-field", htmlFor: "bio-journal-preset" }, [
        el("span", { className: "bio-field-label", text: "Export Journal Preset" }),
        presetSel,
      ]),
    ])
  );

  // 7. Primary Run CTA
  pane.appendChild(
    el("button", {
      type: "button",
      id: "btn-run-bio-assay",
      className: "btn btn-primary bio-run-btn",
      text: bioState.isLoading ? "Running\u2026" : "Run Analysis",
      disabled: bioState.isLoading,
      onClick: () => runCurrentBioAnalysis(),
    })
  );

  // 8. Interactive Plate Editor mount inside results or controls when Plate analysis is selected
  renderPlateEditorAreaIfNeeded(spec);
  bioState.controlsDirty = false;
}

function renderPlateEditorAreaIfNeeded(spec) {
  const resultsPane = byId("bio-results-pane");
  if (!resultsPane) {
    return;
  }
  const existingHost = byId("bio-plate-editor-card");
  if (!spec.hasPlateEditor) {
    if (plateEditorCtrl) {
      plateEditorCtrl.destroy();
      plateEditorCtrl = null;
    }
    if (existingHost) {
      existingHost.remove();
    }
    return;
  }
  if (!existingHost) {
    if (plateEditorCtrl) {
      plateEditorCtrl.destroy();
      plateEditorCtrl = null;
    }
    const editorHost = el("div", { id: "bio-plate-editor-host" });
    const card = el("div", { id: "bio-plate-editor-card", className: "bio-result-card" }, [
      el("div", { className: "bio-result-card-head" }, [
        el("h3", { className: "bio-result-card-title", text: "Interactive 96 / 384-Well Plate Layout Editor" }),
        el("span", { className: "bio-result-count", text: "Undo/Redo enabled (Cmd/Ctrl+Z)" }),
      ]),
      editorHost,
    ]);
    resultsPane.prepend(card);
    plateEditorCtrl = createPlateEditor(editorHost);
  }
}

// === Rendering: Results Pane ===

async function renderResultsPane(spec, result) {
  const resultsPane = byId("bio-results-pane");
  if (!resultsPane) {
    return;
  }
  const preservedPlateCard = spec.hasPlateEditor ? byId("bio-plate-editor-card") : null;
  clearChildren(resultsPane);
  if (preservedPlateCard) {
    resultsPane.appendChild(preservedPlateCard);
  } else if (spec.hasPlateEditor) {
    renderPlateEditorAreaIfNeeded(spec);
  }

  // 1. Action Bar
  const actionButtons = [];
  const apaText = result.apa_report || result.apa_text || "";
  if (apaText) {
    actionButtons.push(
      el("button", {
        type: "button",
        id: "btn-bio-copy-apa",
        className: "btn btn-secondary btn-xs",
        text: "Copy Summary",
        onClick: async () => {
          const ok = await writeTextToClipboard(apaText);
          if (ok) {
            showToast("Copied scientific summary to clipboard.", { variant: "success", duration: 2400 });
          } else {
            emit("open-code-modal", { code: apaText, title: `${spec.label} \u2014 Summary` });
          }
        },
      })
    );
  }
  if (result.python_code) {
    actionButtons.push(
      el("button", {
        type: "button",
        id: "btn-bio-view-code",
        className: "btn btn-accent-subtle btn-xs",
        text: "View / Copy Python Code",
        onClick: () => {
          emit("open-code-modal", {
            code: result.python_code,
            title: `Reproducible Python Code \u2014 ${spec.label}`,
          });
        },
      })
    );
  }
  if (result.plot && Array.isArray(result.plot.traces) && result.plot.traces.length > 0) {
    actionButtons.push(
      el("button", {
        type: "button",
        id: "btn-bio-export-svg",
        className: "btn btn-secondary btn-xs",
        text: "Export SVG",
        onClick: () => exportBioPlotSvg(),
      }),
      el("button", {
        type: "button",
        id: "btn-bio-export-png",
        className: "btn btn-secondary btn-xs",
        text: "Export PNG",
        onClick: () => exportBioPlotPng(),
      }),
      el("button", {
        type: "button",
        id: "btn-bio-pin-composer",
        className: "btn btn-secondary btn-xs",
        text: "Pin to Composer",
        onClick: () => pinBioPlotToComposer(),
      })
    );
  }
  if (spec.id === "kmeans" && Array.isArray(result.row_indices) && result.row_indices.length > 0) {
    actionButtons.push(
      el("button", {
        type: "button",
        id: "btn-bio-save-clusters",
        className: "btn btn-primary btn-xs",
        text: "Save Clusters as Column",
        onClick: () => saveKmeansClustersAsColumn(result),
      })
    );
  }
  resultsPane.appendChild(el("div", { className: "bio-action-bar" }, actionButtons));

  // 2. KPI Cards Grid
  const kpis = extractKpiCards(spec.id, result);
  if (kpis.length > 0) {
    resultsPane.appendChild(
      el(
        "div",
        { className: "bio-kpi-grid" },
        kpis.map((k) =>
          el("div", { className: "kpi-card" }, [
            el("span", { className: "kpi-label", text: k.label }),
            el("span", { className: "kpi-value", text: k.value, title: k.value }),
            k.sub ? el("span", { className: "kpi-sub", text: k.sub }) : null,
          ])
        )
      )
    );
  }

  // 3. APA / Plain-Language Report Prose
  if (apaText) {
    resultsPane.appendChild(
      el("div", { id: "bio-apa-text", className: "bio-apa-box", text: apaText })
    );
  }

  // 4. Warnings List
  if (Array.isArray(result.warnings) && result.warnings.length > 0) {
    resultsPane.appendChild(
      el(
        "div",
        { className: "bio-warnings-box", role: "status" },
        result.warnings.map((w) => el("div", { className: "bio-warning-line", text: String(w) }))
      )
    );
  }

  // 5. Embedded Interactive Plotly Figure
  plotCanvasEl = null;
  if (result.plot && Array.isArray(result.plot.traces) && result.plot.traces.length > 0) {
    plotCanvasEl = el("div", { id: "bio-plot-canvas", className: "bio-plot-canvas" });
    resultsPane.appendChild(
      el("div", { className: "bio-plot-card" }, [plotCanvasEl])
    );
    await renderBioPlot(result.plot, spec.id);
  }

  // 6. Structured Summary Tables
  let renderedTableCount = 0;
  for (const [key, title] of PREFERRED_TABLE_KEYS) {
    if (Array.isArray(result[key]) && result[key].length > 0) {
      const tbl = renderObjectArrayTable(title, result[key]);
      if (tbl) {
        resultsPane.appendChild(tbl);
        renderedTableCount += 1;
      }
    }
  }

  // Fallback scalar metrics card if no table rendered (e.g., Log-Rank / Bland-Altman / Deming)
  if (renderedTableCount === 0) {
    const scalarEntries = Object.entries(result).filter(
      ([k, v]) =>
        k !== "python_code" &&
        k !== "apa_report" &&
        k !== "apa_text" &&
        k !== "analysis" &&
        (v === null || typeof v !== "object")
    );
    if (scalarEntries.length > 0) {
      resultsPane.appendChild(
        el("div", { className: "bio-result-card" }, [
          el("h3", { className: "bio-result-card-title", text: "Computed Parameters & Diagnostics" }),
          el(
            "div",
            { className: "bio-kv-grid" },
            scalarEntries.slice(0, 24).map(([k, v]) =>
              el("div", { className: "bio-kv-item" }, [
                el("span", { className: "bio-kv-key", text: k.replace(/_/g, " ") }),
                el("span", { className: "bio-kv-val", text: fmtNum(v, 5) }),
              ])
            )
          ),
        ])
      );
    }
  }
}

function renderEmptyResultsState() {
  const resultsPane = byId("bio-results-pane");
  if (!resultsPane) {
    return;
  }
  if (plotCanvasEl && window.Plotly && plotCanvasEl.classList.contains("js-plotly-plot")) {
    try {
      window.Plotly.purge(plotCanvasEl);
    } catch {
      // ignore
    }
  }
  plotCanvasEl = null;
  clearChildren(resultsPane);
  const spec = ANALYSIS_MAP.get(bioState.activeAnalysis) || BIO_ANALYSES[0];
  if (spec.hasPlateEditor) {
    renderPlateEditorAreaIfNeeded(spec);
  }
  resultsPane.appendChild(
    el("div", { className: "bio-empty-results" }, [
      el("h2", { className: "bio-empty-title", text: "Bio & Scientific Workbench" }),
      el("p", {
        className: "bio-empty-desc",
        text: "Select one of the 27 scientific analyses on the left, review the plain-language guide, and click Run Analysis to generate publication figures, statistical tables, and reproducible Python code.",
      }),
    ])
  );
}

// === Mounting, Tab Activation & 2-Step Launcher ===

function ensureMounted() {
  const host = byId("panel-assays");
  if (!host) {
    return false;
  }
  if (bioState.mounted && byId("bio-controls-pane") && byId("bio-results-pane")) {
    return true;
  }
  clearChildren(host);
  const grid = el("div", { className: "bio-workbench-grid" }, [
    el("div", { id: "bio-controls-pane", className: "bio-controls-pane" }),
    el("div", { id: "bio-results-pane", className: "bio-results-pane" }),
  ]);
  host.appendChild(grid);
  bioState.mounted = true;
  renderEmptyResultsState();
  return true;
}

/**
 * Jump directly to any of the 27 bio analyses (used by Start Screen "Fit a curve" & Cmd/Ctrl+K).
 * @param {string} analysisId
 * @param {{ params?: Record<string, any>, autoRun?: boolean }} [opts]
 */
export async function launchBioAnalysis(analysisId, opts = {}) {
  const spec = ANALYSIS_MAP.get(analysisId) || BIO_ANALYSES[0];
  const changed = spec.id !== bioState.activeAnalysis;
  bioState.activeAnalysis = spec.id;
  bioState.activeGroup = spec.group;
  emit("request-tab", "assays");
  if (!ensureMounted()) {
    return null;
  }
  const vals = ensureParamsInitialized(spec.id);
  if (opts && opts.params && typeof opts.params === "object") {
    Object.assign(vals, opts.params);
  }
  if (changed && bioState.lastAnalysisId !== spec.id) {
    renderEmptyResultsState();
  }
  renderControlsPane();
  if (opts && opts.autoRun) {
    return runCurrentBioAnalysis();
  }
  return null;
}

/** Idempotent initializer — binds event listeners lazily (0 startup API requests!). */
export function initBioAssays() {
  if (bioState.initialized) {
    return;
  }
  bioState.initialized = true;

  on("dataset-loaded", () => {
    const isNewDataset = state.datasetId !== bioState.lastDatasetId;
    bioState.lastDatasetId = state.datasetId || null;
    bioState.controlsDirty = true;
    if (isNewDataset) {
      bioState.paramValues = {};
      bioState.lastResult = null;
      bioState.lastRawPlot = null;
      bioState.lastPlotPayload = null;
    }
    if (state.activeTab === "assays" && ensureMounted()) {
      renderControlsPane();
      if (isNewDataset) {
        renderEmptyResultsState();
      }
    }
  });

  on("dataset-cleared", () => {
    bioState.lastDatasetId = null;
    bioState.paramValues = {};
    bioState.lastResult = null;
    bioState.lastRawPlot = null;
    bioState.lastPlotPayload = null;
    bioState.controlsDirty = true;
    if (bioState.mounted) {
      renderControlsPane();
      renderEmptyResultsState();
    }
  });

  on("tab-activated", (tabName) => {
    if (tabName === "assays" || state.activeTab === "assays") {
      if (ensureMounted() && (bioState.controlsDirty || !byId("bio-analysis-select"))) {
        renderControlsPane();
      }
      if (
        plotCanvasEl &&
        plotCanvasEl.isConnected &&
        plotCanvasEl.offsetParent !== null &&
        window.Plotly &&
        plotCanvasEl.classList.contains("js-plotly-plot")
      ) {
        window.Plotly.Plots.resize(plotCanvasEl);
      }
    }
  });

  on("theme-changed", () => {
    if (bioState.lastRawPlot && plotCanvasEl && plotCanvasEl.isConnected && state.activeTab === "assays") {
      renderBioPlot(bioState.lastRawPlot, bioState.lastAnalysisId);
    }
  });

  on("layout-resized", () => {
    if (
      plotCanvasEl &&
      plotCanvasEl.isConnected &&
      plotCanvasEl.offsetParent !== null &&
      window.Plotly &&
      state.activeTab === "assays" &&
      plotCanvasEl.classList.contains("js-plotly-plot")
    ) {
      window.Plotly.Plots.resize(plotCanvasEl);
    }
  });

  on("launch-bio-analysis", (payload) => {
    if (typeof payload === "string") {
      launchBioAnalysis(payload);
    } else if (payload && payload.analysisId) {
      launchBioAnalysis(payload.analysisId, payload);
    }
  });
}

export const bindBioAssayEvents = initBioAssays;
