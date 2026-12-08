"""References that a diagnosis session can request."""

WANDA = """Example completion using the Wanda importance score.
scores = W.abs() * input_l2
"""


SENSITIVITY_REFERENCES = {
    "owl": (
        "OWL uses the proportion of outlier scores within a layer as evidence "
        "for nonuniform sparsity. A candidate can explore whether outlier "
        "prevalence in its own D1 scores predicts sensitivity. "
        "https://proceedings.mlr.press/v235/yin24e.html"
    ),
    "dlp": (
        "DLP uses medians of pruning scores to derive relative layer "
        "importance. A candidate can explore a median-based statistic and "
        "explain how it is put on a common scale across modules. "
        "https://arxiv.org/abs/2505.23807"
    ),
    "probe": (
        "A local trial pruning probe can measure the relative squared Linear "
        "output error under a specified temporary pruning rule. Use it as "
        "optional evidence at selected rates or design another proxy."
    ),
}
