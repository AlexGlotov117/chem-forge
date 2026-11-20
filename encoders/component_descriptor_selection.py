"""Training-only feature filtering for the binary SLE descriptor experiment."""

import numpy as np
from sklearn.feature_selection import VarianceThreshold, mutual_info_regression


def select_component_descriptors(descriptors, gamma, observed, feature_names,
                                 variance_threshold=0.01, correlation_threshold=0.99,
                                 max_features=30, mi_threshold=1e-4,
                                 mi_scope="all_training"):
    """Filter by variance and correlation, then rank by MI with training ln(gamma).

    The unsupervised filters use distinct descriptor vectors, not repeated
    virtual pure-endpoint rows. MI can use all training rows or acquired SLE
    observations alone. Neither
    mode accesses the unselected experimental points.
    """
    descriptors = np.asarray(descriptors, dtype=float)
    gamma = np.asarray(gamma, dtype=float)
    observed = np.asarray(observed, dtype=bool)
    unique = np.unique(descriptors, axis=0)
    varying = VarianceThreshold(threshold=variance_threshold).fit(unique).get_support(indices=True)
    if not len(varying):
        raise ValueError("No molecular descriptors passed the variance filter.")
    pool = []
    for index in sorted(varying, key=lambda i: feature_names[i]):
        candidate = unique[:, index]
        if all(abs(np.corrcoef(candidate, unique[:, prior])[0, 1]) <= correlation_threshold
               for prior in pool):
            pool.append(index)
    if mi_scope not in ("all_training", "acquired_only"):
        raise ValueError("mi_scope must be all_training or acquired_only.")
    mi_rows = np.ones(len(gamma), dtype=bool) if mi_scope == "all_training" else observed
    if mi_rows.sum() < 3:
        raise ValueError("At least three training targets are needed for mutual information ranking.")
    mi = mutual_info_regression(
        descriptors[mi_rows][:, pool], np.log(gamma[mi_rows]),
        discrete_features=np.asarray([index < 1024 for index in pool]),
        n_neighbors=min(3, int(mi_rows.sum()) - 1), random_state=42,
    )
    order = sorted(range(len(pool)), key=lambda i: (-mi[i], feature_names[pool[i]]))
    passing = [i for i in order if mi[i] > mi_threshold]
    selected_order = passing[:max_features]
    chosen = [pool[i] for i in selected_order]
    record = {
        "raw_count": descriptors.shape[1],
        "distinct_training_chemicals": len(unique),
        "variance_threshold": variance_threshold,
        "after_variance": len(varying),
        "correlation_threshold": correlation_threshold,
        "after_collinearity": len(pool),
        "mi_scope": mi_scope,
        "mi_rows": int(mi_rows.sum()),
        "acquired_observations": int(observed.sum()),
        "mi_threshold": mi_threshold,
        "fallback_used": False,
        "max_features": max_features,
        "selected": [{"feature_index": int(pool[i]), "name": feature_names[pool[i]],
                      "mutual_information": float(mi[i])} for i in selected_order],
    }
    return np.asarray(chosen, dtype=int), record
