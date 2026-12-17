import numpy as np
from scipy.stats import rankdata


def conflict_score(image, masks, groups,
                   bins=64, sample_size=1_000_000):

    _, representatives, inverse = np.unique(
        groups, return_index=True, return_inverse=True
    )

    rng = np.random.default_rng(42)

    indices = rng.choice(
        image.size,
        size=min(sample_size, image.size),
        replace=False
    )

    intensities = image.ravel()[indices]

    votes = np.stack([
        masks[i].ravel()[indices]
        for i in representatives
    ])

    # Unanimous and disagreement regions
    agreed = np.all(votes == votes[0], axis=0)

    edges = np.linspace(
        intensities.min(), intensities.max(), bins + 1
    )

    intensity_bins = np.searchsorted(
        edges[1:-1], intensities
    )

    likelihood = np.zeros(
        (int(votes.max()) + 1, bins)
    )

    supported = []

    # Estimate class intensity distributions
    for c in np.unique(votes):
        anchors = agreed & (votes[0] == c)

        if anchors.sum() < 32:
            continue

        hist = np.bincount(
            intensity_bins[anchors], minlength=bins
        )

        likelihood[c] = (
            0.99 * hist / hist.sum() + 0.01 / bins
        )

        supported.append(c)

    conflict = (
        ~agreed
        & np.isin(votes, supported).all(axis=0)
    )

    if not conflict.any():
        return np.full(len(masks), 0.5)

    # Equal class priors
    likelihood /= likelihood.sum(axis=0, keepdims=True)

    scores = likelihood[
        votes[:, conflict],
        intensity_bins[conflict]
    ].mean(axis=1)

    return scores[inverse]


def combine_scores(agreement, image_scores, groups):

    _, representatives, inverse = np.unique(
        groups, return_index=True, return_inverse=True
    )

    n = len(representatives)

    if n == 1:
        return np.full(len(groups), 0.5)

    agreement_rank = (
        rankdata(agreement[representatives]) - 1
    ) / (n - 1)

    image_rank = (
        rankdata(image_scores[representatives]) - 1
    ) / (n - 1)

    combined = 0.5 * agreement_rank + 0.5 * image_rank

    return combined[inverse]