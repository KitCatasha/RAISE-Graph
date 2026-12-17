import numpy as np

# dice bw two masks
def dice_score(a, b, classes=(1,)):
    scores = []

    for c in classes:
        a_c = a == c
        b_c = b == c

        total = np.count_nonzero(a_c) + np.count_nonzero(b_c)

        if total > 0:
            intersection = np.count_nonzero(a_c & b_c)
            scores.append(2 * intersection / total)

    return np.mean(scores) if scores else 1.0

# similarity matrix
def pairwise_dice(masks, classes=(1,)):
    n = len(masks)
    matrix = np.full((n, n), np.nan)

    for i in range(n):
        for j in range(i + 1, n):
            score = dice_score(masks[i], masks[j], classes)
            matrix[i, j] = matrix[j, i] = score

    return matrix

# mean and median agreement scores
def agreement_scores(matrix):
    return np.nanmean(matrix, axis=1), np.nanmedian(matrix, axis=1)