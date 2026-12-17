import numpy as np


def redundancy_aware_agreement(matrix):
    n = len(matrix)

    groups = []
    representatives = []

    for i in range(n):
        for g, j in enumerate(representatives):
            if matrix[i, j] == 1.0:
                groups.append(g)
                break
        else:
            groups.append(len(representatives))
            representatives.append(i)

    groups = np.array(groups)

    unique_matrix = matrix[
        np.ix_(representatives, representatives)
    ]

    if len(representatives) == 1:
        scores = np.ones(1)
    else:
        scores = np.nanmean(unique_matrix, axis=1)

    return scores[groups], groups