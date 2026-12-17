"""Fit the alignment critic on synthetic two-voxel shifts in CryoET008."""

from itertools import product

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .review import (
    AXES,
    BLOCK_SIZE,
    boundary_alignment,
    load_inputs,
    rank_candidates,
    write_csv,
)


def fit_alignment(image, masks):
    unique_masks, groups, agreement = rank_candidates(masks)
    selected_index = groups[int(agreement.argmax())]
    selected = unique_masks[selected_index]
    disputed = np.zeros(selected.shape, dtype=bool)
    for candidate in unique_masks:
        disputed |= candidate != selected

    shift = 2
    block_deltas = []
    starts = [range(0, length, BLOCK_SIZE) for length in selected.shape]
    for corner in product(*starts):
        stops = tuple(min(start + BLOCK_SIZE, length) for start, length in zip(corner, selected.shape))
        if any(start < shift or stop + shift > length
               for start, stop, length in zip(corner, stops, selected.shape)):
            continue
        region = tuple(slice(start, stop) for start, stop in zip(corner, stops))
        if not disputed[region].any():
            continue
        image_block = image[region]
        original = boundary_alignment(image_block, selected[region])
        deltas = []
        for axis in range(3):
            for offset in (-shift, shift):
                shifted_region = list(region)
                shifted_region[axis] = slice(corner[axis] - offset, stops[axis] - offset)
                shifted = boundary_alignment(image_block, selected[tuple(shifted_region)])
                delta = original - shifted
                if np.isfinite(delta).all():
                    deltas.append(delta)
        if deltas:
            block_deltas.append(deltas)

    if not block_deltas:
        raise ValueError("No usable alignment comparisons were found in disputed interior blocks.")

    delta = np.concatenate(block_deltas)
    weights = np.concatenate([np.full(len(block), 1 / len(block)) for block in block_deltas])
    weights /= weights.mean()
    pairs = np.vstack([delta, -delta])
    targets = np.r_[np.ones(len(delta)), np.zeros(len(delta))]
    scaler = StandardScaler(with_mean=False)
    scaled = scaler.fit_transform(pairs)
    model = LogisticRegression(fit_intercept=False).fit(
        scaled, targets, sample_weight=np.tile(weights, 2)
    )
    return model.coef_[0] / scaler.scale_, len(delta), len(block_deltas)


def train(roi, image_path, mask_dir, output):
    image, _, masks = load_inputs(roi, image_path, mask_dir)
    coefficients, comparisons, blocks = fit_alignment(image, masks)
    output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(output, ["", "Weight"], zip((f"Alignment {axis}" for axis in AXES), coefficients))
    print(f"Fitted on {comparisons} usable comparisons from {blocks} blocks.")
    print(f"Saved weights to {output.resolve()}")
