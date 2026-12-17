"""Recreate the 3D and FIB-SEM challenge ranking exports."""

from collections import defaultdict
from itertools import combinations

import numpy as np
import pandas as pd
from tifffile import imread

from .baselines import agreement_scores, pairwise_dice


CRYOET_PATH = 'data/vesicles/CryoET_Synaptic_Vesicle'
PLACENTA_PATH = 'data/placenta/Hackathon'
LAMELLA_PATH = 'data/lamella'
CLASSES = (1, 2, 3, 4)


def packed_agreement(paths, deduplicate):
    """Use packed bits so placenta masks need not all be held as full arrays."""
    representatives, counts, groups = [], [], []
    shape = None
    for path in paths:
        foreground = imread(path) == 1
        if shape is None:
            shape = foreground.shape
        if foreground.shape != shape:
            raise ValueError(f'{path} has shape {foreground.shape}; expected {shape}.')
        packed = np.packbits(foreground, axis=None)
        group = len(representatives)
        if deduplicate:
            group = next(
                (i for i, previous in enumerate(representatives) if np.array_equal(packed, previous)),
                group,
            )
        if group == len(representatives):
            representatives.append(packed)
            counts.append(np.count_nonzero(foreground))
        groups.append(group)

    n = len(representatives)
    if n == 1:
        return np.ones(len(paths))
    totals = np.zeros(n)
    for i, j in combinations(range(n), 2):
        denominator = counts[i] + counts[j]
        dice = 1.0
        if denominator:
            overlap = representatives[i] & representatives[j]
            dice = 2 * np.bitwise_count(overlap).sum(dtype=np.uint64) / denominator
        totals[i] += dice
        totals[j] += dice
    return (totals / (n - 1))[groups]


def rank_3d(root):
    datasets = (
        ('CryoET', CRYOET_PATH, 47, 8, True),
        ('Placenta CT', PLACENTA_PATH, 20, 10, False),
    )
    filenames = []
    for dataset, directory, expected_rois, masks_per_roi, deduplicate in datasets:
        by_roi = defaultdict(list)
        for path in sorted((root / directory / 'segmentations').glob('*_pred_*.tif*')):
            by_roi[path.stem.rsplit('_pred_', 1)[0]].append(path)
        if len(by_roi) != expected_rois:
            raise ValueError(f'{dataset}: expected {expected_rois} ROIs, found {len(by_roi)} in {root / directory}.')
        for number, (roi, paths) in enumerate(sorted(by_roi.items()), start=1):
            if len(paths) != masks_per_roi:
                raise ValueError(f'{roi}: expected {masks_per_roi} masks, found {len(paths)}.')
            scores = packed_agreement(paths, deduplicate)
            ranked = sorted(zip(scores, paths), key=lambda item: (-item[0], item[1].name))
            filenames.extend(path.name for _, path in ranked)
            if number % 5 == 0 or number == expected_rois:
                print(f'{dataset}: ranked {number}/{expected_rois} volumes')
    if len(set(filenames)) != len(filenames):
        raise ValueError('The ranking contains duplicate filenames.')
    return pd.DataFrame({'file': filenames})


def rank_2d(data_dir):
    labels = pd.read_csv(data_dir / 'labels.csv')
    if (labels['image_id'].nunique() != 169 or not labels.groupby('image_id').size().eq(4).all()
            or labels.duplicated(['image_id', 'slot']).any()):
        raise ValueError('Expected four distinct candidate slots for each of the 169 FIB-SEM images.')
    rows = []
    for _, candidates in labels.groupby('image_id', sort=True):
        candidates = candidates.sort_values('slot')
        masks = [imread(data_dir / path) for path in candidates['label']]
        scores, _ = agreement_scores(pairwise_dice(masks, classes=CLASSES))
        ranked = (
            candidates[['image_id', 'slot', 'label']]
            .rename(columns={'label': 'file'})
            .assign(mean_dice_agreement=scores)
            .sort_values(['mean_dice_agreement', 'slot'], ascending=[False, True])
            .assign(rank=range(1, len(candidates) + 1))
        )
        rows.append(ranked)
    return pd.concat(rows, ignore_index=True)
