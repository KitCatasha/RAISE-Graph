"""Reproduce the FIB-SEM benchmark on the 100/69 image development/evaluation split."""

from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from tifffile import imread

from .agreement import redundancy_aware_agreement
from .baselines import agreement_scores, dice_score, pairwise_dice
from .conflict_features import combine_scores, conflict_score
from .rankings import CLASSES


TIE_TOLERANCE = 1e-12


def class_one_boundaries(masks):
    return [[np.diff(mask == 1, axis=axis) for axis in range(mask.ndim)] for mask in masks]


def edge_contrast(gradients, a, b):
    edges_a = np.concatenate([g[ea & ~eb] for g, ea, eb in zip(gradients, a, b)])
    edges_b = np.concatenate([g[eb & ~ea] for g, ea, eb in zip(gradients, a, b)])
    if not edges_a.size or not edges_b.size:
        return 0.0
    mean_a, mean_b = edges_a.mean(), edges_b.mean()
    return float((mean_a - mean_b) / max(mean_a + mean_b, 1e-12))


def collect_scores(data_dir):
    labels = pd.read_csv(data_dir / 'labels.csv')
    key = pd.read_csv(data_dir / 'key.csv').set_index('image_id', verify_integrity=True)
    frames, pairs = [], []
    for image_id, group in labels.groupby('image_id', sort=True):
        group = group.sort_values('slot')
        slots = group['slot'].tolist()
        if len(slots) != 4 or len(set(slots)) != 4:
            raise ValueError(f'{image_id} does not have four distinct slots.')
        image_path = group['image'].iloc[0]
        batch = int(image_path.split('/batch_', 1)[1].split('/', 1)[0])
        if not 1 <= batch <= 7:
            raise ValueError(f'{image_id} has an unexpected batch number: {batch}.')
        image = imread(data_dir / image_path)
        masks = [imread(data_dir / path) for path in group['label']]
        matrix = pairwise_dice(masks, classes=CLASSES)
        mean_dice, _ = agreement_scores(matrix)
        proofread, = (i for i, slot in enumerate(slots) if key.loc[image_id, slot] == 'proofread')
        reference_dice = np.array([dice_score(mask, masks[proofread], CLASSES) for mask in masks])
        frame = pd.DataFrame({
            'image_id': image_id, 'slot': slots, 'batch': batch, 'Mean Dice': mean_dice,
            'reference_dice': reference_dice, 'proofread': np.arange(len(slots)) == proofread,
        })
        if batch >= 5:
            agreement, groups = redundancy_aware_agreement(matrix)
            frame['RAISE rank'] = combine_scores(agreement, conflict_score(image, masks, groups), groups)
        frames.append(frame)

        image_float = image.astype(np.float32, copy=False)
        gradients = [np.abs(np.diff(image_float, axis=axis)) for axis in range(image.ndim)]
        boundaries = class_one_boundaries(masks)
        for a, b in combinations(range(len(slots)), 2):
            pairs.append((image_id, slots[a], slots[b], batch, mean_dice[a] - mean_dice[b],
                          edge_contrast(gradients, boundaries[a], boundaries[b]),
                          reference_dice[a] - reference_dice[b]))
    candidates = pd.concat(frames, ignore_index=True)
    counts = candidates.groupby(candidates['batch'].ge(5))['image_id'].nunique().to_dict()
    if counts != {False: 100, True: 69}:
        raise ValueError(f'Expected 100 development and 69 evaluation images, got {counts}.')
    comparisons = pd.DataFrame(pairs, columns=['image_id', 'slot_a', 'slot_b', 'batch',
                                              'agreement_gap', 'edge_gap', 'reference_gap'])
    return candidates, comparisons


def predict_win_scores(comparisons):
    features = ['agreement_gap', 'edge_gap']
    train = comparisons.loc[comparisons['batch'].lt(5) & comparisons['reference_gap'].abs().gt(TIE_TOLERANCE)]
    test = comparisons.loc[comparisons['batch'].ge(5)]
    scaler = StandardScaler(with_mean=False)
    x = scaler.fit_transform(train[features])
    y = train['reference_gap'].gt(0).to_numpy()
    model = LogisticRegression(fit_intercept=False).fit(np.vstack([x, -x]), np.r_[y, ~y])
    p = model.predict_proba(scaler.transform(test[features]))[:, 1]
    wins_a = test[['image_id', 'slot_a']].rename(columns={'slot_a': 'slot'})
    wins_b = test[['image_id', 'slot_b']].rename(columns={'slot_b': 'slot'})
    return pd.concat([
        wins_a.assign(**{'Learned ranker': p}),
        wins_b.assign(**{'Learned ranker': 1 - p}),
    ]).groupby(['image_id', 'slot'], as_index=False)['Learned ranker'].mean()


def evaluate_fib_sem(data_dir, output):
    candidates, comparisons = collect_scores(data_dir)
    reserved = candidates.loc[candidates['batch'].ge(5)].merge(
        predict_win_scores(comparisons), on=['image_id', 'slot'], validate='one_to_one',
    ).assign(Random=0.0)
    rows = []
    for image_id, group in reserved.groupby('image_id'):
        best_dice = group['reference_dice'].max()
        for method in ('Random', 'Mean Dice', 'RAISE rank', 'Learned ranker'):
            tied = np.isclose(group[method], group[method].max(), rtol=0, atol=TIE_TOLERANCE)
            selected = group.loc[tied]
            rows.append((image_id, method, selected['proofread'].mean(),
                         best_dice - selected['reference_dice'].mean()))
    per_image = pd.DataFrame(rows, columns=['image_id', 'method', 'proofread_top1', 'dice_regret'])
    summary = per_image.groupby('method')[['proofread_top1', 'dice_regret']].mean()
    regret = per_image.pivot(index='image_id', columns='method', values='dice_regret')
    gains = (regret['Mean Dice'] - regret['RAISE rank']).to_numpy()
    rng = np.random.default_rng(42)
    bootstrap = rng.choice(gains, (10_000, len(gains)), replace=True).mean(axis=1)
    interval = np.percentile(bootstrap, [2.5, 97.5])
    output.mkdir(parents=True, exist_ok=True)
    per_image.to_csv(output / 'fib_sem_per_image.csv', index=False)
    summary.to_csv(output / 'fib_sem_summary.csv')
    pd.DataFrame([{'mean_regret_gain': gains.mean(), 'ci_low': interval[0], 'ci_high': interval[1]}]).to_csv(
        output / 'fib_sem_raise_bootstrap.csv', index=False,
    )
    print(summary.round(4).to_string())
    print(f'RAISE-rank regret gain: {gains.mean():.4f}, 95% bootstrap interval [{interval[0]:.4f}, {interval[1]:.4f}]')
