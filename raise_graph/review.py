"""Run RAISE-Graph review on one binary-mask CryoET ROI without a reference mask."""

import csv
from itertools import combinations, product

import numpy as np
from scipy.special import expit


AXES = ("z", "y", "x")
BLOCK_SIZE = 32


def load_weights(path):
    """Read the three frozen weights saved by Notebook 09."""
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.reader(file)
        next(reader, None)
        table = dict(reader)

    expected = [f"Alignment {axis}" for axis in AXES]
    if set(table) != set(expected):
        raise ValueError(f"{path.name} must contain Alignment z, y, and x.")
    weights = np.array([float(table[name]) for name in expected])
    if not np.isfinite(weights).all():
        raise ValueError("The alignment weights must be finite.")
    return weights


def rank_candidates(masks):
    """Return one score per original mask, including copies of distinct masks."""
    unique_masks = []
    groups = []
    for mask in masks:
        for index, previous in enumerate(unique_masks):
            if np.array_equal(mask, previous):
                groups.append(index)
                break
        else:
            groups.append(len(unique_masks))
            unique_masks.append(mask)

    if len(unique_masks) == 1:
        return unique_masks, groups, np.ones(len(groups))

    foreground_sizes = [np.count_nonzero(mask) for mask in unique_masks]
    similarity_totals = np.zeros(len(unique_masks))
    for a, b in combinations(range(len(unique_masks)), 2):
        denominator = foreground_sizes[a] + foreground_sizes[b]
        overlap = np.count_nonzero(unique_masks[a] & unique_masks[b])
        dice = 2 * overlap / denominator if denominator else 1.0
        similarity_totals[a] += dice
        similarity_totals[b] += dice
    mean_agreement = similarity_totals / (len(unique_masks) - 1)
    return unique_masks, groups, mean_agreement[groups]


def boundary_alignment(image, foreground):
    """Measure boundary contrast relative to the block average along each axis."""
    scores = []
    for axis in range(3):
        gradients = np.abs(np.diff(image, axis=axis))
        boundary = np.diff(foreground, axis=axis)
        typical = gradients.mean() if gradients.size else 0.0
        score = gradients[boundary].mean() / typical if boundary.any() and typical > 0 else np.nan
        scores.append(score)
    return np.array(scores)


def score_review_blocks(image, selected, opponents, weights):
    """Score each block using the frozen review scoring rule."""
    disagreement = np.zeros(selected.shape, dtype=np.uint16)
    for mask in opponents:
        disagreement += mask != selected

    priority = np.zeros(selected.shape, dtype=np.float32)
    queue = []
    starts = [range(0, length, BLOCK_SIZE) for length in selected.shape]
    for corner in product(*starts):
        ends = tuple(min(start + BLOCK_SIZE, length) for start, length in zip(corner, selected.shape))
        region = tuple(slice(start, stop) for start, stop in zip(corner, ends))
        votes = disagreement[region]
        disputed_voxels = np.count_nonzero(votes)
        if disputed_voxels == 0:
            continue

        disagreement_score = float(votes.mean())
        selected_block = selected[region]
        image_block = image[region]
        selected_features = boundary_alignment(image_block, selected_block)
        boosts = []
        if np.isfinite(selected_features).all():
            for candidate in opponents:
                candidate_block = candidate[region]
                if np.array_equal(candidate_block, selected_block):
                    continue
                delta = boundary_alignment(image_block, candidate_block) - selected_features
                if np.isfinite(delta).all():
                    preference = expit(delta @ weights)
                    boosts.append(max(0.0, 2 * preference - 1.0))

        boost = float(np.mean(boosts)) if boosts else 0.0
        score = disagreement_score * (1.0 + boost)
        priority[region] = score
        queue.append((
            *corner, *ends, votes.size, disputed_voxels, len(boosts),
            disagreement_score, boost, score,
        ))

    queue.sort(key=lambda row: -row[-1])
    return priority, queue


def write_csv(path, header, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)


def load_inputs(roi, image_path, mask_dir):
    """Load a tomogram and its candidate masks in filename order."""
    from tifffile import imread

    mask_paths = sorted(
        path for path in mask_dir.glob(f"{roi}_pred_*.tif*")
        if path.is_file() and path.suffix.lower() in (".tif", ".tiff")
    )
    if not mask_paths:
        raise ValueError(f"No candidate TIFFs matching {roi}_pred_* were found in {mask_dir}.")

    image = imread(image_path).astype(np.float32, copy=False)
    if image.ndim != 3 or not np.isfinite(image).all():
        raise ValueError("The tomogram must be a finite three-dimensional ZYX array.")

    masks = []
    for path in mask_paths:
        candidate = imread(path)
        if candidate.shape != image.shape:
            raise ValueError(f"{path.name} has shape {candidate.shape}, expected {image.shape}.")
        if candidate.dtype.kind not in "bui" or candidate.min() < 0 or candidate.max() > 1:
            raise ValueError(f"{path.name} must be a binary mask with values 0 and 1.")
        masks.append(candidate.astype(bool, copy=False))

    return image, mask_paths, masks


def run(roi, image_path, mask_dir, weights, output_dir):
    """Rank the supplied candidates and export the selected mask name and review outputs."""
    from tifffile import imwrite

    image, mask_paths, masks = load_inputs(roi, image_path, mask_dir)
    unique_masks, groups, scores = rank_candidates(masks)
    ordered = sorted(range(len(mask_paths)), key=lambda index: (-scores[index], mask_paths[index].name))
    selected_index = ordered[0]
    selected_group = groups[selected_index]
    selected = unique_masks[selected_group]
    opponents = [mask for i, mask in enumerate(unique_masks) if i != selected_group]
    priority, queue = score_review_blocks(image, selected, opponents, weights)

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "selected_mask.txt").write_text(mask_paths[selected_index].name + "\n", encoding="utf-8")
    write_csv(
        output_dir / "candidate_ranking.csv",
        ["rank", "file", "mean_dice_agreement"],
        ((rank, mask_paths[index].name, scores[index]) for rank, index in enumerate(ordered, start=1)),
    )
    write_csv(
        output_dir / "review_blocks.csv",
        [
            "z_start", "y_start", "x_start", "z_stop_exclusive", "y_stop_exclusive",
            "x_stop_exclusive", "voxels", "disputed_voxels", "usable_comparisons",
            "mean_opposing_candidates", "critic_boost", "review_priority",
        ],
        queue,
    )
    imwrite(
        output_dir / "review_priority.tif", priority, photometric="minisblack",
        metadata={"axes": "ZYX"}, compression="zlib",
    )
    print(f"Selected mask: {mask_paths[selected_index].name}")
    print(f"Distinct candidates: {len(unique_masks)} of {len(mask_paths)}")
    print(f"Review blocks: {len(queue)}")
    return mask_paths[selected_index].name, len(mask_paths), len(queue)


def volume_image(image_dir, roi):
    images = sorted(p for p in image_dir.glob(f"{roi}.*") if p.suffix.lower() in {".tif", ".tiff"})
    if len(images) != 1:
        raise ValueError(f"Expected one image for {roi} in {image_dir}, found {len(images)}.")
    return images[0]


def equal_weights(learned):
    """Use equal positive axis weights with the same norm as the fitted vector."""
    return np.full_like(learned, np.linalg.norm(learned) / np.sqrt(learned.size))
