"""Validate CryoET queues and audit the ranking on annotated 3D volumes."""

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from tifffile import imread

from .baselines import dice_score
from .rankings import CRYOET_PATH, PLACENTA_PATH
from .review import equal_weights, score_review_blocks, volume_image


EVALUATION_ROIS = ("CryoET020", "CryoET024", "CryoET030", "CryoET042")
BUDGETS = (0.5, 1.0, 2.0, 5.0)
METHODS = ("Disagreement", "Equal-weight priority", "Learned priority")
COLORS = ("#52637A", "#007A70", "#8853A1")


def build_triage(batch_dir):
    """Rank volumes by their fraction of voxels with candidate disagreement."""
    from tifffile import TiffFile

    index = pd.read_csv(batch_dir / "batch_index.csv")
    rows = []
    for row in index.itertuples(index=False):
        roi_dir = batch_dir / row.roi
        candidates = pd.read_csv(roi_dir / "candidate_ranking.csv")
        blocks = pd.read_csv(roi_dir / "review_blocks.csv")
        if candidates.empty or candidates.iloc[0]["file"] != row.selected_mask:
            raise ValueError(f"{row.roi}: candidate ranking disagrees with the batch index.")

        with TiffFile(roi_dir / "review_priority.tif") as tif:
            volume_size = int(np.prod(tif.series[0].shape))

        scores = candidates["mean_dice_agreement"].to_numpy()
        gap = float(scores[0] - scores[1]) if scores.size > 1 else np.nan
        rows.append({
            "roi": row.roi,
            "selected_mask": row.selected_mask,
            "candidate_count": len(candidates),
            "review_blocks": len(blocks),
            "disputed_voxels": int(blocks["disputed_voxels"].sum()),
            "disputed_fraction": blocks["disputed_voxels"].sum() / volume_size,
            "peak_learned_block_priority": blocks["review_priority"].max() if len(blocks) else 0.0,
            "top_two_agreement_gap": gap,
            "near_tie_gap_below_0_005": gap < 0.005,
        })

    triage = pd.DataFrame(rows).sort_values(
        ["disputed_fraction", "peak_learned_block_priority", "roi"],
        ascending=[False, False, True],
    )
    triage.insert(0, "review_order", range(1, len(triage) + 1))
    return triage


def evaluate_export(ranking, dataset_name, dataset_dir, expected_references):
    """Compare the exported candidate order with each available reference mask."""
    rows = []
    references = sorted((dataset_dir / "sample_groundtruth").glob("*_gt.tif*"))
    if len(references) != expected_references:
        raise ValueError(f"{dataset_name}: expected {expected_references} reference masks, found {len(references)}.")
    for path in references:
        roi = path.stem.removesuffix("_gt")
        filenames = ranking.loc[ranking["file"].str.startswith(f"{roi}_pred_"), "file"]
        if filenames.empty:
            raise ValueError(f"{roi}: no matching candidate filenames in the export.")
        reference = imread(path)
        dice = np.asarray([
            dice_score(imread(dataset_dir / "segmentations" / filename), reference)
            for filename in filenames
        ])
        rho = (
            spearmanr(-np.arange(len(dice)), dice).statistic
            if len(dice) > 1 and np.ptp(dice) > 0 else np.nan
        )
        rows.append({
            "dataset": dataset_name,
            "roi": roi,
            "candidates": len(dice),
            "selected_mask": filenames.iloc[0],
            "export_order_spearman": rho,
            "selected_dice": dice[0],
            "best_available_dice": dice.max(),
            "dice_regret": dice.max() - dice[0],
        })
    return rows


def capture_at_budget(queue, errors):
    """Apply Notebook 10's pooled ties and proportional partial-block estimate."""
    total_errors = np.count_nonzero(errors)
    if not total_errors:
        return [np.nan] * len(BUDGETS), np.nan

    groups = {}
    for block in queue:
        z, y, x, z_end, y_end, x_end, voxels = block[:7]
        error_count = np.count_nonzero(errors[z:z_end, y:y_end, x:x_end])
        size, count = groups.get(block[-1], (0, 0))
        groups[block[-1]] = size + voxels, count + error_count

    queued_voxels = sum(size for size, _ in groups.values())
    queued_errors = sum(count for _, count in groups.values())
    if queued_voxels < errors.size:
        groups[0.0] = errors.size - queued_voxels, total_errors - queued_errors
    sizes, counts = np.asarray([groups[key] for key in sorted(groups, reverse=True)]).T
    starts = np.cumsum(sizes) - sizes
    capture = []
    for budget in BUDGETS:
        reviewed = np.clip(round(errors.size * budget / 100) - starts, 0, sizes)
        capture.append(100 * np.sum(counts * reviewed / sizes) / total_errors)
    return capture, 100 * queued_errors / total_errors


def evaluate_review(batch_dir, cryo_dir, learned):
    """Score the same four reserved volumes and collect one illustrative slice each."""
    equal = equal_weights(learned)
    rows, slices = [], {}
    for roi in EVALUATION_ROIS:
        roi_dir = batch_dir / roi
        ranking = pd.read_csv(roi_dir / "candidate_ranking.csv")
        filenames = ranking["file"].tolist()
        masks = []
        for filename in filenames:
            mask = imread(cryo_dir / "segmentations" / filename) > 0
            if all(not np.array_equal(mask, previous) for previous in masks):
                masks.append(mask)
        selected, *opponents = masks
        reference_paths = list((cryo_dir / "sample_groundtruth").glob(f"{roi}_gt.tif*"))
        if len(reference_paths) != 1:
            raise ValueError(f"{roi}: expected one reference TIFF.")
        image = imread(volume_image(cryo_dir / "image", roi)).astype(np.float32, copy=False)
        errors = selected != (imread(reference_paths[0]) > 0)
        disputed = np.zeros_like(selected)
        for opponent in opponents:
            disputed |= selected != opponent
        error_count = np.count_nonzero(errors)
        disputed_error_share = (
            100 * np.count_nonzero(errors & disputed) / error_count if error_count else np.nan
        )

        for label, weights in zip(METHODS, (np.zeros_like(learned), equal, learned)):
            priority, queue = score_review_blocks(image, selected, opponents, weights)
            capture, queue_error_share = capture_at_budget(queue, errors)
            for budget, captured in zip(BUDGETS, capture):
                rows.append({
                    "roi": roi, "method": label, "budget_pct": budget,
                    "errors_captured_pct": captured, "reference_errors": error_count,
                    "random_expected_pct": 100 * round(errors.size * budget / 100) / errors.size,
                    "errors_in_disputed_voxels_pct": disputed_error_share,
                    "errors_in_queued_blocks_pct": queue_error_share,
                })
            if label == "Equal-weight priority" and queue:
                z, y, x, z_end, y_end, x_end = queue[0][:6]
                z += int(errors[z:z_end, y:y_end, x:x_end].sum(axis=(1, 2)).argmax())
                slices[roi] = (
                    image[z].copy(), priority[z].copy(), errors[z].copy(), z,
                    (x, y, x_end, y_end),
                )
        print(f"Evaluated {roi} on the three review scores.")
    return pd.DataFrame(rows), slices


def plot_review(output, review, slices):
    """Show one reference-annotated example and the results for every evaluated volume."""
    at_one = review.loc[review["budget_pct"].eq(1)].pivot(
        index="roi", columns="method", values="errors_captured_pct"
    )
    baseline = at_one["Disagreement"].dropna()
    with_slices = baseline.loc[baseline.index.intersection(list(slices))]
    if with_slices.empty:
        raise ValueError("No reference-annotated review slice is available.")
    roi = (with_slices - baseline.mean()).abs().idxmin()
    image, priority, errors, z, (x, y, x_end, y_end) = slices[roi]
    fig = plt.figure(figsize=(12, 9.2), facecolor="#F4F7FA")
    grid = fig.add_gridspec(2, 2, hspace=0.36, wspace=0.26, left=0.11, right=0.94,
                           top=0.85, bottom=0.13)
    axes = [fig.add_subplot(grid[i, j]) for i in range(2) for j in range(2)]
    fig.text(0.10, 0.95, "RAISE-Graph", fontsize=24, weight="bold", color="#122A3B")
    fig.text(0.10, 0.909, "Reference-free review priorities and their validation",
             fontsize=13, color="#52637A")

    low, high = np.percentile(image, [2, 98])
    for ax in axes[:2]:
        ax.imshow(image, cmap="gray", vmin=low, vmax=high, interpolation="none")
        ax.set_axis_off()
    overlay = axes[0].imshow(np.ma.masked_equal(priority, 0), cmap="viridis", alpha=0.62,
                            interpolation="none", vmin=0)
    scale_ax = axes[0].inset_axes([1.025, 0.1, 0.045, 0.8])
    scale = fig.colorbar(overlay, cax=scale_ax)
    scale.ax.tick_params(labelsize=8)
    scale.set_label("Block score", fontsize=8)
    padding = 40
    for ax in axes[:2]:
        ax.add_patch(Rectangle((x - 0.5, y - 0.5), x_end - x, y_end - y,
                               fill=False, edgecolor="#FFFFFF", linewidth=1.1, linestyle="--"))
        ax.set_xlim(max(x - padding, 0) - 0.5, min(x_end + padding, image.shape[1]) - 0.5)
        ax.set_ylim(min(y_end + padding, image.shape[0]) - 0.5, max(y - padding, 0) - 0.5)
    axes[0].set_title(f"Equal-weight priority · {roi}, z={z}", loc="left")
    if errors.any():
        axes[1].contour(errors, levels=[0.5], colors=["#FF805D"], linewidths=0.8)
    axes[1].set_title("Reference errors on the same slice", loc="left")

    curve = review.groupby(["method", "budget_pct"])["errors_captured_pct"].mean()
    for method, color, marker in zip(METHODS, COLORS, ("o", "s", "^")):
        line = curve.loc[method]
        axes[2].plot(line.index, line, color=color, marker=marker, lw=2, label=method)
    axes[2].plot(BUDGETS, BUDGETS, "--", color="#8F9AA7", label="Random expectation")
    axes[2].set(title="Mean across the four evaluated tomograms", xlabel="Volume reviewed (%)",
                ylabel="Reference errors captured (%)", xticks=BUDGETS, ylim=(0, None))
    axes[2].legend(frameon=False, loc="upper left", fontsize=8)

    y = np.arange(len(at_one))
    for offset, method, color in zip((-0.2, 0, 0.2), METHODS, COLORS):
        axes[3].barh(y + offset, at_one[method], height=0.19, color=color)
    axes[3].set(title="Each tomogram at the 1% budget", xlabel="Reference errors captured (%)",
                yticks=y, yticklabels=at_one.index)
    axes[3].invert_yaxis()
    for ax in axes[2:]:
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(lw=0.6, alpha=0.3)
        ax.title.set_color("#122A3B")
    fig.text(0.10, 0.059, "Example volume chosen by proximity to mean disagreement capture at 1%. "
             "The dashed box marks the highest-priority block.\n"
             "Within that block, the illustrated slice has the most reference errors.",
             color="#52637A", fontsize=8.5)
    fig.savefig(output / "cryoet_heldout_review.png", dpi=210, facecolor=fig.get_facecolor())
    fig.savefig(output / "cryoet_heldout_review.pdf", facecolor=fig.get_facecolor())
    plt.close(fig)


def evaluate(root, batch_dir, output, ranking_path, learned=None):
    """Write triage from a batch and evaluate references when weights are supplied."""
    output.mkdir(parents=True, exist_ok=True)
    triage = build_triage(batch_dir)
    triage.to_csv(output / "cryoet_volume_triage.csv", index=False)
    print(f"Triage: {len(triage)} tomograms; {triage['near_tie_gap_below_0_005'].sum()} near ties.")
    if learned is None:
        return
    cryo_dir = root / CRYOET_PATH
    placenta_dir = root / PLACENTA_PATH
    ranking = pd.read_csv(ranking_path)
    quality = pd.DataFrame(
        evaluate_export(ranking, "CryoET", cryo_dir, expected_references=5)
        + evaluate_export(ranking, "Placenta CT", placenta_dir, expected_references=2)
    )
    quality.to_csv(output / "reference_volume_ranking_quality.csv", index=False)
    print(f"Compared the exported rankings with {len(quality)} references.")

    review, slices = evaluate_review(batch_dir, cryo_dir, learned)
    review.to_csv(output / "cryoet_review_per_volume.csv", index=False)
    summary = review.groupby(["budget_pct", "method"])["errors_captured_pct"].mean().unstack()
    summary = summary.reindex(columns=METHODS)
    summary.to_csv(output / "cryoet_review_budget_summary.csv")
    plot_review(output, review, slices)
    print(summary.round(2).to_string())
    print(f"Saved evidence and figure in {output}")
