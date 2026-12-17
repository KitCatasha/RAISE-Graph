# RAISE-Graph

**Reference-free segmentation ranking and 3D review**  
Natasha Machate · Machine Learning for Microscopy Hackathon 3 · Challenge 1.8

When several segmentation masks are available, RAISE-Graph ranks them by how closely they agree. For CryoET, it also turns disagreements into a queue of 3D blocks to inspect. The equal-weight and learned variants use image gradients to refine that queue.

[Start with the notebook](RAISE_Graph.ipynb) · [Read the two-page summary](submission/project_summary.pdf) · [Browse the saved results](results/)

## What the evaluation found

Reviewing **1% of the volume** captured an average of **24.04%** of reference errors with disagreement, **26.88%** with equal-weight alignment, and **24.62%** with learned alignment. The average covers four CryoET volumes reserved from weight fitting. Uniform random voxel review captures 1% in expectation. The equal-weight comparison was exploratory, and capture varied across volumes.

![CryoET030 priority map and reference errors, with capture curves for the four evaluation volumes.](results/cryoet_heldout_review.png)

| Dataset | Coverage | Saved output |
|---|---:|---|
| CryoET | 47 tomograms, 376 masks | [3D mask ranking](results/rankings_3d.csv) · [Tomogram triage](results/cryoet_volume_triage.csv) |
| Placenta CT | 20 volumes, 200 masks | [3D mask ranking](results/rankings_3d.csv) |
| FIB-SEM | 169 images, 676 masks | [2D mask ranking](results/rankings_2d_lamella.csv) |

The triage table orders tomograms by disputed voxel fraction and flags the 24 cases where the top-two agreement scores differ by less than 0.005. For the evaluation behind the figure, see the [budget summary](results/cryoet_review_budget_summary.csv), [per-volume results](results/cryoet_review_per_volume.csv), and [seven-reference ranking audit](results/reference_volume_ranking_quality.csv).

On 69 FIB-SEM evaluation images, mean Dice had 0.0143 regret and the RAISE-rank heuristic had 0.0102. The paired bootstrap interval included zero. See the [per-image FIB-SEM scores](results/fib_sem_recorded_per_image.csv).

## Run the notebook

From this folder, install the pinned dependencies in a Python environment. The versions work with Python 3.12 and have Windows wheels for Python 3.14. Install JupyterLab to run the notebook locally.

```powershell
python -m pip install -r requirements.txt
python -m pip install jupyterlab
python -m jupyterlab
```

Open `RAISE_Graph.ipynb`. It reads the saved results without downloading the microscopy data. Its final section can run the CryoET001 example once the dataset is in place.

## Reproduce the results

Download the datasets for the workflows you plan to run. The paths below are relative to the repository root.

| Dataset | Extract to |
|---|---|
| [CryoET synaptic vesicles](https://doi.org/10.5281/zenodo.24830753) | `data/vesicles/CryoET_Synaptic_Vesicle/` |
| [Placenta CT](https://doi.org/10.5281/zenodo.24831145) | `data/placenta/Hackathon/` |
| [FIB-SEM lamella](https://doi.org/10.5281/zenodo.24786597) | `data/lamella/` |

For CryoET, place the raw TIFF files under `image/` and the candidate TIFF files under `segmentations/`. The command below uses the saved alignment weights and writes the candidate ranking, selected mask filename, block queue, and 3D priority TIFF to `runs/CryoET001_equal/`. The recorded run selected `CryoET001_pred_231.tif` and queued **45 blocks**.

```powershell
python -m raise_graph review CryoET001
```

| Task | Command |
|---|---|
| Fit alignment weights on CryoET008 | `python -m raise_graph train` |
| Run review on all 47 CryoET volumes | `python -m raise_graph batch` |
| Re-export the CryoET and placenta rankings | `python -m raise_graph rank 3d` |
| Re-export the FIB-SEM ranking | `python -m raise_graph rank 2d` |
| Regenerate triage from a completed batch | `python -m raise_graph evaluate --triage-only` |
| Audit the seven 3D references and regenerate the capture curves | `python -m raise_graph evaluate` |
| Evaluate the FIB-SEM heuristic and learned ranker | `python -m raise_graph evaluate-fib` |

New outputs go to `runs/`. The `train` command writes fitted weights there. Pass `--weights runs/cryoet008_alignment_weights.csv` to use that refit in review, batch, or evaluation. Run `python -m raise_graph --help` for the available options. Full 3D evaluation uses the completed CryoET batch and both 3D datasets’ `sample_groundtruth/` directories. FIB-SEM evaluation uses the proofread candidate designated in `key.csv` to score top-1 and uses 100 development and 69 internal evaluation images.

Data are linked above. [QANet](https://arxiv.org/abs/1904.08503) inspired the shift experiment, [VessQC](https://arxiv.org/abs/2511.22236) informed the review queue, and [Joint Label Fusion](https://pubmed.ncbi.nlm.nih.gov/22732662/) motivated accounting for correlated candidates.

## Reproducibility

All reported experimental workflows were successfully rerun using the refactored implementation on the original microscopy datasets.

All comparisons passed numerical verification within the specified tolerances.

The repository includes the validated implementation, a walkthrough notebook, pinned dependencies, and experimental results.
