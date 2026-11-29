# Circle-aware recommendation (SNAP Social Circles)

Group project for Assignment 2. We study the SNAP Social Circles ego networks from Facebook,
Twitter, and Google+. The task is to predict which of an ego's circles an alter belongs to
(Task A), then use those predictions to recommend connections (Task B).

## Setup

1. Install the dependencies:

   ```
   pip install -r requirements.txt
   ```

2. Download the data from https://snap.stanford.edu/data/ (the "Social circles" section):
   `facebook.tar.gz`, `twitter.tar.gz`, and `gplus.tar.gz`.

3. Extract each archive into `data/`, so the layout is:

   ```
   data/
     facebook/   0.edges  0.circles  0.feat  0.egofeat  0.featnames  ...
     twitter/    ...
     gplus/      ...
   ```

   The `data/` folder is excluded from git. Don't commit the raw data.

## Run the notebook

Open `notebooks/workbook.ipynb` and run the cells in order. It has one part per report section:

- **Section 2 (preprocessing and EDA):** every cutoff is set in the `CFG` cell, so changing a
  cutoff and rerunning updates all results. It writes the processed alter table to
  `outputs/alter_labels.csv`.
- **Section 3 (modeling):** Task A (circle prediction) and Task B (link recommendation), each
  over 5 random splits. It reloads the data itself, so it can be rerun from its own setup cell.
  It writes the predictions Section 4 evaluates to `outputs/` (`task_a_predictions.parquet`,
  `task_a_thresholds.json`, `task_b_ranks.parquet`, `task_b_top10.parquet`).

A full run takes about 20 minutes and needs about 5 GB of memory, almost all of it in Section 3.

## Export the notebook as HTML (for the submission)

```
jupyter nbconvert --to html notebooks/workbook.ipynb --output workbook.html
```

## Repository layout

| Path | Contents |
| --- | --- |
| `src/snap_ego.py` | Loaders, consistency checks, preprocessing, and EDA helpers |
| `src/splits.py` | Train/validation/test ego split, seed and holdout alters, hidden links (shared by Sections 3 and 4) |
| `src/features.py` | Task A features for each (alter, circle) pair |
| `src/models.py` | Task A baselines, models, and thresholds |
| `src/linkpred.py` | Task B link recommendation |
| `src/eval_metrics.py` | Metric definitions: Task A (F1, Hamming, AUC, subset accuracy) and Task B (ranking metrics from hidden-link ranks) |
| `src/evaluation.py` | Section 4 protocol: loads the Section 3 files, per-split tables, mean ± std, paired per-ego tests, degree and circle-size breakdowns, checks against Section 3 |
| `src/eval_plots.py` | Plot helpers for Section 4 |
| `notebooks/workbook.ipynb` | The report notebook: preprocessing and EDA (Section 2), modeling (Section 3) |
| `data/` | Raw SNAP files (not committed) |
| `outputs/` | Generated tables (not committed) |

## Team
