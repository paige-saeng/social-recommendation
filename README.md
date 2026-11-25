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

## Run the preprocessing and EDA

Open `notebooks/workbook.ipynb` and run the cells in order. Every cutoff is set in the `CFG`
cell, so changing a cutoff and rerunning updates all results.

The notebook writes the processed alter table to `outputs/alter_labels.csv`. Modeling notebooks
can load that file directly.

## Export the notebook as HTML (for the submission)

```
jupyter nbconvert --to html notebooks/workbook.ipynb --output workbook.html
```

## Repository layout

| Path | Contents |
| --- | --- |
| `src/snap_ego.py` | Loaders, consistency checks, preprocessing, and EDA helpers |
| `notebooks/workbook.ipynb` | Preprocessing and exploratory analysis, with explanations |
| `data/` | Raw SNAP files (not committed) |
| `outputs/` | Generated tables (not committed) |

## Team
