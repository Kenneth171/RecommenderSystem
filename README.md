# Comparison-Based Conversational Recommender System

A final-year project implementing and evaluating a comparison-based conversational recommender system inspired by McGinty and Smyth.

The project is split into two parts:

- **Phase 1:** evaluates query revision strategies — `MLT`, `PMLT`, `WMLT`, `LLT`, and `MLT+LLT`
- **Phase 2:** evaluates case selection strategies — `SIM`, `DIV`, and `AS`

Experiments are run across **cars**, **laptops**, and **hotels**.

---

## Repository Structure

```text
.
├── recommender1/              # Core recommendation package
├── exp_Cars.ipynb             # Phase 1 experiments for cars
├── exp_laptop.ipynb           # Phase 1 experiments for laptops
├── exp_hotel.ipynb            # Phase 1 experiments for hotels
├── ada_exp_laptop.ipynb       # Phase 2 adaptive-selection experiments for laptops
├── ada_exp_hotel.ipynb        # Phase 2 adaptive-selection experiments for hotels
├── chart.ipynb                # Notebook for combined plots / final charts
├── cars_clean.csv             # Cleaned cars dataset used in experiments
├── laptop.csv                 # Laptop dataset used in experiments
├── hotels_full.csv            # Full hotel dataset source
├── encoded-Cars Datasets 2025.csv   # Alternate / encoded cars source file
├── hotel_sims.npy             # Saved similarity matrix / cached hotel similarities
├── carsCharts/                # Output charts for cars
├── laptopCharts/              # Output charts for laptops
├── hotelCharts/               # Output charts for hotels
├── phase1Charts/              # Final or combined Phase 1 charts
├── asCharts/                  # Phase 2 / adaptive-selection charts
└── README.md
```

---

## Requirements

- Python 3.10+
- Jupyter Notebook or JupyterLab
- Recommended: virtual environment

### Python packages

Install these first:

```bash
pip install numpy pandas matplotlib seaborn tqdm notebook jupyter
```

If your notebooks use any extra packages, install those as needed.





---

## How to Run the Project

Run the project in the order below.

### Step 1 — Phase 1 experiments

Run the Phase 1 notebooks first:

- `exp_Cars.ipynb`
- `exp_laptop.ipynb`
- `exp_hotel.ipynb`

These notebooks:

- Load the datasets
- Build the baseline and query revision experiments
- Evaluate `SIM`, `MLT`, `PMLT`, `WMLT`, `LLT`, and `MLT+LLT`
- Save charts and summary outputs

### Step 2 — Phase 2 experiments

Run the adaptive-selection notebooks next:

- `ada_exp_laptop.ipynb`
- `ada_exp_hotel.ipynb`

These notebooks:

- Evaluate `SIM`, `DIV`, and `AS`
- Analyse performance by difficulty level
- Generate Phase 2 plots

> Cars may be excluded from Phase 2 depending on the final experiment setup.



## Expected Workflow

1. Prepare environment
2. Run Phase 1 notebook for each domain
3. Run Phase 2 notebook(s)
4. Generate charts
5. Use outputs in the report

> If an experiment depends on saved results from a previous notebook, always run the earlier notebook first.

---

## Important Data Files

### `cars_clean.csv`

Cleaned cars dataset used in the main experiments. Typical features include: price, horsepower, speed, seats, fuel type, and manufacturer / company.

### `laptop.csv`

Laptop dataset used for the laptop-domain experiments. Typical features include: price, RAM, display size, GHz, brand, and processor brand.

### `hotels_full.csv`

Full hotel dataset source. Used to create the hotel case base and hotel-domain experiments. Includes structured attributes such as: room count, star rating, average rating, review count, price range, and amenities.

### `encoded-Cars Datasets 2025.csv`

Encoded or alternate cars dataset file. This is likely an intermediate or source version used during preprocessing or earlier experimentation.

### `hotel_sims.npy`

Saved NumPy similarity data for hotels. Used to avoid recomputing expensive similarity values.

---

## `recommender1/` Package

This folder contains the core recommendation logic. Below is the intended purpose of the main Python modules.

| Module | Purpose |
|---|---|
| `__init__.py` | Marks `recommender1` as a Python package |
| `engine.py` | Core recommendation engine — query object handling, recommendation loop, retrieving top-k candidates, passing user feedback into revision logic |
| `similarity.py` | Similarity functions — numeric similarity, categorical similarity, weighted similarity scoring, vectorised similarity computation |
| `revision.py` | Query revision strategies — `MLT`, `PMLT`, `WMLT`, `LLT`, `MLT+LLT` |
| `interaction.py` | Simulated interaction loop — presenting cases, selecting preferred items, applying stopping conditions, simulating user feedback against a hidden target |
| `adaptive_selection.py` | Phase 2 case-selection methods — `SIM`, `DIV`, `AS`, difficulty-based evaluation, adaptive switching between refine / refocus behaviour |

---

## Output Folders

| Folder | Contents |
|---|---|
| `carsCharts/` | Charts generated from car experiments |
| `laptopCharts/` | Charts generated from laptop experiments |
| `hotelCharts/` | Charts generated from hotel experiments |
| `phase1Charts/` | Combined or final Phase 1 figures |
| `asCharts/` | Phase 2 adaptive-selection figures |

---

## Notes

- Run notebooks from top to bottom.
- Do not rename data files unless you also update the notebook paths.
- Some notebooks may save intermediate outputs; keep generated files in place if later notebooks depend on them.
- For best reproducibility, use the same Python version and package versions across runs.

---

## Summary

This repository contains:

- The core comparison-based recommender implementation
- Phase 1 revision-strategy experiments
- Phase 2 adaptive-selection experiments
- Datasets for cars, laptops, and hotels
- Chart notebooks and output folders for report figures
