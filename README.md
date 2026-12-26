# Titanic: Exploratory Data Analysis

Cleaning and analysing the classic Titanic passenger data with Pandas to see what was linked to survival.

![Survival rate by class and sex](reports/figures/survival_by_class_and_sex.png)

## What this project covers
- DataFrame operations: `head`, `info`, `describe`
- Missing value and duplicate handling
- Feature engineering: `Title`, `FamilySize`, `AgeGroup`, `HasCabin`, `Deck`
- Grouping, aggregation and pivot tables
- Visualisation with Matplotlib and Seaborn

## Project structure
```
titanic-eda/
├── data/
│   ├── raw/              # original CSV files, never edited
│   └── processed/        # cleaned data produced by the code
├── notebooks/
│   └── titanic_eda.ipynb # full analysis with outputs
├── reports/
│   └── figures/          # saved charts
├── src/
│   ├── __init__.py
│   └── data_cleaning.py  # loading, cleaning and feature functions
├── .gitignore
├── README.md
└── requirements.txt
```

## Dataset
[Titanic - Machine Learning from Disaster](https://www.kaggle.com/competitions/titanic) (Kaggle).

| File | Use here |
|---|---|
| `train.csv` | 891 passengers with survival labels. All analysis uses this file. |
| `test.csv` | 418 passengers without labels. Kept for later modelling. |
| `gender_submission.csv` | Kaggle's sample submission. These are example predictions, not real outcomes. |

## How to run
```bash
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt

python -m src.data_cleaning      # creates data/processed/titanic_clean.csv
jupyter notebook notebooks/titanic_eda.ipynb
```

## Data cleaning
| Column | Missing | Treatment |
|---|---|---|
| `Cabin` | 687 (77.1%) | Replaced by `HasCabin` and `Deck` |
| `Age` | 177 (19.9%) | Median of the same title and class, flagged in `AgeWasMissing` |
| `Embarked` | 2 (0.2%) | Most common port |

No duplicate rows were found. Shared ticket numbers are families and groups, so they were kept.

## Key findings
| Group | Survival rate |
|---|---|
| All passengers | 38.4% |
| Women / men | 74.2% / 18.9% |
| 1st / 2nd / 3rd class | 63.0% / 47.3% / 24.2% |
| Women in 1st class / men in 3rd class | 96.8% / 13.5% |
| Age 12 or under | 57.5% |
| Travelling alone | 30.4% |

- Family sizes 2 to 4 did better than solo travellers. Larger families mostly did worse, though those groups are small.
- Differences by port and by recorded cabin are tangled with passenger class.
- These are associations, not proof of cause.

## Possible next steps
- Train a survival classifier with Scikit-Learn
- Build an interactive Streamlit dashboard

## Author
K N Farhan Nazim
