import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

CATS = ["experience_level", "employment_type", "job_title", "company_size", "company_location"]
NUM = ["work_year", "remote_ratio"]
TARGET = "salary_in_usd"
LEVELS = {"EN": "Entry", "MI": "Mid", "SE": "Senior", "EX": "Executive"}


def load(path="ds_salaries.csv"):
    df = pd.read_csv(path).drop_duplicates().dropna(subset=[TARGET])
    df["experience_level"] = df["experience_level"].map(LEVELS).fillna(df["experience_level"])
    # group rare values to avoid sparse features
    for col, n in [("job_title", 15), ("company_location", 10)]:
        top = df[col].value_counts().nlargest(n).index
        df[col] = df[col].where(df[col].isin(top), "Other")
    return df


def make_pipe(estimator):
    pre = ColumnTransformer([("c", OneHotEncoder(handle_unknown="ignore"), CATS)],
                            remainder="passthrough")
    return Pipeline([("pre", pre), ("model", estimator)])


def train(df):
    X, y = df[CATS + NUM], df[TARGET]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
    pipe = make_pipe(RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1))
    pipe.fit(Xtr, ytr)
    pred = pipe.predict(Xte)
    metrics = {
        "Baseline MAE (predict average)": mean_absolute_error(yte, [ytr.mean()] * len(yte)),
        "Model MAE": mean_absolute_error(yte, pred),
        "R2": r2_score(yte, pred),
    }
    return pipe, metrics
