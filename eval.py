# Compares model settings using 5-fold cross-validation (more reliable than one split).
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.model_selection import cross_val_score
from model import CATS, NUM, TARGET, load, make_pipe

df = load()
X, y = df[CATS + NUM], df[TARGET]


def mae(est):
    s = cross_val_score(make_pipe(est), X, y, cv=5, scoring="neg_mean_absolute_error")
    return -s.mean()


baseline = mae(DummyRegressor(strategy="mean"))
print(f"Baseline (predict average): ${baseline:,.0f} MAE\n")

configs = {
    "RF 100 trees": RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
    "RF 300 trees": RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1),
    "RF 300 trees, depth 10": RandomForestRegressor(n_estimators=300, max_depth=10, random_state=42, n_jobs=-1),
    "RF 300 trees, min leaf 5": RandomForestRegressor(n_estimators=300, min_samples_leaf=5, random_state=42, n_jobs=-1),
    "Gradient Boosting": GradientBoostingRegressor(random_state=42),
}
results = {name: mae(est) for name, est in configs.items()}
for name, v in sorted(results.items(), key=lambda kv: kv[1]):
    print(f"{name:28s} ${v:,.0f} MAE  ({(1 - v / baseline):.0%} better than baseline)")
best = min(results, key=results.get)
print(f"\nBest: {best}")
