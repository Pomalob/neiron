import joblib
from pathlib import Path

for p in sorted(Path("models/pressure").glob("*.joblib")):
    b = joblib.load(p)
    m = b["model"]
    k = b["kind"]
    if k in ("hgb", "hgb_mae"):
        info = "n_iter_=%s" % getattr(m, "n_iter_", None)
    elif k == "lgbm":
        info = "n_estimators_=%s best_iter=%s" % (
            getattr(m, "n_estimators_", None),
            getattr(m, "best_iteration_", None),
        )
    elif k == "mlp":
        mlp = m.named_steps["mlp"]
        info = "n_iter_=%s loss=%.4f best_val=%s" % (
            mlp.n_iter_,
            mlp.loss_,
            getattr(mlp, "best_validation_score_", None),
        )
    else:
        info = "coef=%s" % (m.named_steps["linear"].coef_.shape,)
    print(p.name, k, info)
