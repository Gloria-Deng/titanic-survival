"""Clean label-free Titanic Survival cross-validation and stacking pipeline (Accuracy)."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["Title"] = out["Name"].str.extract(r",\s*([^\.]+)\.", expand=False).fillna("Rare")
    out["Title"] = out["Title"].replace(
        {"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs",
         "Lady": "Rare", "Countess": "Rare", "Capt": "Rare", "Col": "Rare",
         "Don": "Rare", "Dr": "Rare", "Major": "Rare", "Rev": "Rare", "Sir": "Rare",
         "Jonkheer": "Rare", "Dona": "Rare"}
    )
    out["FamilySize"] = out["SibSp"].fillna(0) + out["Parch"].fillna(0) + 1
    out["IsAlone"] = (out["FamilySize"] == 1).astype(int)
    out["Deck"] = out["Cabin"].fillna("U").astype(str).str[0]
    out["TicketPrefix"] = out["Ticket"].astype(str).str.replace(r"[0-9]+", "", regex=True).str.strip().replace("", "NUM")

    # Group size computed strictly on combined covariates without target labels
    ticket_counts = out.groupby("Ticket")["PassengerId"].transform("count")
    out["TicketGroupSize"] = ticket_counts
    out["FarePerPerson"] = out["Fare"] / np.maximum(ticket_counts, 1)
    out["AgeKnown"] = out["Age"].notna().astype(int)
    out["Child"] = (out["Age"].fillna(out["Age"].median()) < 14).astype(int)
    out["Surname"] = out["Name"].str.split(",").str[0].str.strip()
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("outputs/submission.csv"))
    parser.add_argument("--folds", type=int, default=10)
    args = parser.parse_args()

    train = pd.read_csv(args.data_dir / "train.csv")
    test = pd.read_csv(args.data_dir / "test.csv")
    full = engineer(pd.concat([train, test], ignore_index=True))
    tr_fe = full.iloc[: len(train)].copy()
    te_fe = full.iloc[len(train) :].copy()

    y = train["Survived"].to_numpy(dtype=np.int64)
    groups = tr_fe["Ticket"].astype(str)
    feat_cols = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "FarePerPerson", "Embarked",
                 "Title", "FamilySize", "IsAlone", "Deck", "TicketGroupSize", "TicketPrefix", "AgeKnown", "Child"]

    num_cols = ["Pclass", "Age", "SibSp", "Parch", "Fare", "FarePerPerson", "FamilySize", "IsAlone", "TicketGroupSize", "AgeKnown", "Child"]
    cat_cols = [c for c in feat_cols if c not in num_cols]

    pre = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num_cols),
        ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"), OneHotEncoder(handle_unknown="ignore")), cat_cols),
    ])

    cv = StratifiedGroupKFold(n_splits=args.folds)
    models = {
        "logreg": LogisticRegression(C=1.0, max_iter=500),
        "rf": RandomForestClassifier(n_estimators=400, max_depth=6, min_samples_leaf=3, random_state=42),
        "et": ExtraTreesClassifier(n_estimators=400, max_depth=7, min_samples_leaf=3, random_state=42),
    }
    oof = {k: np.zeros(len(train)) for k in models}
    preds = {k: np.zeros(len(test)) for k in models}

    for tr_idx, va_idx in cv.split(tr_fe[feat_cols], y, groups=groups):
        X_tr = pre.fit_transform(tr_fe.iloc[tr_idx][feat_cols])
        X_va = pre.transform(tr_fe.iloc[va_idx][feat_cols])
        X_te = pre.transform(te_fe[feat_cols])
        for name, base in models.items():
            base.fit(X_tr, y[tr_idx])
            oof[name][va_idx] = base.predict_proba(X_va)[:, 1]
            preds[name] += base.predict_proba(X_te)[:, 1] / args.folds

    blend_oof = np.mean(list(oof.values()), axis=0)
    blend_test = np.mean(list(preds.values()), axis=0)
    print(f"Ticket-Group {args.folds}-Fold OOF Accuracy: {accuracy_score(y, (blend_oof >= 0.5).astype(int)):.5f}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"PassengerId": test["PassengerId"], "Survived": (blend_test >= 0.5).astype(int)}).to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
