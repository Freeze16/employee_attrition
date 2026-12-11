import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import pandas as pd
    import numpy as np

    import matplotlib.pyplot as plt
    import seaborn

    import lightgbm as lgb
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import roc_auc_score

    return lgb, pd, roc_auc_score, train_test_split


@app.cell
def _(pd):
    df = pd.read_csv("train.csv")
    test = pd.read_csv("test.csv")

    df
    return (df,)


@app.cell
def _(df):
    df.info()


@app.cell
def _(df):
    df.describe()


@app.cell
def _(df):
    df["is_male"] = (df["gender"] == "Male").astype(int)
    df.drop(["id", "gender"], axis=1, inplace=True)


@app.cell
def _(df):
    df


@app.cell
def _(df):
    df["marital_status"].unique() # OneHot


@app.cell
def _(df):
    df["education_level"].unique() # Level


@app.cell
def _(df):
    df["department"].unique() # OneHot


@app.cell
def _(df):
    df["job_role"].unique() # OneHot


@app.cell
def _(df):
    df["work_mode"].unique() # OneHot


@app.cell
def _(df):
    df["uses_ai_tools_at_work"] = df["uses_ai_tools_at_work"].astype(int)


@app.cell
def _(df):
    df["attrition"] = (df["attrition"] == "Yes").astype(float) # Target


@app.cell
def _(df):
    order = {
        'High School': 0,
        'Bachelors': 1,
        'Masters': 2,
        'PhD': 3
    }

    df['education_level'] = df['education_level'].map(order)


@app.cell
def _(df, pd):
    train_df = pd.get_dummies(df, drop_first=True, dtype=int, columns=["marital_status", "department", "job_role", "work_mode"])
    return (train_df,)


@app.cell
def _(train_df):
    train_df.info()


@app.cell
def _(train_df):
    y = train_df["attrition"]
    X = train_df.drop(["attrition"], axis=1)
    return X, y


@app.cell
def _(X, train_test_split, y):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    return X_test, X_train, y_test, y_train


@app.cell
def _(lgb):
    model = lgb.LGBMClassifier(
        n_estimators=2000,
        learning_rate=0.05,
        random_state=42,
        verbose=1,
    )
    return (model,)


@app.cell
def _(X_test, X_train, lgb, model, y_test, y_train):
    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        eval_metric="auc",
        callbacks=[lgb.early_stopping(100, verbose=True)]
    )


@app.cell
def _(model):
    model.get_params()


@app.cell
def _(X_test, model, roc_auc_score, y_test):
    val_pred = model.predict_proba(X_test)[:, 1]
    print("Val AUC:", roc_auc_score(y_test, val_pred))
    print("Best iteration:", model.best_iteration_)


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
