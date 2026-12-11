import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import pandas as pd
    import numpy as np
    from sklearn.model_selection import train_test_split

    import matplotlib.pyplot as plt
    import seaborn as sns

    from pipeline import Preprocessing as prc

    return pd, prc


@app.cell
def _(pd):
    d = pd.read_csv("train.csv")
    d
    return (d,)


@app.cell
def _(d, prc):
    d["attrition"] = (d["attrition"] == "Yes").astype(int)

    prep = prc()
    df = prep.fit_transform(d)
    return (df,)


@app.cell
def _(df):
    df


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
