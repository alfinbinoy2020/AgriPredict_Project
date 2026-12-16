import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

st.set_page_config(page_title="Crop Yield Classifier", page_icon="🌾", layout="wide")

TARGET = "Yield_Category"
DEFAULT_CSV = "crop_yield.csv"
ICONS = {"Low": "🔴", "Medium": "🟡", "High": "🟢"}


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
@st.cache_data
def load_data(file) -> pd.DataFrame:
    return pd.read_csv(file)


st.title("🌾 Crop Yield Category Prediction")
st.caption("Predict whether a crop's yield is Low, Medium or High with KNN, Naive Bayes, "
           "Random Forest and Decision Tree — manually or automatically.")

with st.sidebar:
    st.header("Data")
    uploaded = st.file_uploader("Upload crop_yield.csv", type="csv")
    st.header("Training")
    mode = st.radio(
        "Hyperparameters",
        ["Notebook best params (instant)", "Quick grid search", "Full grid search (slow)"],
        help="'Notebook best params' reuses the best values found in crop_project.ipynb, "
             "so no search is needed. The grid options re-run GridSearchCV.",
    )
    test_size = st.slider("Test size", 0.1, 0.4, 0.2, 0.05)

try:
    df = load_data(uploaded if uploaded is not None else DEFAULT_CSV)
except FileNotFoundError:
    st.warning(f"`{DEFAULT_CSV}` was not found next to this app. Upload it from the sidebar.")
    st.stop()

if TARGET not in df.columns:
    st.error(f"The dataset must contain a `{TARGET}` column.")
    st.stop()

cat_cols = df.drop(columns=TARGET).select_dtypes(include="object").columns.tolist()
num_cols = df.drop(columns=TARGET).select_dtypes(include=np.number).columns.tolist()
FEATURES = cat_cols + num_cols


# ----------------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------------
def fixed_models():
    """Best parameters found in the notebook."""
    return {
        "KNN": KNeighborsClassifier(n_neighbors=13, p=1, weights="distance"),
        "Naive Bayes": GaussianNB(var_smoothing=1e-12),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=None, max_features="sqrt",
            min_samples_leaf=1, min_samples_split=10, random_state=42),
        "Decision Tree": DecisionTreeClassifier(
            criterion="entropy", max_depth=10, max_features=None,
            min_samples_leaf=2, min_samples_split=10, random_state=42),
    }


def grids(quick: bool):
    if quick:
        return {
            "KNN": (KNeighborsClassifier(),
                    {"n_neighbors": [3, 5, 7, 9], "weights": ["uniform", "distance"], "p": [1, 2]}),
            "Naive Bayes": (GaussianNB(), {"var_smoothing": np.logspace(-12, -6, 7)}),
            "Random Forest": (RandomForestClassifier(random_state=42),
                              {"n_estimators": [100, 200], "max_depth": [10, None],
                               "min_samples_leaf": [1, 2]}),
            "Decision Tree": (DecisionTreeClassifier(random_state=42),
                              {"criterion": ["gini", "entropy"], "max_depth": [5, 10, None],
                               "min_samples_leaf": [1, 2, 4]}),
        }
    return {
        "KNN": (KNeighborsClassifier(),
                {"n_neighbors": [3, 5, 7, 9, 11, 13], "weights": ["uniform", "distance"], "p": [1, 2]}),
        "Naive Bayes": (GaussianNB(), {"var_smoothing": np.logspace(-12, -6, 20)}),
        "Random Forest": (RandomForestClassifier(random_state=42),
                          {"n_estimators": [100, 200, 300], "max_depth": [10, 15, 20, None],
                           "min_samples_split": [2, 5, 10], "min_samples_leaf": [1, 2, 4],
                           "max_features": ["sqrt", "log2"]}),
        "Decision Tree": (DecisionTreeClassifier(random_state=42),
                          {"criterion": ["gini", "entropy", "log_loss"],
                           "max_depth": [5, 10, 15, 20, None], "min_samples_split": [2, 5, 10],
                           "min_samples_leaf": [1, 2, 4], "max_features": [None, "sqrt", "log2"]}),
    }


@st.cache_resource(show_spinner=False)
def train_all(data: pd.DataFrame, mode: str, test_size: float):
    x, y = data.drop(columns=TARGET), data[TARGET]
    cats = x.select_dtypes(include="object").columns
    nums = x.select_dtypes(include=np.number).columns

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=test_size, random_state=42, stratify=y)
    x_train = pd.get_dummies(x_train, columns=cats, dtype=int)
    x_test = pd.get_dummies(x_test, columns=cats, dtype=int)
    x_test = x_test.reindex(columns=x_train.columns, fill_value=0)

    scaler = StandardScaler()
    x_train[nums] = scaler.fit_transform(x_train[nums])
    x_test[nums] = scaler.transform(x_test[nums])

    models, preds, rows = {}, {}, []
    if mode.startswith("Notebook"):
        for name, est in fixed_models().items():
            est.fit(x_train, y_train)
            models[name] = est
            rows.append({"Model": name, "Best CV F1": np.nan})
    else:
        for name, (est, grid) in grids(mode.startswith("Quick")).items():
            s = GridSearchCV(est, grid, cv=5, scoring="f1_macro", n_jobs=-1).fit(x_train, y_train)
            models[name] = s.best_estimator_
            rows.append({"Model": name, "Best CV F1": s.best_score_})

    for row in rows:
        p = models[row["Model"]].predict(x_test)
        preds[row["Model"]] = p
        row["Accuracy"] = accuracy_score(y_test, p)
        row["Macro F1"] = f1_score(y_test, p, average="macro")

    results = (pd.DataFrame(rows)[["Model", "Accuracy", "Macro F1", "Best CV F1"]]
               .sort_values("Accuracy", ascending=False).reset_index(drop=True))
    return {"models": models, "preds": preds, "results": results, "scaler": scaler,
            "columns": list(x_train.columns), "y_test": y_test, "classes": sorted(y.unique())}


def encode(raw: pd.DataFrame, bundle) -> pd.DataFrame:
    """Same one-hot + scaling as training, for any new rows."""
    x = raw[FEATURES].copy()
    for c in num_cols:
        x[c] = pd.to_numeric(x[c], errors="coerce").fillna(df[c].median())
    x = pd.get_dummies(x, columns=cat_cols, dtype=int)
    x = x.reindex(columns=bundle["columns"], fill_value=0)
    x[num_cols] = bundle["scaler"].transform(x[num_cols])
    return x


def predict_all_models(raw: pd.DataFrame, bundle) -> pd.DataFrame:
    """Prediction + confidence from every model for a single row."""
    X = encode(raw, bundle)
    out = []
    for name, m in bundle["models"].items():
        p = m.predict(X)[0]
        conf = float(m.predict_proba(X)[0].max()) if hasattr(m, "predict_proba") else np.nan
        out.append({"Model": name, "Prediction": f"{ICONS.get(p, '🌾')} {p}", "Confidence": conf})
    return pd.DataFrame(out)


with st.spinner("Training models… this can take a moment the first time."):
    bundle = train_all(df, mode, test_size)

best_name = bundle["results"].loc[0, "Model"]

tab_data, tab_eda, tab_models, tab_predict = st.tabs(
    ["📄 Data", "📊 EDA", "🤖 Models", "🔮 Predict"])

# ---- Data -------------------------------------------------------------------
with tab_data:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", f"{df.shape[0]:,}")
    c2.metric("Columns", df.shape[1])
    c3.metric("Missing values", int(df.isna().sum().sum()))
    c4.metric("Duplicate rows", int(df.duplicated().sum()))
    st.subheader("Preview")
    st.dataframe(df.head(100), use_container_width=True)
    l, r = st.columns(2)
    l.subheader("Summary statistics")
    l.dataframe(df.describe(), use_container_width=True)
    r.subheader("Column types")
    r.dataframe(pd.DataFrame({"dtype": df.dtypes.astype(str), "missing": df.isna().sum()}),
                use_container_width=True)

# ---- EDA --------------------------------------------------------------------
with tab_eda:
    st.subheader("Yield category distribution")
    fig, ax = plt.subplots(figsize=(6, 3.5))
    sns.countplot(data=df, x=TARGET, ax=ax)
    st.pyplot(fig)

    st.subheader("Numeric feature distributions")
    feature = st.selectbox("Feature", num_cols)
    split = st.checkbox("Split by yield category", value=True)
    fig, ax = plt.subplots(figsize=(8, 3.5))
    sns.histplot(data=df, x=feature, hue=TARGET if split else None, kde=True, element="step", ax=ax)
    st.pyplot(fig)

    st.subheader("Categorical features")
    cat_choice = st.selectbox("Categorical column", cat_cols)
    fig, ax = plt.subplots(figsize=(8, 3.5))
    sns.countplot(data=df, x=cat_choice, hue=TARGET, ax=ax)
    plt.xticks(rotation=30)
    st.pyplot(fig)

    st.subheader("Correlation heatmap")
    fig, ax = plt.subplots(figsize=(11, 7))
    sns.heatmap(df[num_cols].corr(), annot=True, fmt=".2f", cmap="coolwarm", ax=ax)
    st.pyplot(fig)

# ---- Models -----------------------------------------------------------------
with tab_models:
    st.subheader("Model comparison")
    st.dataframe(
        bundle["results"].style.format(
            {"Accuracy": "{:.4f}", "Macro F1": "{:.4f}", "Best CV F1": "{:.4f}"}, na_rep="–"),
        use_container_width=True)

    fig, ax = plt.subplots(figsize=(7, 3.5))
    sns.barplot(data=bundle["results"], x="Model", y="Accuracy", ax=ax)
    ax.set_ylim(0, 1)
    for p in ax.patches:
        ax.annotate(f"{p.get_height():.3f}", (p.get_x() + p.get_width() / 2, p.get_height()),
                    ha="center", va="bottom", fontsize=9)
    st.pyplot(fig)

    st.subheader("Model details")
    name = st.selectbox("Choose a model", list(bundle["models"]))
    y_pred, y_test = bundle["preds"][name], bundle["y_test"]
    d1, d2 = st.columns(2)
    with d1:
        st.markdown("**Classification report**")
        rep = pd.DataFrame(classification_report(y_test, y_pred, output_dict=True)).T
        st.dataframe(rep.style.format("{:.3f}"), use_container_width=True)
    with d2:
        st.markdown("**Confusion matrix**")
        labels = bundle["classes"]
        fig, ax = plt.subplots(figsize=(4.5, 3.5))
        sns.heatmap(confusion_matrix(y_test, y_pred, labels=labels), annot=True, fmt="d",
                    cmap="Blues", xticklabels=labels, yticklabels=labels, ax=ax)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        st.pyplot(fig)

    m = bundle["models"][name]
    if hasattr(m, "feature_importances_"):
        st.markdown("**Top 15 feature importances**")
        imp = pd.Series(m.feature_importances_, index=bundle["columns"]).nlargest(15)
        fig, ax = plt.subplots(figsize=(8, 4.5))
        sns.barplot(x=imp.values, y=imp.index, ax=ax)
        st.pyplot(fig)

# ---- Predict ----------------------------------------------------------------
with tab_predict:
    model_choice = st.selectbox(
        "Model used for prediction", list(bundle["models"]),
        index=list(bundle["models"]).index(best_name), key="predict_model")
    model = bundle["models"][model_choice]

    manual_tab, auto_tab = st.tabs(
        ["✍️ Manual (live)", "🎲 Automatic (sample from dataset)"])

    # -- Manual: type the values, prediction updates instantly ------------------
    with manual_tab:
        st.caption("Enter the values yourself — the prediction updates as you change them.")
        inputs = {}
        cols = st.columns(3)
        for i, c in enumerate(cat_cols):
            inputs[c] = cols[i % 3].selectbox(c.replace("_", " "), sorted(df[c].unique()),
                                              key=f"m_{c}")
        cols = st.columns(3)
        for i, c in enumerate(num_cols):
            lo, hi = float(df[c].min()), float(df[c].max())
            inputs[c] = cols[i % 3].number_input(
                c.replace("_", " "), min_value=lo, max_value=hi, value=float(df[c].median()),
                step=(hi - lo) / 100 or 0.1, format="%.2f", key=f"m_{c}")

        row = pd.DataFrame([inputs])
        X = encode(row, bundle)
        pred = model.predict(X)[0]
        st.success(f"{ICONS.get(pred, '🌾')} Predicted yield category: **{pred}**")
        if hasattr(model, "predict_proba"):
            st.bar_chart(pd.Series(model.predict_proba(X)[0], index=model.classes_,
                                   name="Probability"))
        with st.expander("Compare all four models on these inputs"):
            st.dataframe(predict_all_models(row, bundle).style.format({"Confidence": "{:.1%}"}),
                         use_container_width=True, hide_index=True)

    # -- Automatic 1: pull a record from the dataset and predict it --------------
    with auto_tab:
        st.caption("The app picks a record from the dataset, predicts it with every model, "
                   "and compares against the real label.")
        if "sample_idx" not in st.session_state:
            st.session_state.sample_idx = int(np.random.randint(len(df)))
        if st.button("🎲 Pick another random record"):
            st.session_state.sample_idx = int(np.random.randint(len(df)))

        idx = min(st.session_state.sample_idx, len(df) - 1)
        sample = df.iloc[[idx]]
        st.write(f"Record #{idx}")
        st.dataframe(sample.drop(columns=TARGET), use_container_width=True, hide_index=True)

        actual = sample[TARGET].iloc[0]
        st.info(f"Actual yield category: {ICONS.get(actual, '🌾')} **{actual}**")
        table = predict_all_models(sample, bundle)
        st.dataframe(table.style.format({"Confidence": "{:.1%}"}),
                     use_container_width=True, hide_index=True)
        st.caption("Note: records from the training split were seen by the models during training.")
