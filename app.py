import streamlit as st
import pandas as pd
import seaborn as sb
import matplotlib.pyplot as plt
import sklearn.utils as u
import sklearn.preprocessing as pp
import sklearn.tree as tr
import sklearn.ensemble as es
import sklearn.linear_model as lm
import sklearn.neural_network as nn
import sklearn.metrics as m

st.set_page_config(page_title="Student Performance Predictor", layout="wide")

# ----------------------------------------------------------------------
# 1. Load & cache the trained models (runs once, then cached)
# ----------------------------------------------------------------------
@st.cache_resource
def load_and_train():
    data = pd.read_csv("AI-Data.csv")
    raw = data.copy()

    drop_cols = ["gender", "StageID", "GradeID", "NationalITy", "PlaceofBirth",
                 "SectionID", "Topic", "Semester", "Relation",
                 "ParentschoolSatisfaction", "ParentAnsweringSurvey", "AnnouncementsView"]
    data = data.drop(columns=drop_cols)

    data = u.shuffle(data, random_state=42)

    encoders = {}
    for column in data.columns:
        if not pd.api.types.is_numeric_dtype(data[column]):
            le = pp.LabelEncoder()
            data[column] = le.fit_transform(data[column].astype(str))
            encoders[column] = le

    ind = int(len(data) * 0.70)
    feats = data.values[:, 0:4]
    lbls = data.values[:, 4]
    feats_train, feats_test = feats[0:ind], feats[ind + 1:len(feats)]
    lbls_train, lbls_test = lbls[0:ind], lbls[ind + 1:len(lbls)]

    models = {
        "Decision Tree": tr.DecisionTreeClassifier(random_state=42),
        "Random Forest": es.RandomForestClassifier(random_state=42),
        "Perceptron": lm.Perceptron(random_state=42),
        "Logistic Regression": lm.LogisticRegression(),
        "MLP Classifier": nn.MLPClassifier(activation="logistic", random_state=42, max_iter=500),
    }

    results = {}
    for name, model in models.items():
        model.fit(feats_train, lbls_train)
        preds = model.predict(feats_test)
        acc = (preds == lbls_test).mean()
        report = m.classification_report(lbls_test, preds, output_dict=True)
        results[name] = {"model": model, "accuracy": acc, "report": report}

    class_encoder = encoders["Class"]  # maps L/M/H <-> 0/1/2
    absence_encoder = encoders["StudentAbsenceDays"]  # maps Under-7/Above-7 <-> 0/1

    return raw, results, class_encoder, absence_encoder


raw_data, results, class_encoder, absence_encoder = load_and_train()

# ----------------------------------------------------------------------
# 2. Layout: tabs for Demo + EDA
# ----------------------------------------------------------------------
st.title("🎓 Student Academic Performance Predictor")
st.caption("Live demo wrapping the Decision Tree / Random Forest / Perceptron / "
           "Logistic Regression / MLP Classifier models from the original script.")

tab_demo, tab_eda, tab_metrics = st.tabs(["🔮 Live Prediction", "📊 Exploratory Data Analysis", "📈 Model Metrics"])

# ---- Tab 1: Live Prediction ----
with tab_demo:
    st.subheader("Enter Engagement Behavior")
    col1, col2 = st.columns(2)
    with col1:
        raised_hands = st.slider("Raised Hands", 0, 100, 50)
        visited_resources = st.slider("Visited Resources", 0, 100, 50)
    with col2:
        discussion = st.slider("Discussions", 0, 100, 30)
        absence_label = st.selectbox("Student Absence Days", absence_encoder.classes_.tolist())

    absence_encoded = int(absence_encoder.transform([absence_label])[0])
    input_arr = [[raised_hands, visited_resources, discussion, absence_encoded]]

    st.subheader("Predicted Performance Class — by Model")
    cols = st.columns(len(results))
    for col, (name, r) in zip(cols, results.items()):
        pred_encoded = r["model"].predict(input_arr)[0]
        pred_label = class_encoder.inverse_transform([int(pred_encoded)])[0]
        color = {"H": "🟢", "M": "🟠", "L": "🔴"}.get(pred_label, "⚪")
        col.metric(label=name, value=f"{color} {pred_label}")

# ---- Tab 2: EDA ----
with tab_eda:
    st.subheader("Correlation Heatmap")
    fig, ax = plt.subplots(figsize=(10, 6))
    sb.heatmap(raw_data.corr(numeric_only=True), annot=True, cmap="coolwarm", ax=ax)
    st.pyplot(fig)

    st.subheader("Category-wise Breakdown")
    plot_choice = st.selectbox("Choose a breakdown", [
        "Class Count", "Semester-wise", "Gender-wise", "Nationality-wise",
        "Grade-wise", "Section-wise", "Topic-wise", "Stage-wise", "Absence Days-wise"
    ])
    field_map = {
        "Semester-wise": "Semester", "Gender-wise": "gender", "Nationality-wise": "NationalITy",
        "Grade-wise": "GradeID", "Section-wise": "SectionID", "Topic-wise": "Topic",
        "Stage-wise": "StageID", "Absence Days-wise": "StudentAbsenceDays",
    }
    fig2, ax2 = plt.subplots(figsize=(10, 5))
    if plot_choice == "Class Count":
        sb.countplot(x="Class", data=raw_data, order=["L", "M", "H"], ax=ax2)
    else:
        field = field_map[plot_choice]
        sb.countplot(x=field, hue="Class", data=raw_data, hue_order=["L", "M", "H"], ax=ax2)
        plt.setp(ax2.get_xticklabels(), rotation=30, ha="right")
    st.pyplot(fig2)

# ---- Tab 3: Metrics ----
with tab_metrics:
    st.subheader("Test-Set Accuracy by Model")
    acc_df = pd.DataFrame({
        "Model": list(results.keys()),
        "Accuracy": [round(r["accuracy"], 3) for r in results.values()],
    }).sort_values("Accuracy", ascending=False)
    st.bar_chart(acc_df.set_index("Model"))
    st.dataframe(acc_df, use_container_width=True)

    st.subheader("Full Classification Report")
    model_pick = st.selectbox("Select a model for detailed report", list(results.keys()))
    report_df = pd.DataFrame(results[model_pick]["report"]).transpose()
    st.dataframe(report_df.round(3), use_container_width=True)
