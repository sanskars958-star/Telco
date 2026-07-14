"""
Customer Churn Analysis Dashboard
Internship Final Project

Run with: streamlit run app.py
"""

import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix, classification_report

st.set_page_config(page_title="Customer Churn Dashboard", layout="wide", page_icon="")

# ---------------------------------------------------------------
# Load data
# ---------------------------------------------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("data/telco_churn.csv")
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(df["MonthlyCharges"] * df["tenure"])
    return df

df = load_data()

st.title(" Telecom Customer Churn Analysis")
st.caption("Internship Final Project — identifying why customers leave and how to retain them")

# ---------------------------------------------------------------
# Sidebar filters
# ---------------------------------------------------------------
st.sidebar.header("Filters")
contract_filter = st.sidebar.multiselect(
    "Contract Type", options=df["Contract"].unique(), default=list(df["Contract"].unique())
)
internet_filter = st.sidebar.multiselect(
    "Internet Service", options=df["InternetService"].unique(), default=list(df["InternetService"].unique())
)
tenure_range = st.sidebar.slider(
    "Tenure (months)", int(df["tenure"].min()), int(df["tenure"].max()),
    (int(df["tenure"].min()), int(df["tenure"].max()))
)

fdf = df[
    df["Contract"].isin(contract_filter) &
    df["InternetService"].isin(internet_filter) &
    df["tenure"].between(tenure_range[0], tenure_range[1])
]

st.sidebar.markdown("---")
st.sidebar.markdown(f"**Filtered customers:** {len(fdf):,} / {len(df):,}")

# ---------------------------------------------------------------
# KPI row
# ---------------------------------------------------------------
churn_rate = (fdf["Churn"] == "Yes").mean() * 100
avg_tenure = fdf["tenure"].mean()
avg_monthly = fdf["MonthlyCharges"].mean()
revenue_at_risk = fdf.loc[fdf["Churn"] == "Yes", "MonthlyCharges"].sum()

k1, k2, k3, k4 = st.columns(4)
k1.metric("Total Customers", f"{len(fdf):,}")
k2.metric("Churn Rate", f"{churn_rate:.1f}%")
k3.metric("Avg. Tenure", f"{avg_tenure:.1f} mo")
k4.metric("Monthly Revenue at Risk", f"${revenue_at_risk:,.0f}")

st.markdown("---")

tab1, tab2, tab3, tab4 = st.tabs(
    [" Exploratory Analysis", " Churn Drivers", " Predictive Model", " Insights & Recommendations"]
)

# =================================================================
# TAB 1 — EDA
# =================================================================
with tab1:
    c1, c2 = st.columns(2)

    with c1:
        churn_counts = fdf["Churn"].value_counts().reset_index()
        churn_counts.columns = ["Churn", "Count"]
        fig = px.pie(churn_counts, names="Churn", values="Count", hole=0.45,
                     color="Churn", color_discrete_map={"Yes": "#EF553B", "No": "#636EFA"},
                     title="Overall Churn Distribution")
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        fig = px.histogram(fdf, x="tenure", color="Churn", nbins=30, barmode="overlay",
                            color_discrete_map={"Yes": "#EF553B", "No": "#636EFA"},
                            title="Tenure Distribution by Churn Status")
        st.plotly_chart(fig, use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        fig = px.box(fdf, x="Churn", y="MonthlyCharges", color="Churn",
                     color_discrete_map={"Yes": "#EF553B", "No": "#636EFA"},
                     title="Monthly Charges by Churn Status")
        st.plotly_chart(fig, use_container_width=True)

    with c4:
        ct = pd.crosstab(fdf["Contract"], fdf["Churn"], normalize="index") * 100
        ct = ct.reset_index().melt(id_vars="Contract", var_name="Churn", value_name="Percent")
        fig = px.bar(ct, x="Contract", y="Percent", color="Churn", barmode="group",
                     color_discrete_map={"Yes": "#EF553B", "No": "#636EFA"},
                     title="Churn Rate (%) by Contract Type")
        st.plotly_chart(fig, use_container_width=True)

# =================================================================
# TAB 2 — Churn drivers (categorical breakdowns)
# =================================================================
with tab2:
    st.subheader("Churn Rate by Key Segments")
    seg_col = st.selectbox(
        "Choose a segment to break down churn by:",
        ["InternetService", "PaymentMethod", "TechSupport", "OnlineSecurity",
         "PaperlessBilling", "SeniorCitizen", "Partner", "Dependents"]
    )
    seg = fdf.groupby(seg_col)["Churn"].apply(lambda x: (x == "Yes").mean() * 100).reset_index()
    seg.columns = [seg_col, "Churn Rate (%)"]
    seg = seg.sort_values("Churn Rate (%)", ascending=False)
    fig = px.bar(seg, x=seg_col, y="Churn Rate (%)", color="Churn Rate (%)",
                 color_continuous_scale="Reds", title=f"Churn Rate by {seg_col}")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Monthly Charges vs. Tenure (colored by churn)")
    fig = px.scatter(fdf.sample(min(2000, len(fdf))), x="tenure", y="MonthlyCharges",
                      color="Churn", opacity=0.6,
                      color_discrete_map={"Yes": "#EF553B", "No": "#636EFA"},
                      title="Charges vs. Tenure")
    st.plotly_chart(fig, use_container_width=True)

# =================================================================
# TAB 3 — Predictive model
# =================================================================
with tab3:
    st.subheader("Random Forest Churn Prediction Model")
    st.write(
        "A simple, interpretable model trained on the (filtered) dataset to identify "
        "which features most strongly predict churn, and how well churn can be predicted."
    )

    model_df = fdf.copy()
    target = (model_df["Churn"] == "Yes").astype(int)
    features = model_df.drop(columns=["customerID", "Churn"])

    cat_cols = features.select_dtypes(include="object").columns
    enc_features = features.copy()
    for col in cat_cols:
        enc_features[col] = LabelEncoder().fit_transform(enc_features[col].astype(str))

    if target.nunique() < 2 or len(model_df) < 50:
        st.warning("Not enough data/variation in the current filter selection to train a model. Broaden your filters.")
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            enc_features, target, test_size=0.25, random_state=42, stratify=target
        )
        clf = RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42, class_weight="balanced")
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)
        y_proba = clf.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, y_proba)

        c1, c2 = st.columns([1, 1])
        with c1:
            st.metric("ROC-AUC Score", f"{auc:.3f}")
            fpr, tpr, _ = roc_curve(y_test, y_proba)
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name="Model"))
            fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random", line=dict(dash="dash")))
            fig.update_layout(title="ROC Curve", xaxis_title="False Positive Rate", yaxis_title="True Positive Rate")
            st.plotly_chart(fig, use_container_width=True)

        with c2:
            cm = confusion_matrix(y_test, y_pred)
            fig = px.imshow(cm, text_auto=True, labels=dict(x="Predicted", y="Actual"),
                             x=["No Churn", "Churn"], y=["No Churn", "Churn"],
                             color_continuous_scale="Blues", title="Confusion Matrix")
            st.plotly_chart(fig, use_container_width=True)

        st.subheader("Top Features Driving Churn Predictions")
        importances = pd.Series(clf.feature_importances_, index=enc_features.columns).sort_values(ascending=False).head(10)
        fig = px.bar(importances[::-1], orientation="h", title="Feature Importance (Random Forest)",
                     labels={"value": "Importance", "index": "Feature"})
        st.plotly_chart(fig, use_container_width=True)

# =================================================================
# TAB 4 — Insights & Recommendations
# =================================================================
with tab4:
    st.subheader(" Key Insights")
    st.markdown("""
1. **Contract type is the single biggest churn driver.** Month-to-month customers churn at a far
   higher rate than one-year or two-year contract holders, since they face no penalty for leaving.
2. **New customers are the most fragile.** Churn is heavily concentrated in the first ~12 months
   of tenure — customers who stay past year one are much more likely to remain long-term.
3. **Fiber optic customers churn more despite paying more**, suggesting a service quality,
   pricing, or expectations mismatch rather than a price-sensitivity issue alone.
4. **Lack of add-on services (Tech Support, Online Security) correlates with higher churn** —
   customers with fewer "sticky" services have less reason to stay.
5. **Electronic check payers churn more than customers on automatic payment methods**,
   which may reflect a less-engaged or more price-sensitive customer segment.
    """)

    st.subheader(" Practical Recommendations")
    st.markdown("""
- **Incentivize longer contracts**: offer a meaningful discount or perk for switching from
  month-to-month to a 1- or 2-year plan, targeted specifically at high-risk segments.
- **Launch a first-90-days retention program**: proactive check-ins, onboarding support, and
  small loyalty perks for new customers, since this is where churn risk is highest.
- **Investigate fiber optic service quality**: run a satisfaction survey or NPS check for fiber
  customers to isolate whether the issue is price, reliability, or support experience.
- **Bundle tech support / security add-ons** into starter packages at low/no extra cost for
  at-risk segments — this project's data shows a clear link between add-on adoption and retention.
- **Nudge electronic-check customers toward autopay** with a small incentive (e.g., first month
  discount), since automatic payment methods correlate with lower churn.
- **Use the churn model as an early-warning system**: score active customers monthly and route
  the top-risk decile to a retention team before they cancel, rather than reacting after the fact.
    """)

    

st.markdown("---")
st.caption("")
