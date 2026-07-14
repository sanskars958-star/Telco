"""
Generates a synthetic customer churn dataset that mirrors the structure
of the well-known IBM Telco Customer Churn dataset (same columns, same
kinds of relationships between features and churn).

Why synthetic: lets the whole project run end-to-end without needing to
download anything. If you later download the real dataset from Kaggle
("Telco Customer Churn" by BlastChar / IBM), just save it as
data/telco_churn.csv with the same column names and the Streamlit app
will work identically -- no code changes needed.
"""

import numpy as np
import pandas as pd

np.random.seed(42)
N = 7043  # same size as the real Telco dataset

# --- Demographics ---
gender = np.random.choice(["Male", "Female"], N)
senior_citizen = np.random.choice([0, 1], N, p=[0.84, 0.16])
partner = np.random.choice(["Yes", "No"], N, p=[0.48, 0.52])
dependents = np.random.choice(["Yes", "No"], N, p=[0.3, 0.7])

# --- Account info ---
tenure = np.clip(np.random.exponential(scale=32, size=N), 0, 72).astype(int)
contract = np.random.choice(
    ["Month-to-month", "One year", "Two year"], N, p=[0.55, 0.21, 0.24]
)
paperless_billing = np.random.choice(["Yes", "No"], N, p=[0.59, 0.41])
payment_method = np.random.choice(
    ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
    N, p=[0.34, 0.23, 0.22, 0.21]
)

# --- Services ---
phone_service = np.random.choice(["Yes", "No"], N, p=[0.90, 0.10])
multiple_lines = np.where(
    phone_service == "No", "No phone service",
    np.random.choice(["Yes", "No"], N, p=[0.42, 0.58])
)
internet_service = np.random.choice(["DSL", "Fiber optic", "No"], N, p=[0.34, 0.44, 0.22])

def service_col(base_p_yes=0.4):
    return np.where(
        internet_service == "No", "No internet service",
        np.random.choice(["Yes", "No"], N, p=[base_p_yes, 1 - base_p_yes])
    )

online_security = service_col(0.35)
online_backup = service_col(0.40)
device_protection = service_col(0.40)
tech_support = service_col(0.35)
streaming_tv = service_col(0.45)
streaming_movies = service_col(0.45)

# --- Charges ---
base_charge = np.where(internet_service == "Fiber optic", 70,
              np.where(internet_service == "DSL", 45, 20))
extra_services = (
    (online_security == "Yes").astype(int) + (online_backup == "Yes").astype(int) +
    (device_protection == "Yes").astype(int) + (tech_support == "Yes").astype(int) +
    (streaming_tv == "Yes").astype(int) + (streaming_movies == "Yes").astype(int)
) * np.random.uniform(4, 8, N)
monthly_charges = np.round(base_charge + extra_services + np.random.normal(0, 5, N), 2)
monthly_charges = np.clip(monthly_charges, 18, 120)
total_charges = np.round(monthly_charges * tenure + np.random.normal(0, 20, N), 2)
total_charges = np.clip(total_charges, 0, None)

# --- Churn probability model (realistic drivers) ---
# Higher risk: month-to-month, high monthly charges, low tenure, fiber optic + no tech support,
# electronic check payment, senior citizen, no partner/dependents
logit = (
    -1.8
    + 1.6 * (contract == "Month-to-month")
    + 0.5 * (contract == "One year")
    + 0.015 * (monthly_charges - 60)
    - 0.045 * tenure
    + 0.5 * (internet_service == "Fiber optic")
    + 0.35 * (tech_support == "No")
    + 0.4 * (payment_method == "Electronic check")
    + 0.3 * senior_citizen
    - 0.25 * (partner == "Yes")
    - 0.2 * (dependents == "Yes")
    + np.random.normal(0, 0.6, N)
)
prob_churn = 1 / (1 + np.exp(-logit))
churn = np.where(np.random.uniform(0, 1, N) < prob_churn, "Yes", "No")

df = pd.DataFrame({
    "customerID": [f"{i:04d}-{np.random.choice(list('ABCDEFGHIJ'))}{np.random.choice(list('ABCDEFGHIJ'))}{np.random.choice(list('ABCDEFGHIJ'))}{np.random.choice(list('ABCDEFGHIJ'))}{np.random.choice(list('ABCDEFGHIJ'))}" for i in range(N)],
    "gender": gender,
    "SeniorCitizen": senior_citizen,
    "Partner": partner,
    "Dependents": dependents,
    "tenure": tenure,
    "PhoneService": phone_service,
    "MultipleLines": multiple_lines,
    "InternetService": internet_service,
    "OnlineSecurity": online_security,
    "OnlineBackup": online_backup,
    "DeviceProtection": device_protection,
    "TechSupport": tech_support,
    "StreamingTV": streaming_tv,
    "StreamingMovies": streaming_movies,
    "Contract": contract,
    "PaperlessBilling": paperless_billing,
    "PaymentMethod": payment_method,
    "MonthlyCharges": monthly_charges,
    "TotalCharges": total_charges,
    "Churn": churn,
})

df.to_csv("/home/claude/churn_project/data/telco_churn.csv", index=False)
print("Saved:", df.shape)
print(df["Churn"].value_counts(normalize=True))
