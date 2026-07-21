from flask import Flask, render_template, request, redirect, url_for, session, flash
import numpy as np
import pandas as pd
import pickle
import os

app = Flask(__name__)
app.secret_key = "churn_secret_key_2024"

# ================= LOAD TRAINED FILES =================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

try:
    lr       = pickle.load(open(os.path.join(BASE_DIR, "lr_model.pkl"),   "rb"))
    svm      = pickle.load(open(os.path.join(BASE_DIR, "svm_model.pkl"),  "rb"))
    scaler   = pickle.load(open(os.path.join(BASE_DIR, "scaler.pkl"),     "rb"))
    encoders = pickle.load(open(os.path.join(BASE_DIR, "encoders.pkl"),   "rb"))
    num_imputer = pickle.load(open(os.path.join(BASE_DIR, "num_imputer.pkl"), "rb"))
    cat_imputer = pickle.load(open(os.path.join(BASE_DIR, "cat_imputer.pkl"), "rb"))
    MODELS_LOADED = True
except Exception as e:
    print(f"[WARNING] Could not load models: {e}")
    MODELS_LOADED = False

# ================= FEATURES =================
categorical_cols = ["Gender", "Country", "City", "Signup_Quarter"]

features = [
    "Age", "Gender", "Country", "City", "Membership_Years",
    "Login_Frequency", "Session_Duration_Avg", "Pages_Per_Session",
    "Cart_Abandonment_Rate", "Wishlist_Items", "Total_Purchases",
    "Average_Order_Value", "Days_Since_Last_Purchase",
    "Discount_Usage_Rate", "Returns_Rate", "Email_Open_Rate",
    "Customer_Service_Calls", "Product_Reviews_Written",
    "Social_Media_Engagement_Score", "Mobile_App_Usage",
    "Payment_Method_Diversity", "Lifetime_Value",
    "Credit_Balance", "Signup_Quarter"
]

numerical_cols = [col for col in features if col not in categorical_cols]

# Friendly labels for the form
feature_labels = {
    "Age": "Age",
    "Gender": "Gender",
    "Country": "Country",
    "City": "City",
    "Membership_Years": "Membership Years",
    "Login_Frequency": "Login Frequency",
    "Session_Duration_Avg": "Avg Session Duration (min)",
    "Pages_Per_Session": "Pages Per Session",
    "Cart_Abandonment_Rate": "Cart Abandonment Rate",
    "Wishlist_Items": "Wishlist Items",
    "Total_Purchases": "Total Purchases",
    "Average_Order_Value": "Avg Order Value ($)",
    "Days_Since_Last_Purchase": "Days Since Last Purchase",
    "Discount_Usage_Rate": "Discount Usage Rate",
    "Returns_Rate": "Returns Rate",
    "Email_Open_Rate": "Email Open Rate",
    "Customer_Service_Calls": "Customer Service Calls",
    "Product_Reviews_Written": "Product Reviews Written",
    "Social_Media_Engagement_Score": "Social Media Engagement Score",
    "Mobile_App_Usage": "Mobile App Usage",
    "Payment_Method_Diversity": "Payment Method Diversity",
    "Lifetime_Value": "Lifetime Value ($)",
    "Credit_Balance": "Credit Balance ($)",
    "Signup_Quarter": "Signup Quarter (Q1–Q4)"
}

# Placeholder hints
feature_hints = {
    "Age": "e.g. 34",
    "Gender": "Male / Female / Other",
    "Country": "e.g. USA",
    "City": "e.g. New York",
    "Membership_Years": "e.g. 3",
    "Login_Frequency": "e.g. 12",
    "Session_Duration_Avg": "e.g. 8.5",
    "Pages_Per_Session": "e.g. 5",
    "Cart_Abandonment_Rate": "0.0 – 1.0",
    "Wishlist_Items": "e.g. 4",
    "Total_Purchases": "e.g. 20",
    "Average_Order_Value": "e.g. 75.0",
    "Days_Since_Last_Purchase": "e.g. 14",
    "Discount_Usage_Rate": "0.0 – 1.0",
    "Returns_Rate": "0.0 – 1.0",
    "Email_Open_Rate": "0.0 – 1.0",
    "Customer_Service_Calls": "e.g. 2",
    "Product_Reviews_Written": "e.g. 5",
    "Social_Media_Engagement_Score": "e.g. 7",
    "Mobile_App_Usage": "e.g. 1 (yes) / 0 (no)",
    "Payment_Method_Diversity": "e.g. 3",
    "Lifetime_Value": "e.g. 1200.0",
    "Credit_Balance": "e.g. 250.0",
    "Signup_Quarter": "Q1 / Q2 / Q3 / Q4"
}

# Dummy in-memory user store  {username: password}
users = {}

# ───────────────────────────────────────────────
#  ROUTES
# ───────────────────────────────────────────────

@app.route("/")
def index():
    return redirect(url_for("about"))


@app.route("/about")
def about():
    return render_template("about.html")


@app.route("/signup", methods=["GET", "POST"])
def signup():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        email    = request.form.get("email", "").strip()
        password = request.form.get("password", "").strip()
        confirm  = request.form.get("confirm_password", "").strip()

        if not username or not email or not password:
            flash("All fields are required.", "error")
            return redirect(url_for("signup"))

        if password != confirm:
            flash("Passwords do not match.", "error")
            return redirect(url_for("signup"))

        if username in users:
            flash("Username already exists.", "error")
            return redirect(url_for("signup"))

        users[username] = {"email": email, "password": password}
        flash("Account created! Please log in.", "success")
        return redirect(url_for("login"))

    return render_template("signup.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "").strip()

        user = users.get(username)
        if user and user["password"] == password:
            session["user"] = username
            flash(f"Welcome back, {username}!", "success")
            return redirect(url_for("predict_page"))
        else:
            flash("Invalid credentials.", "error")
            return redirect(url_for("login"))

    return render_template("login.html")


@app.route("/logout")
def logout():
    session.pop("user", None)
    flash("You have been logged out.", "info")
    return redirect(url_for("login"))


@app.route("/predict", methods=["GET", "POST"])
def predict_page():
    if "user" not in session:
        flash("Please log in first.", "error")
        return redirect(url_for("login"))

    if request.method == "POST":
        try:
            input_data = {}
            for f in features:
                val = request.form.get(f, "").strip()
                if val == "":
                    input_data[f] = np.nan
                else:
                    if f in categorical_cols:
                        input_data[f] = val
                    else:
                        input_data[f] = float(val)

            df = pd.DataFrame([input_data])

            if MODELS_LOADED:
                df[numerical_cols]   = num_imputer.transform(df[numerical_cols])
                df[categorical_cols] = cat_imputer.transform(df[categorical_cols])
                for col in categorical_cols:
                    df[col] = encoders[col].transform(df[col])
                df_scaled = scaler.transform(df)

                lr_pred  = lr.predict(df_scaled)[0]
                svm_pred = svm.predict(df_scaled)[0]

                lr_proba  = lr.predict_proba(df_scaled)[0][1] * 100 if hasattr(lr, "predict_proba")  else None
                svm_proba = svm.predict_proba(df_scaled)[0][1] * 100 if hasattr(svm, "predict_proba") else None
            else:
                # Demo mode – random result
                import random
                lr_pred  = random.randint(0, 1)
                svm_pred = random.randint(0, 1)
                lr_proba  = round(random.uniform(20, 90), 1)
                svm_proba = round(random.uniform(20, 90), 1)

            results = {
                "lr_label":  "Churn" if lr_pred  == 1 else "Stay",
                "svm_label": "Churn" if svm_pred == 1 else "Stay",
                "lr_prob":   round(lr_proba,  1) if lr_proba  is not None else "N/A",
                "svm_prob":  round(svm_proba, 1) if svm_proba is not None else "N/A",
                "lr_churn":  int(lr_pred),
                "svm_churn": int(svm_pred),
            }

            input_summary = {feature_labels.get(k, k): v for k, v in input_data.items() if not (isinstance(v, float) and np.isnan(v))}
            return render_template("result.html", results=results, summary=input_summary, username=session["user"])

        except Exception as e:
            flash(f"Prediction error: {str(e)}", "error")
            return redirect(url_for("predict_page"))

    return render_template("predict.html",
                           features=features,
                           labels=feature_labels,
                           hints=feature_hints,
                           categorical=categorical_cols,
                           username=session["user"])


# ───────────────────────────────────────────────
if __name__ == "__main__":
    app.run(debug=True)
