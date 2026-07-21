# app.py

import tkinter as tk
import numpy as np
import pandas as pd
import pickle

# ================= LOAD TRAINED FILES =================
lr = pickle.load(open("lr_model.pkl", "rb"))
svm = pickle.load(open("svm_model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))
encoders = pickle.load(open("encoders.pkl", "rb"))
num_imputer = pickle.load(open("num_imputer.pkl", "rb"))
cat_imputer = pickle.load(open("cat_imputer.pkl", "rb"))

# ================= FEATURES =================
categorical_cols = ["Gender", "Country", "City", "Signup_Quarter"]

features = [
    "Age","Gender","Country","City","Membership_Years",
    "Login_Frequency","Session_Duration_Avg","Pages_Per_Session",
    "Cart_Abandonment_Rate","Wishlist_Items","Total_Purchases",
    "Average_Order_Value","Days_Since_Last_Purchase",
    "Discount_Usage_Rate","Returns_Rate","Email_Open_Rate",
    "Customer_Service_Calls","Product_Reviews_Written",
    "Social_Media_Engagement_Score","Mobile_App_Usage",
    "Payment_Method_Diversity","Lifetime_Value",
    "Credit_Balance","Signup_Quarter"
]

numerical_cols = [col for col in features if col not in categorical_cols]

# ================= UI SETUP =================
root = tk.Tk()
root.title("Customer Churn Prediction")
root.geometry("500x800")

entries = {}

# Create input fields
for i, feature in enumerate(features):
    tk.Label(root, text=feature).grid(row=i, column=0, padx=5, pady=3, sticky="w")
    entry = tk.Entry(root, width=25)
    entry.grid(row=i, column=1, padx=5, pady=3)
    entries[feature] = entry

# ================= PREDICTION FUNCTION =================
def predict():
    try:
        input_data = {}

        for f in features:
            val = entries[f].get()

            # Handle empty values
            if val == "":
                input_data[f] = np.nan
            else:
                if f in categorical_cols:
                    input_data[f] = val
                else:
                    input_data[f] = float(val)

        # Convert to DataFrame
        df = pd.DataFrame([input_data])

        # 🔧 Handle missing values
        df[numerical_cols] = num_imputer.transform(df[numerical_cols])
        df[categorical_cols] = cat_imputer.transform(df[categorical_cols])

        # 🔤 Encode categorical
        for col in categorical_cols:
            df[col] = encoders[col].transform(df[col])

        # 📏 Scale
        df_scaled = scaler.transform(df)

        # 🤖 Predictions
        lr_pred = lr.predict(df_scaled)[0]
        svm_pred = svm.predict(df_scaled)[0]

        # 📊 Output
        result = f"""
Logistic Regression: {'Churn' if lr_pred==1 else 'Stay'}
SVM: {'Churn' if svm_pred==1 else 'Stay'}
        """

        result_label.config(text=result)

    except Exception as e:
        result_label.config(text=f"Error: {str(e)}")

# ================= BUTTON =================
tk.Button(root, text="Predict", command=predict, bg="green", fg="white").grid(
    row=len(features), column=0, columnspan=2, pady=10
)

# ================= RESULT =================
result_label = tk.Label(root, text="", font=("Arial", 12))
result_label.grid(row=len(features)+1, column=0, columnspan=2)

# ================= RUN =================
root.mainloop()