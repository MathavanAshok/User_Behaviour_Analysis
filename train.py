# train_model_fixed.py

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
import pickle

# Load dataset
data = pd.read_csv("ecommerce_customer_churn_dataset.csv")

target = "Churned"

# Separate categorical & numerical columns
categorical_cols = ["Gender", "Country", "City", "Signup_Quarter"]
numerical_cols = [col for col in data.columns if col not in categorical_cols + [target]]

# 🔧 Handle missing values
num_imputer = SimpleImputer(strategy="mean")
cat_imputer = SimpleImputer(strategy="most_frequent")

data[numerical_cols] = num_imputer.fit_transform(data[numerical_cols])
data[categorical_cols] = cat_imputer.fit_transform(data[categorical_cols])

# 🔤 Encode categorical
le_dict = {}
for col in categorical_cols:
    le = LabelEncoder()
    data[col] = le.fit_transform(data[col])
    le_dict[col] = le

# Split
X = data.drop(target, axis=1)
y = data[target]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 📏 Scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 🤖 Models
lr = LogisticRegression(max_iter=1000)
svm = SVC()

lr.fit(X_train, y_train)
svm.fit(X_train, y_train)

# 📊 Accuracy
print("Logistic Regression Accuracy:", accuracy_score(y_test, lr.predict(X_test)))
print("SVM Accuracy:", accuracy_score(y_test, svm.predict(X_test)))

# 💾 Save everything
pickle.dump(lr, open("lr_model.pkl", "wb"))
pickle.dump(svm, open("svm_model.pkl", "wb"))
pickle.dump(scaler, open("scaler.pkl", "wb"))
pickle.dump(le_dict, open("encoders.pkl", "wb"))
pickle.dump(num_imputer, open("num_imputer.pkl", "wb"))
pickle.dump(cat_imputer, open("cat_imputer.pkl", "wb"))

print("✅ Fixed! Model trained successfully without NaN issue")