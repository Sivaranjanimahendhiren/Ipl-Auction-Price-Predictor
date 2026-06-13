import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, LabelEncoder

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error,
    accuracy_score
)

df = pd.read_csv(
    "data/indian_cricketers_auction_dataset_250.csv"
)

df["Bowling_Style"] = df["Bowling_Style"].fillna("None")

def tier(price):
    if price < 5:
        return "Low"
    elif price < 10:
        return "Medium"
    else:
        return "High"

df["Tier"] = df["Final_Auction_Price_Cr"].apply(tier)

X = df.drop(
    columns=[
        "Player_Name",
        "Final_Auction_Price_Cr",
        "Tier"
    ]
)

y_reg = df["Final_Auction_Price_Cr"]
y_cls = df["Tier"]

categorical = [
    "Gender",
    "Country",
    "Role",
    "Batting_Style",
    "Bowling_Style"
]

numerical = [c for c in X.columns if c not in categorical]

preprocessor = ColumnTransformer(
    transformers=[
        (
            "cat",
            OneHotEncoder(handle_unknown="ignore"),
            categorical
        ),
        (
            "num",
            "passthrough",
            numerical
        )
    ]
)

X_train,X_test,y_train,y_test = train_test_split(
    X,
    y_reg,
    test_size=0.2,
    random_state=42
)

models = {
    "Linear Regression":
        LinearRegression(),

    "Decision Tree":
        DecisionTreeRegressor(
            max_depth=5,
            random_state=42
        ),

    "Random Forest":
        RandomForestRegressor(
            n_estimators=300,
            random_state=42
        ),

    "XGBoost":
        XGBRegressor(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=6,
            random_state=42,
            objective="reg:squarederror"
        )
}

results = []

for name,model in models.items():

    pipe = Pipeline([
        ("prep",preprocessor),
        ("model",model)
    ])

    pipe.fit(X_train,y_train)

    pred = pipe.predict(X_test)

    r2 = r2_score(y_test,pred)
    mae = mean_absolute_error(y_test,pred)
    rmse = mean_squared_error(
        y_test,
        pred
    ) ** 0.5

    results.append(
        [name,r2,mae,rmse]
    )

    filename = (
        name.lower()
        .replace(" ","_")
        + ".pkl"
    )

    joblib.dump(
        pipe,
        f"models/{filename}"
    )

reg_results = pd.DataFrame(
    results,
    columns=[
        "Model",
        "R2",
        "MAE",
        "RMSE"
    ]
)

reg_results.to_csv(
    "model_results.csv",
    index=False
)

print(reg_results)

encoder = LabelEncoder()

y_cls_enc = encoder.fit_transform(
    y_cls
)

X_train,X_test,y_train,y_test = train_test_split(
    X,
    y_cls_enc,
    test_size=0.2,
    random_state=42
)

classifiers = {
    "RandomForestClassifier":
        RandomForestClassifier(
            n_estimators=300,
            random_state=42
        ),

    "XGBoostClassifier":
        XGBClassifier(
            n_estimators=300,
            max_depth=5,
            random_state=42
        )
}

cls_results = []

for name,clf in classifiers.items():

    pipe = Pipeline([
        ("prep",preprocessor),
        ("model",clf)
    ])

    pipe.fit(
        X_train,
        y_train
    )

    pred = pipe.predict(X_test)

    acc = accuracy_score(
        y_test,
        pred
    )

    cls_results.append(
        [name,acc]
    )

    joblib.dump(
        pipe,
        f"models/{name}.pkl"
    )

cls_df = pd.DataFrame(
    cls_results,
    columns=[
        "Model",
        "Accuracy"
    ]
)

cls_df.to_csv(
    "classification_results.csv",
    index=False
)

joblib.dump(
    encoder,
    "models/label_encoder.pkl"
)

print(cls_df)

print("Training Complete")