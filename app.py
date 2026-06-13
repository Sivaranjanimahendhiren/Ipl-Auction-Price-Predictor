import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
import plotly.graph_objects as go
import os

# ------------------------------------------------
# PAGE CONFIG
# ------------------------------------------------
st.set_page_config(
    page_title="IPL Auction Predictor 🇮🇳",
    page_icon="🏏",
    layout="wide"
)

# ------------------------------------------------
# CUSTOM CSS (IPL + INDIA THEME)
# ------------------------------------------------
st.markdown("""
<style>

.main {
    background-color: #0E1117;
}

.big-font {
    font-size:42px;
    font-weight:bold;
    text-align:center;
    color:#FFD700;
}

.subtitle {
    font-size:18px;
    text-align:center;
    color:#ffffff;
}

/* Player cards */
.player-card {
    text-align:center;
    padding:10px;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #FF9933, white, #138808);
}

</style>
""", unsafe_allow_html=True)

# ------------------------------------------------
# LOAD DATA
# ------------------------------------------------
df = pd.read_csv("data/indian_cricketers_auction_dataset_250.csv")
model_results = pd.read_csv("model_results.csv")
classification_results = pd.read_csv("classification_results.csv")

# ------------------------------------------------
# LOAD MODELS
# ------------------------------------------------
linear_model = joblib.load("models/linear_regression.pkl")
decision_tree_model = joblib.load("models/decision_tree.pkl")
random_forest_model = joblib.load("models/random_forest.pkl")
xgboost_model = joblib.load("models/xgboost.pkl")
xgb_classifier = joblib.load("models/XGBoostClassifier.pkl")
label_encoder = joblib.load("models/label_encoder.pkl")

# ------------------------------------------------
# SIDEBAR
# ------------------------------------------------
st.sidebar.title("🏏 IPL Auction System 🇮🇳")

page = st.sidebar.radio(
    "Navigation",
    ["🏠 Dashboard", "🎯 Predict Player", "📊 Analytics", "📁 Dataset"]
)

# ------------------------------------------------
# PLAYER IMAGE FUNCTION
# ------------------------------------------------
def show_player_image(name):
    key = name.lower().replace(" ", "")
    paths = [
        f"assets/{key}.jpg",
        f"assets/{key}.png",
        "assets/a1.jpg"
    ]

    for p in paths:
        if os.path.exists(p):
            st.image(p, width=250)
            return

# ------------------------------------------------
# DASHBOARD (UPDATED WITH PLAYER STRIP + CHART)
# ------------------------------------------------
if page == "🏠 Dashboard":

    st.markdown('<p class="big-font">🏏 IPL AUCTION AI 🇮🇳</p>', unsafe_allow_html=True)
    st.markdown('<p class="subtitle">Indian Premier League Player Value Intelligence</p>', unsafe_allow_html=True)

    st.divider()

    # TOP PLAYERS STRIP (a1.jpg to a5.jpg)
    st.subheader("🔥 Featured Players")
     
    cols = st.columns(5)
    images = ["assets/a1.jpg", "assets/a2.jpg", "assets/a3.jpg", "assets/a4.jpg", "assets/a5.jpg"]

    for i, col in enumerate(cols):
        with col:
            if os.path.exists(images[i]):
                st.image(images[i], use_container_width=True)
            else:
                st.image("assets/a1.jpg", use_container_width=True)

    st.divider()

    # METRICS
    col1, col2, col3 = st.columns(3)
    col1.metric("Models Used", "4 Regression + 1 Classifier")
    col2.metric("Dataset Size", len(df))
    col3.metric("Players", df.shape[0])

    st.divider()

    # TOP AUCTIONED PLAYERS CHART
    st.subheader("💰 Top Auctioned Players")

    top_players = df.sort_values("Final_Auction_Price_Cr", ascending=False).head(10)

    fig = px.bar(
        top_players,
        x="Final_Auction_Price_Cr",
        y="Player_Name" if "Player_Name" in df.columns else df.index,
        orientation="h",
        title="Highest Auctioned Players"
    )

    st.plotly_chart(fig, use_container_width=True)

# ------------------------------------------------
# PREDICT PAGE (UNCHANGED - EXACT WORKING VERSION)
# ------------------------------------------------
elif page == "🎯 Predict Player":

    st.markdown('<p class="big-font">🏏 IPL AI Auction Predictor</p>', unsafe_allow_html=True)
    st.markdown('<p class="subtitle">Predict the auction value of any Indian cricketer</p>', unsafe_allow_html=True)

    st.divider()

    st.subheader("📋 Player Information")

    col1, col2, col3 = st.columns(3)

    with col1:
        player_name = st.text_input("Player Name", "Virat Kohli")
        gender = st.selectbox("Gender", ["Men", "Women"])
        role = st.selectbox("Role", ["Batsman", "Bowler", "All-rounder", "Wicketkeeper"])

    with col2:
        age = st.slider("Age", 18, 40, 28)
        matches = st.number_input("Matches", 0, 500, 100)
        runs = st.number_input("Runs", 0, 15000, 3000)

    with col3:
        wickets = st.number_input("Wickets", 0, 500, 50)
        strike_rate = st.number_input("Strike Rate", 50.0, 250.0, 145.0)
        economy = st.number_input("Economy", 0.0, 15.0, 7.5)

    st.divider()

    st.subheader("📊 Advanced Statistics")

    c1, c2, c3 = st.columns(3)

    with c1:
        batting_style = st.selectbox("Batting Style", ["Right-hand Bat", "Left-hand Bat"])
        batting_average = st.number_input("Batting Average", 0.0, 100.0, 35.0)

    with c2:
        bowling_style = st.selectbox("Bowling Style", ["Fast", "Medium", "Off Spin", "Leg Spin", "None"])
        bowling_average = st.number_input("Bowling Average", 0.0, 100.0, 25.0)

    with c3:
        catches = st.number_input("Catches", 0, 200, 30)
        stumpings = st.number_input("Stumpings", 0, 100, 0)

    caps = st.slider("International Caps", 0, 300, 50)
    previous_price = st.number_input("Previous Auction Price (Cr)", 0.0, 50.0, 2.0)
    base_price = st.number_input("Base Price (Cr)", 0.0, 10.0, 1.0)
    recent_form = st.slider("Recent Form Score", 0, 100, 85)

    # ------------------------------------------------
    # PREDICT BUTTON (FIXED - ONLY ONCE)
    # ------------------------------------------------
    if st.button("🚀 Predict Auction Value"):

        player = pd.DataFrame([{
            "Gender": gender,
            "Age": age,
            "Country": "India",
            "Role": role,
            "Batting_Style": batting_style,
            "Bowling_Style": bowling_style,
            "Matches": matches,
            "Runs": runs,
            "Batting_Average": batting_average,
            "Strike_Rate": strike_rate,
            "Wickets": wickets,
            "Bowling_Average": bowling_average,
            "Economy": economy,
            "Catches": catches,
            "Stumpings": stumpings,
            "International_Caps": caps,
            "Previous_Auction_Price_Cr": previous_price,
            "Base_Price_Cr": base_price,
            "Recent_Form_Score": recent_form
        }])

        lr = float(linear_model.predict(player)[0])
        dt = float(decision_tree_model.predict(player)[0])
        rf = float(random_forest_model.predict(player)[0])
        xgb = float(xgboost_model.predict(player)[0])

        tier = label_encoder.inverse_transform(
            xgb_classifier.predict(player)
        )[0]

        st.success(f"🏆 {player_name} | ₹ {xgb:.2f} Cr")
        st.info(f"🎯 Tier: {tier}")

        if xgb >= 10:
            st.success("🔥 Elite Player")
        elif xgb >= 5:
            st.warning("⭐ Mid Tier Player")
        else:
            st.info("💡 Budget Player")

        fig = px.bar(
            x=["LR", "DT", "RF", "XGB"],
            y=[lr, dt, rf, xgb],
            title="Model Comparison"
        )
        st.plotly_chart(fig, use_container_width=True)

        show_player_image(player_name)

# ------------------------------------------------
# ANALYTICS PAGE (UNCHANGED + CLEAN)
# ------------------------------------------------
elif page == "📊 Analytics":

    st.markdown('<p class="big-font">📊 MODEL ANALYTICS</p>', unsafe_allow_html=True)

    st.subheader("Regression Performance")

    fig = px.bar(model_results, x="Model", y="R2", title="Model Accuracy")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Classification Results")
    st.dataframe(classification_results, use_container_width=True)

    st.subheader("Auction Distribution")
    fig2 = px.histogram(df, x="Final_Auction_Price_Cr")
    st.plotly_chart(fig2, use_container_width=True)

# ------------------------------------------------
# DATASET PAGE (CLEAN + ENHANCED)
# ------------------------------------------------
elif page == "📁 Dataset":

    st.markdown('<p class="big-font">📁 DATASET VIEW 🇮🇳</p>', unsafe_allow_html=True)

    st.subheader("Preview")
    st.dataframe(df.head(), use_container_width=True)

    st.subheader("Dataset Info")

    col1, col2, col3 = st.columns(3)
    col1.metric("Rows", df.shape[0])
    col2.metric("Columns", df.shape[1])
    col3.metric("Memory", f"{df.memory_usage().sum()/1024:.2f} KB")

    st.subheader("Important Features")
    st.write([
        "Gender", "Country", "Role",
        "Batting_Style", "Bowling_Style"
    ])

    st.dataframe(df[["Gender","Country","Role","Batting_Style","Bowling_Style"]], use_container_width=True)

# ------------------------------------------------
# FOOTER
# ------------------------------------------------
st.divider()
st.caption("🇮🇳 IPL Auction AI System • Streamlit • ML • XGBoost")