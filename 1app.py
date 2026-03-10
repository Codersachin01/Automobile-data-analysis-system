import streamlit as st 
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error


# -------------------------------------
# PAGE CONFIG
# -------------------------------------
st.set_page_config(
    page_title="Car Price Prediction",
    page_icon="🚗",
    layout="wide"
)

# -------------------------------------
# LOAD DATASET
# -------------------------------------
df = pd.read_csv("AUTOMOBILE.CSV.xls")

st.sidebar.header("📊 Project Navigation")
page = st.sidebar.selectbox(
    "Choose Section",
    ["Home", "Dataset", "Visualizations", "Model Performance", "Predict Price"]
)

# -------------------------------------
# LABEL ENCODING
# -------------------------------------
le_make = LabelEncoder()
le_model = LabelEncoder()

df["make"] = le_make.fit_transform(df["make"])
df["model"] = le_model.fit_transform(df["model"])

# FEATURES & TARGET
X = df[["make", "model", "year", "engine_size", "horsepower", "mileage"]]
y = df["price"]

# TRAIN-TEST SPLIT
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# TRAIN MODEL
model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)


# HANDLE UNSEEN LABELS
def safe_transform(encoder, value):
    if value not in encoder.classes_:
        encoder.classes_ = np.append(encoder.classes_, value)
    return encoder.transform([value])[0]



# -------------------------------------
# HOME PAGE ( NEW UI )
# -------------------------------------
if page == "Home":

    st.markdown("""
        <style>
            body { background-color: white; }

            .banner {
                width: 100%;
                height: 380px;
                border-radius: 20px;
                overflow: hidden;
                box-shadow: 0px 4px 12px rgba(0,0,0,0.15);
                margin-bottom: 40px;
            }
            .banner img {
                width: 100%;
                height: 100%;
                object-fit: cover;
            }

            .title-box {
                text-align: center;
                margin-top: 10px;
            }
            .title-box h1 {
                font-size: 50px;
                font-weight: 900;
                color: #1a1a1a;
            }
            .title-box p {
                font-size: 20px;
                color: #555;
                margin-top: -10px;
            }

            .feature-container {
                display: flex;
                justify-content: center;
                gap: 40px;
                margin-top: 40px;
            }

            .card {
                width: 290px;
                padding: 25px;
                border-radius: 15px;
                background-color: #fffff;
                text-align: center;
                border: 1px solid #e5e5e5;
                box-shadow: 0px 4px 8px rgba(0,0,0,0.08);
                transition: 0.3s;
            }
            .card:hover {
                transform: translateY(-8px);
                box-shadow: 0px 8px 16px rgba(0,0,0,0.15);
            }

            .card h3 {
                font-size: 25px;
                margin-bottom: 10px;
            }
            .card p {
                color: #777;
                font-size: 15px;
            }

            .card-btn {
                margin-top: 20px;
                display: inline-block;
                padding: 12px 22px;
                font-size: 18px;
                background-color: #007bff;
                color: white;
                border-radius: 10px;
                text-decoration: none;
                transition: 0.3s;
            }
            .card-btn:hover {
                background-color: #0056c9;
            }
        </style>
    """, unsafe_allow_html=True)

    # Banner Image
    st.markdown("""
        <div class="banner">
            <img src="https://images.pexels.com/photos/358070/pexels-photo-358070.jpeg">
        </div>
    """, unsafe_allow_html=True)

    # Title
    st.markdown("""
        <div class="title-box">
            <h1>Find the True Value of Any Car</h1>
            <p>Accurate ML-based price prediction for used cars</p>
        </div>
    """, unsafe_allow_html=True)

    # Cards
    # Highlight Cards Section
    st.markdown("### 🌟 Why Use This App?")

    colA, colB, colC = st.columns(3)

    with colA:
        st.markdown("""
            <div class="info-card">
                <div class="info-title">⚡ Fast & Accurate</div>
                <p class="info-desc">Price estimation within milliseconds using trained ML models.</p>
            </div>
        """, unsafe_allow_html=True)

    with colB:
        st.markdown("""
            <div class="info-card">
                <div class="info-title">📊 Real Dataset</div>
                <p class="info-desc">Trained on a detailed automobile dataset with real-world features.</p>
            </div>
        """, unsafe_allow_html=True)

    with colC:
        st.markdown("""
            <div class="info-card">
                <div class="info-title">🎯 Easy to Use</div>
                <p class="info-desc">Clean UI, simple inputs & instant price predictions.</p>
            </div>
        """, unsafe_allow_html=True)

    st.write("")
   

    # Footer
    st.markdown("""
        <div class="footer">
            © 2025 Car Price Predictor — Built with ❤️ using Streamlit & Machine Learning.
        </div>
    """, unsafe_allow_html=True)


# -------------------------------------
# DATASET PAGE
# -------------------------------------
elif page == "Dataset":
    st.title("📂 Dataset Preview")
    st.write("Here is the dataset used for model training:")
    st.dataframe(df.head(20))

    st.write("### Summary")
    st.write(df.describe())    


# -------------------------------------
# VISUALIZATION PAGE
# -------------------------------------
elif page == "Visualizations":
    st.title("📈 Visualizations")

    st.subheader("Correlation Heatmap")
    fig, ax = plt.subplots(figsize=(10, 5))
    plt.imshow(df.corr(), cmap="coolwarm", interpolation="nearest")
    plt.colorbar()
    plt.title("Correlation Heatmap")
    st.pyplot(fig)

    st.subheader("Mileage vs Price")
    fig2, ax2 = plt.subplots()
    ax2.scatter(df["mileage"], df["price"])
    ax2.set_xlabel("Mileage")
    ax2.set_ylabel("Price")
    st.pyplot(fig2)

    st.subheader("Price Distribution")
    fig3, ax3 = plt.subplots()
    ax3.hist(df["price"], bins=20)
    st.pyplot(fig3)


# -------------------------------------
# MODEL PERFORMANCE PAGE
# -------------------------------------
elif page == "Model Performance":
    st.title("🤖 Model Evaluation Results")

    st.write(f"### R² Score: **{r2_score(y_test, y_pred):.2f}**")
    st.write(f"### Mean Squared Error: **{mean_squared_error(y_test, y_pred):.2f}**")


# -------------------------------------
# PREDICTION PAGE
# -------------------------------------
elif page == "Predict Price":
    st.title("🔮 Predict Car Price")

    st.write("Enter car details below:")

    col1, col2 = st.columns(2)

    with col1:
        make = st.text_input("Car Company (e.g., Toyota)")
        year = st.number_input("Year", min_value=1980, max_value=2025, value=2020)
        horsepower = st.number_input("Horsepower", min_value=40, max_value=800, value=120)

    with col2:
        model_name = st.text_input("Car Model (e.g., Corolla)")
        engine_size = st.number_input("Engine Size (L)", min_value=0.5, max_value=8.0, value=1.5)
        mileage = st.number_input("Mileage (km)", min_value=0, max_value=400000, value=20000)

    if st.button("Predict Price"):
        make_enc = safe_transform(le_make, make)
        model_enc = safe_transform(le_model, model_name)

        input_df = pd.DataFrame({
            "make": [make_enc],
            "model": [model_enc],
            "year": [year],
            "engine_size": [engine_size],
            "horsepower": [horsepower],
            "mileage": [mileage]
        })

        price = model.predict(input_df)[0]

        st.success(f"### 💰 Estimated Price: ₹{price:,.2f}")