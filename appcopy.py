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

# SPLIT DATA
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# TRAIN MODEL
model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# FUNCTION — HANDLE UNSEEN LABELS
def safe_transform(encoder, value):
    if value not in encoder.classes_:
        encoder.classes_ = np.append(encoder.classes_, value)
    return encoder.transform([value])[0]

# -------------------------------------
# HOME PAGE
# -------------------------------------

# -------------------------------------
# HOME PAGE (✦ NEW LUXURY UI ✦)
# -------------------------------------
if page == "Home":

    st.markdown("""
        <style>
            body { background-color: white; }

            .banner {
                width: 100%;
                height: 580px;
                border-radius: 1rem;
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
                color: red;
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
                background-color: #ffffff;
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
            
            .info-card{
                padding: 0.5rem;
                border-radius: 1rem;
                box-shadow: 0px 4px 8px grey;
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
    st.write("This is the dataset used for training the model:")
    st.dataframe(df.head(20))

    st.write("### Dataset Summary")
    st.write(df.describe())

# -------------------------------------
# VISUALIZATION PAGE
# -------------------------------------
elif page == "Visualizations":
    st.title("📈 Visualizations")

    # Correlation Heatmap
    st.subheader("Heatmap — Feature Correlation")
    fig, ax = plt.subplots(figsize=(10, 5))
    plt.imshow(df.corr(), cmap="coolwarm", interpolation="nearest")
    plt.colorbar()
    plt.title("Correlation Heatmap")
    st.pyplot(fig)

    # Scatter — Mileage vs Price
    st.subheader("Mileage vs Price")
    fig2, ax2 = plt.subplots()
    ax2.scatter(df["mileage"], df["price"])
    ax2.set_xlabel("Mileage")
    ax2.set_ylabel("Price")
    st.pyplot(fig2)

    # Histogram — Price Distribution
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

    st.write("This shows how well the model predicts car prices.")

# -------------------------------------
# PREDICTION PAGE
# -------------------------------------
elif page == "Predict Price":
    st.title("🔮 Predict Car Price")

    st.write("Enter car details below:")

    # ---------------------------------------------------
    # MEGA CAR DATABASE — 15+ COMPANIES (Toyota expanded to 20 models)
    # ---------------------------------------------------

car_data = {

    "Toyota": {
            "Fortuner": {
                "2.7 Petrol": {"engine": 2.7, "hp": 164},
                "2.8 Diesel": {"engine": 2.8, "hp": 201}
            },
            "Innova Crysta": {
                "2.4 Diesel": {"engine": 2.4, "hp": 150},
                "2.0 Petrol": {"engine": 2.0, "hp": 170}
            },
            "Corolla Altis": {
                "1.8 Petrol": {"engine": 1.8, "hp": 138}
            },
            "Camry": {
                "2.5 Hybrid": {"engine": 2.5, "hp": 176}
            },
            "Land Cruiser": {
                "4.5 Diesel": {"engine": 4.5, "hp": 261},
                "3.3 Twin Turbo": {"engine": 3.3, "hp": 409}
            },
            "Hilux": {
                "2.8 Diesel": {"engine": 2.8, "hp": 204}
            },
            "Yaris": {
                "1.5 Petrol": {"engine": 1.5, "hp": 107}
            },
            "Glanza": {
                "1.2 Petrol": {"engine": 1.2, "hp": 89}
            },
            "Urban Cruiser Hyryder": {
                "1.5 Petrol": {"engine": 1.5, "hp": 103},
                "1.5 Hybrid": {"engine": 1.5, "hp": 115}
            },
            "Vios": {
                "1.5 Petrol": {"engine": 1.5, "hp": 106}
            },
            "RAV4": {
                "2.5 Hybrid": {"engine": 2.5, "hp": 219}
            },
            "Highlander": {
                "3.5 Petrol": {"engine": 3.5, "hp": 295}
            },
            "Supra": {
                "3.0 Turbo": {"engine": 3.0, "hp": 382}
            },
            "Avalon": {
                "3.5 Petrol": {"engine": 3.5, "hp": 301}
            },
            "Prius": {
                "1.8 Hybrid": {"engine": 1.8, "hp": 121}
            },
            "C-HR": {
                "1.8 Hybrid": {"engine": 1.8, "hp": 122}
            },
            "Sequoia": {
                "5.7 V8": {"engine": 5.7, "hp": 381}
            },
            "Tacoma": {
                "3.5 V6": {"engine": 3.5, "hp": 278}
            },
            "Tundra": {
                "5.7 V8": {"engine": 5.7, "hp": 381}
            },
            "Century": {
                "5.0 Hybrid V8": {"engine": 5.0, "hp": 425}
            }
        },

    "Honda": {
            "City": {
                "1.5 Petrol": {"engine": 1.5, "hp": 121},
                "1.5 Diesel": {"engine": 1.5, "hp": 100}
            },
            "Amaze": {
                "1.2 Petrol": {"engine": 1.2, "hp": 90},
                "1.5 Diesel": {"engine": 1.5, "hp": 100}
            },
            "Fit": {"1.5 Petrol": {"engine": 1.5, "hp": 130}},
            "Passport": {"3.5 V6": {"engine": 3.5, "hp": 280}},
            "Odyssey": {"3.5 V6": {"engine": 3.5, "hp": 280}},
            "Ridgeline": {"3.5 V6": {"engine": 3.5, "hp": 280}},
            "Pilot": {"3.5 V6": {"engine": 3.5, "hp": 280}},
            "HR-V": {"1.8 Petrol": {"engine": 1.8, "hp": 141}},
            "S660": {"0.66 Turbo": {"engine": 0.66, "hp": 64}},
            "CR-V": {"2.0 Petrol": {"engine": 2.0, "hp": 152}},
            "NSX": {"3.5 Hybrid": {"engine": 3.5, "hp": 573}},
            "Jazz": {"1.2 Petrol": {"engine": 1.2, "hp": 90}},
            "Element": {"2.4 Petrol": {"engine": 2.4, "hp": 166}},
            "BR-V": {"1.5 Petrol": {"engine": 1.5, "hp": 118}},
            "Freed": {"1.5 Petrol": {"engine": 1.5, "hp": 129}},
            "WR-V": {"1.2 Petrol": {"engine": 1.2, "hp": 90}},
            "Shuttle": {"1.5 Hybrid": {"engine": 1.5, "hp": 137}},
            "Accord": {"2.0 Hybrid": {"engine": 2.0, "hp": 212}},
            "StepWGN": {"2.0 Petrol": {"engine": 2.0, "hp": 150}},
            "Civic": {"1.8 Petrol": {"engine": 1.8, "hp": 140}},
            },

    "Hyundai": {
            "Creta": {
                    "1.5 Diesel": {"engine": 1.5, "hp": 116},
                    "1.4 Turbo": {"engine": 1.4, "hp": 140},
                    "1.5 Petrol": {"engine": 1.5, "hp": 115},
                     },
            "i20": {
            "1.2 Petrol": {"engine": 1.2, "hp": 83},
            "1.0 Turbo": {"engine": 1.0, "hp": 120}
                   },
            "Verna": {
            "1.5 NA": {"engine": 1.5, "hp": 115},
            "1.5 Turbo": {"engine": 1.5, "hp": 160}
            },
            "Venue": {
            "1.2 Petrol": {"engine": 1.2, "hp": 83},
            "1.0 Turbo": {"engine": 1.0, "hp": 120}
            },
            "Alcazar": {
            "2.0 Petrol": {"engine": 2.0, "hp": 159},
            "1.5 Diesel": {"engine": 1.5, "hp": 115}
            },
            "Tucson": {
            "2.0 Petrol": {"engine": 2.0, "hp": 152},
            "2.0 Diesel": {"engine": 2.0, "hp": 185}
            },
        "Elantra": {"2.0 Petrol": {"engine": 2.0, "hp": 152}},
        "Sonata": {"2.5 Petrol": {"engine": 2.5, "hp": 191}},
        "Santa Fe": {"2.5 Turbo": {"engine": 2.5, "hp": 277}},
        "Palisade": {"3.8 V6": {"engine": 3.8, "hp": 291}},
        "i10 Grand": {"1.2 Petrol": {"engine": 1.2, "hp": 83}},
        "Aura": {"1.2 Petrol": {"engine": 1.2, "hp": 83}},
        "Xcent": {"1.2 Petrol": {"engine": 1.2, "hp": 83}},
        "Getz": {"1.3 Petrol": {"engine": 1.3, "hp": 81}},
        "Kona EV": {"Electric": {"engine": 0.0, "hp": 134}},
        "Ioniq 5": {"Electric": {"engine": 0.0, "hp": 214}},
        "Staria": {"2.2 Diesel": {"engine": 2.2, "hp": 177}},
        "Matrix": {"1.6 Petrol": {"engine": 1.6, "hp": 103}},
        "Terracan": {"2.9 Diesel": {"engine": 2.9, "hp": 148}},
        "Creta EV": {"Electric": {"engine": 0.0, "hp": 138}}
         },


"Tata": {
    "Nexon": {
        "1.2 Petrol": {"engine": 1.2, "hp": 118},
        "1.5 Diesel": {"engine": 1.5, "hp": 115}
    },
    "Harrier": {"2.0 Diesel": {"engine": 2.0, "hp": 170}},
    "Safari": {"2.0 Diesel": {"engine": 2.0, "hp": 170}},
    "Punch": {"1.2 Petrol": {"engine": 1.2, "hp": 86}},
    "Altroz": {
        "1.2 Petrol": {"engine": 1.2, "hp": 86},
        "1.5 Diesel": {"engine": 1.5, "hp": 90}
    },
    "Tiago": {"1.2 Petrol": {"engine": 1.2, "hp": 86}},
    "Tigor": {"1.2 Petrol": {"engine": 1.2, "hp": 86}},
    "Hexa": {"2.2 Diesel": {"engine": 2.2, "hp": 156}},
    "Aria": {"2.2 Diesel": {"engine": 2.2, "hp": 148}},
    "Zest": {"1.2 Petrol": {"engine": 1.2, "hp": 90}},
    "Bolt": {"1.2 Petrol": {"engine": 1.2, "hp": 90}},
    "Indica": {"1.4 Diesel": {"engine": 1.4, "hp": 70}},
    "Indigo": {"1.4 Diesel": {"engine": 1.4, "hp": 70}},
    "Sumo": {"3.0 Diesel": {"engine": 3.0, "hp": 85}},
    "Sierra": {"2.0 Petrol": {"engine": 2.0, "hp": 140}},
    "Vista": {"1.3 Diesel": {"engine": 1.3, "hp": 74}},
    "Manza": {"1.3 Diesel": {"engine": 1.3, "hp": 90}},
    "Nano": {"0.6 Petrol": {"engine": 0.6, "hp": 38}},
    "Avinya EV": {"Electric": {"engine": 0.0, "hp": 202}},
    "Curvv EV": {"Electric": {"engine": 0.0, "hp": 203}}
},


"Mahindra": {
    "Scorpio-N": {
        "2.0 Petrol": {"engine": 2.0, "hp": 200},
        "2.2 Diesel": {"engine": 2.2, "hp": 172}
    },
    "XUV700": {
        "2.0 Turbo": {"engine": 2.0, "hp": 200},
        "2.2 Diesel": {"engine": 2.2, "hp": 185}
    },
    "Thar": {
        "2.0 Petrol": {"engine": 2.0, "hp": 150},
        "2.2 Diesel": {"engine": 2.2, "hp": 130}
    },
    "Bolero": {"1.5 Diesel": {"engine": 1.5, "hp": 75}},
    "Bolero Neo": {"1.5 Diesel": {"engine": 1.5, "hp": 100}},
    "XUV300": {
        "1.2 Petrol": {"engine": 1.2, "hp": 108},
        "1.5 Diesel": {"engine": 1.5, "hp": 116}
    },
    "Scorpio Classic": {"2.2 Diesel": {"engine": 2.2, "hp": 137}},
    "KUV100": {"1.2 Petrol": {"engine": 1.2, "hp": 82}},
    "Marazzo": {"1.5 Diesel": {"engine": 1.5, "hp": 123}},
    "TUV300": {"1.5 Diesel": {"engine": 1.5, "hp": 100}},
    "Xylo": {"2.2 Diesel": {"engine": 2.2, "hp": 120}},
    "Quanto": {"1.5 Diesel": {"engine": 1.5, "hp": 100}},
    "Verito": {"1.5 Diesel": {"engine": 1.5, "hp": 65}},
    "Logan": {"1.5 Diesel": {"engine": 1.5, "hp": 65}},
    "Supro": {"0.9 Diesel": {"engine": 0.9, "hp": 25}},
    "Thar Armada": {"2.5 Diesel": {"engine": 2.5, "hp": 76}},
    "Commander": {"2.5 Diesel": {"engine": 2.5, "hp": 75}},
    "BE.X Concept": {"Electric": {"engine": 0.0, "hp": 300}},
    "XUV.e8 EV": {"Electric": {"engine": 0.0, "hp": 335}},
    "Thar EV": {"Electric": {"engine": 0.0, "hp": 320}}
},


"Maruti Suzuki": {
    "Swift": {"1.2 Petrol": {"engine": 1.2, "hp": 89}},
    "Baleno": {"1.2 Petrol": {"engine": 1.2, "hp": 90}},
    "Dzire": {"1.2 Petrol": {"engine": 1.2, "hp": 89}},
    "Brezza": {"1.5 Petrol": {"engine": 1.5, "hp": 105}},
    "Grand Vitara": {
        "1.5 Petrol": {"engine": 1.5, "hp": 103},
        "1.5 Hybrid": {"engine": 1.5, "hp": 115}
    },
    "Ertiga": {"1.5 Petrol": {"engine": 1.5, "hp": 103}},
    "Fronx": {"1.0 Turbo": {"engine": 1.0, "hp": 100}},
    "Jimny": {"1.5 Petrol": {"engine": 1.5, "hp": 104}},
    "Celerio": {"1.0 Petrol": {"engine": 1.0, "hp": 67}},
    "WagonR": {"1.0 Petrol": {"engine": 1.0, "hp": 67}},
    "Alto K10": {"1.0 Petrol": {"engine": 1.0, "hp": 67}},
    "Alto 800": {"0.8 Petrol": {"engine": 0.8, "hp": 48}},
    "S-Presso": {"1.0 Petrol": {"engine": 1.0, "hp": 67}},
    "Ignis": {"1.2 Petrol": {"engine": 1.2, "hp": 83}},
    "XL6": {"1.5 Petrol": {"engine": 1.5, "hp": 103}},
    "Ciaz": {"1.5 Petrol": {"engine": 1.5, "hp": 103}},
    "Ritz": {"1.2 Petrol": {"engine": 1.2, "hp": 85}},
    "S-Cross": {"1.3 Diesel": {"engine": 1.3, "hp": 90}},
    "Kizashi": {"2.4 Petrol": {"engine": 2.4, "hp": 185}},
    "Omni": {"0.8 Petrol": {"engine": 0.8, "hp": 35}}
},


"Kia": {
    "Seltos": {
        "1.5 Petrol": {"engine": 1.5, "hp": 115},
        "1.4 Turbo": {"engine": 1.4, "hp": 138}
    },
    "Sonet": {
        "1.2 Petrol": {"engine": 1.2, "hp": 83},
        "1.0 Turbo": {"engine": 1.0, "hp": 120}
    },
    "Carens": {
        "1.5 Petrol": {"engine": 1.5, "hp": 115},
        "1.4 Turbo": {"engine": 1.4, "hp": 138}
    },
    "EV6": {"Electric": {"engine": 0.0, "hp": 325}},
    "Carnival": {"2.2 Diesel": {"engine": 2.2, "hp": 200}},
    "Sportage": {"2.0 Petrol": {"engine": 2.0, "hp": 154}},
    "Sorento": {"2.5 Petrol": {"engine": 2.5, "hp": 191}},
    "Telluride": {"3.8 V6": {"engine": 3.8, "hp": 291}},
    "Rio": {"1.2 Petrol": {"engine": 1.2, "hp": 84}},
    "Picanto": {"1.0 Petrol": {"engine": 1.0, "hp": 66}},
    "K8": {"3.5 V6": {"engine": 3.5, "hp": 300}},
    "K9": {"3.3 Turbo": {"engine": 3.3, "hp": 365}},
    "Optima": {"2.4 Petrol": {"engine": 2.4, "hp": 185}},
    "Cadenza": {"3.3 Petrol": {"engine": 3.3, "hp": 293}},
    "Stinger": {"3.3 Twin Turbo": {"engine": 3.3, "hp": 368}},
    "Pegas": {"1.4 Petrol": {"engine": 1.4, "hp": 95}},
    "Seltos EV": {"Electric": {"engine": 0.0, "hp": 201}},
    "Ray EV": {"Electric": {"engine": 0.0, "hp": 67}},
    "Soul EV": {"Electric": {"engine": 0.0, "hp": 201}},
    "EV9": {"Electric": {"engine": 0.0, "hp": 379}}
},


"Volkswagen": {
    "Polo": {
        "1.0 Petrol": {"engine": 1.0, "hp": 76},
        "1.0 TSI": {"engine": 1.0, "hp": 110}
    },
    "Virtus": {
        "1.0 TSI": {"engine": 1.0, "hp": 115},
        "1.5 TSI": {"engine": 1.5, "hp": 150}
    },
    "Taigun": {
        "1.0 TSI": {"engine": 1.0, "hp": 115},
        "1.5 TSI": {"engine": 1.5, "hp": 150}
    },
    "Vento": {"1.6 Petrol": {"engine": 1.6, "hp": 105}},
    "Golf": {
        "1.4 TSI": {"engine": 1.4, "hp": 150},
        "2.0 GTI": {"engine": 2.0, "hp": 241}
    },
    "Passat": {"2.0 TSI": {"engine": 2.0, "hp": 174}},
    "Jetta": {"1.4 TSI": {"engine": 1.4, "hp": 150}},
    "Arteon": {"2.0 Turbo": {"engine": 2.0, "hp": 268}},
    "Atlas": {"3.6 V6": {"engine": 3.6, "hp": 276}},
    "Tiguan": {"2.0 Turbo": {"engine": 2.0, "hp": 184}},
    "Amarok": {"3.0 V6": {"engine": 3.0, "hp": 255}},
    "ID.4": {"Electric": {"engine": 0.0, "hp": 201}},
    "ID.6": {"Electric": {"engine": 0.0, "hp": 225}},
    "Beetle": {"2.0 Petrol": {"engine": 2.0, "hp": 174}},
    "Scirocco": {"2.0 TSI": {"engine": 2.0, "hp": 220}},
    "Touareg": {"3.0 Diesel": {"engine": 3.0, "hp": 286}},
    "Sharan": {"2.0 Petrol": {"engine": 2.0, "hp": 177}},
    "Up!": {"1.0 Petrol": {"engine": 1.0, "hp": 75}},
    "T-Cross": {"1.0 Turbo": {"engine": 1.0, "hp": 115}},
    "ID.Buzz": {"Electric": {"engine": 0.0, "hp": 201}}
},


"Skoda": {
    "Slavia": {
        "1.0 TSI": {"engine": 1.0, "hp": 115},
        "1.5 TSI": {"engine": 1.5, "hp": 150}
    },
    "Kushaq": {
        "1.0 TSI": {"engine": 1.0, "hp": 115},
        "1.5 TSI": {"engine": 1.5, "hp": 150}
    },
    "Octavia": {"2.0 TSI": {"engine": 2.0, "hp": 190}},
    "Superb": {"2.0 TSI": {"engine": 2.0, "hp": 190}},
    "Kamiq": {"1.0 TSI": {"engine": 1.0, "hp": 110}},
    "Karoq": {"1.5 TSI": {"engine": 1.5, "hp": 148}},
    "Kodiaq": {"2.0 Turbo": {"engine": 2.0, "hp": 190}},
    "Rapid": {"1.6 Petrol": {"engine": 1.6, "hp": 105}},
    "Fabia": {"1.0 Petrol": {"engine": 1.0, "hp": 75}},
    "Scala": {"1.0 TSI": {"engine": 1.0, "hp": 109}},
    "Enyaq iV": {"Electric": {"engine": 0.0, "hp": 201}},
    "Citigo": {"1.0 Petrol": {"engine": 1.0, "hp": 75}},
    "Roomster": {"1.2 Petrol": {"engine": 1.2, "hp": 69}},
    "Yeti": {"2.0 Diesel": {"engine": 2.0, "hp": 140}},
    "Laura": {"1.9 Diesel": {"engine": 1.9, "hp": 105}},
    "Superb iV": {"1.4 Hybrid": {"engine": 1.4, "hp": 215}},
    "Felicia": {"1.3 Petrol": {"engine": 1.3, "hp": 68}},
    "Octavia RS": {"2.0 Turbo": {"engine": 2.0, "hp": 245}},
    "Praktik": {"1.2 TSI": {"engine": 1.2, "hp": 105}},
    "Vision 7S EV": {"Electric": {"engine": 0.0, "hp": 285}}
},


"BMW": {
    "3 Series": {
        "330i": {"engine": 2.0, "hp": 255},
        "M340i": {"engine": 3.0, "hp": 382}
    },
    "5 Series": {
        "530i": {"engine": 2.0, "hp": 248},
        "540i": {"engine": 3.0, "hp": 335}
    },
    "7 Series": {"740i": {"engine": 3.0, "hp": 375}},
    "X1": {"sDrive18i": {"engine": 1.5, "hp": 136}},
    "X3": {"xDrive30i": {"engine": 2.0, "hp": 248}},
    "X5": {"xDrive40i": {"engine": 3.0, "hp": 335}},
    "X7": {"xDrive40i": {"engine": 3.0, "hp": 375}},
    "M2": {"3.0 Twin Turbo": {"engine": 3.0, "hp": 453}},
    "M3": {"3.0 Twin Turbo": {"engine": 3.0, "hp": 503}},
    "M4": {"3.0 Twin Turbo": {"engine": 3.0, "hp": 503}},
    "M5": {"4.4 Twin Turbo": {"engine": 4.4, "hp": 600}},
    "Z4": {"M40i": {"engine": 3.0, "hp": 382}},
    "i4": {"eDrive40": {"engine": 0.0, "hp": 335}},
    "i7": {"xDrive60": {"engine": 0.0, "hp": 536}},
    "iX": {"xDrive50": {"engine": 0.0, "hp": 516}},
    "X6": {"xDrive40i": {"engine": 3.0, "hp": 335}},
    "X4": {"M40i": {"engine": 3.0, "hp": 382}},
    "2 Series GC": {"220i": {"engine": 2.0, "hp": 192}},
    "8 Series": {"840i": {"engine": 3.0, "hp": 335}},
    "XM": {"Hybrid V8": {"engine": 4.4, "hp": 644}}
},


"Audi": {
    "A3": {"1.4 TFSI": {"engine": 1.4, "hp": 150}},
    "A4": {"2.0 TFSI": {"engine": 2.0, "hp": 190}},
    "A6": {"2.0 TFSI": {"engine": 2.0, "hp": 245}},
    "A8": {"3.0 TFSI": {"engine": 3.0, "hp": 335}},
    "Q2": {"1.0 TFSI": {"engine": 1.0, "hp": 114}},
    "Q3": {"2.0 TFSI": {"engine": 2.0, "hp": 187}},
    "Q5": {"2.0 TFSI": {"engine": 2.0, "hp": 249}},
    "Q7": {"2.0 TFSI": {"engine": 2.0, "hp": 248}},
    "Q8": {"3.0 TFSI": {"engine": 3.0, "hp": 335}},
    "RS3": {"2.5 Turbo": {"engine": 2.5, "hp": 394}},
    "RS5": {"2.9 Twin Turbo": {"engine": 2.9, "hp": 444}},
    "RS7": {"4.0 Twin Turbo": {"engine": 4.0, "hp": 591}},
    "R8": {"5.2 V10": {"engine": 5.2, "hp": 602}},
    "TT": {"2.0 TFSI": {"engine": 2.0, "hp": 228}},
    "A1": {"1.0 Petrol": {"engine": 1.0, "hp": 95}},
    "S3": {"2.0 Turbo": {"engine": 2.0, "hp": 306}},
    "SQ5": {"3.0 Turbo": {"engine": 3.0, "hp": 349}},
    "e-tron": {"Electric": {"engine": 0.0, "hp": 355}},
    "e-tron GT": {"Electric": {"engine": 0.0, "hp": 523}},
    "Q4 e-tron": {"Electric": {"engine": 0.0, "hp": 295}}
},


"Mercedes": {
    "A-Class": {"A200": {"engine": 1.3, "hp": 163}},
    "C-Class": {
        "C200": {"engine": 1.5, "hp": 204},
        "C300d": {"engine": 2.0, "hp": 265}
    },
    "E-Class": {
        "E200": {"engine": 2.0, "hp": 197},
        "E350d": {"engine": 3.0, "hp": 286}
    },
    "S-Class": {"S450": {"engine": 3.0, "hp": 362}},
    "GLA": {"GLA200": {"engine": 1.3, "hp": 163}},
    "GLC": {"GLC300": {"engine": 2.0, "hp": 255}},
    "GLE": {"GLE300d": {"engine": 2.0, "hp": 245}},
    "GLS": {"GLS450": {"engine": 3.0, "hp": 362}},
    "G-Class": {"G63 AMG": {"engine": 4.0, "hp": 577}},
    "CLA": {"CLA200": {"engine": 1.3, "hp": 163}},
    "AMG GT": {"4.0 Turbo": {"engine": 4.0, "hp": 523}},
    "EQC": {"Electric": {"engine": 0.0, "hp": 408}},
    "EQS": {"Electric": {"engine": 0.0, "hp": 516}},
    "Maybach S680": {"6.0 V12": {"engine": 6.0, "hp": 621}},
    "V-Class": {"V220d": {"engine": 2.0, "hp": 163}},
    "GLB": {"GLB200": {"engine": 1.3, "hp": 161}},
    "AMG GLE 53": {"3.0 Turbo": {"engine": 3.0, "hp": 429}},
    "AMG C43": {"2.0 Turbo": {"engine": 2.0, "hp": 402}},
    "SL Class": {"SL55": {"engine": 4.0, "hp": 469}},
    "AMG GT Black Series": {"4.0 Biturbo": {"engine": 4.0, "hp": 720}}
},


"Ford": {
    "EcoSport": {
        "1.5 Petrol": {"engine": 1.5, "hp": 122},
        "1.5 Diesel": {"engine": 1.5, "hp": 100}
    },
    "Endeavour": {"2.0 Diesel": {"engine": 2.0, "hp": 168}},
    "Figo": {"1.2 Petrol": {"engine": 1.2, "hp": 96}},
    "Aspire": {"1.2 Petrol": {"engine": 1.2, "hp": 96}},
    "Mustang": {"5.0 V8": {"engine": 5.0, "hp": 450}},
    "Ranger": {"2.0 Turbo": {"engine": 2.0, "hp": 210}},
    "Bronco": {"2.7 Turbo": {"engine": 2.7, "hp": 310}},
    "Explorer": {"3.0 Turbo": {"engine": 3.0, "hp": 400}},
    "F-150": {"5.0 V8": {"engine": 5.0, "hp": 400}},
    "Expedition": {"3.5 Turbo": {"engine": 3.5, "hp": 380}},
    "Focus": {"1.5 EcoBoost": {"engine": 1.5, "hp": 150}},
    "Fusion": {"2.5 Petrol": {"engine": 2.5, "hp": 175}},
    "Taurus": {"3.5 Petrol": {"engine": 3.5, "hp": 288}},
    "Everest": {"2.0 Turbo": {"engine": 2.0, "hp": 210}},
    "Maverick": {"2.0 Turbo": {"engine": 2.0, "hp": 250}},
    "Edge": {"2.7 Turbo": {"engine": 2.7, "hp": 335}},
    "Transit": {"3.5 Turbo": {"engine": 3.5, "hp": 310}},
    "GT": {"3.5 Twin Turbo": {"engine": 3.5, "hp": 660}},
    "Kuga": {"1.5 Turbo": {"engine": 1.5, "hp": 180}},
    "Fiesta": {"1.0 EcoBoost": {"engine": 1.0, "hp": 125}}
},


"Nissan": {
    "Magnite": {
        "1.0 NA": {"engine": 1.0, "hp": 72},
        "1.0 Turbo": {"engine": 1.0, "hp": 98}
    },
    "Kicks": {"1.3 Turbo": {"engine": 1.3, "hp": 156}},
    "X-Trail": {"2.5 Petrol": {"engine": 2.5, "hp": 170}},
    "Patrol": {"5.6 V8": {"engine": 5.6, "hp": 400}},
    "Altima": {"2.5 Petrol": {"engine": 2.5, "hp": 188}},
    "Sentra": {"2.0 Petrol": {"engine": 2.0, "hp": 149}},
    "Versa": {"1.6 Petrol": {"engine": 1.6, "hp": 122}},
    "GT-R": {"3.8 Twin Turbo": {"engine": 3.8, "hp": 565}},
    "Leaf": {"Electric": {"engine": 0.0, "hp": 147}},
    "Rogue": {"2.5 Petrol": {"engine": 2.5, "hp": 181}},
    "Murano": {"3.5 Petrol": {"engine": 3.5, "hp": 260}},
    "Frontier": {"3.8 Petrol": {"engine": 3.8, "hp": 310}},
    "Titan": {"5.6 V8": {"engine": 5.6, "hp": 400}},
    "Ariya EV": {"Electric": {"engine": 0.0, "hp": 385}},
    "Qashqai": {"1.3 Turbo": {"engine": 1.3, "hp": 158}},
    "Juke": {"1.0 Turbo": {"engine": 1.0, "hp": 117}},
    "370Z": {"3.7 Petrol": {"engine": 3.7, "hp": 332}},
    "Maxima": {"3.5 Petrol": {"engine": 3.5, "hp": 300}},
    "Note": {"1.2 Hybrid": {"engine": 1.2, "hp": 116}},
    "Terra": {"2.5 Diesel": {"engine": 2.5, "hp": 190}}
},


"Renault": {
    "Kwid": {"1.0 Petrol": {"engine": 1.0, "hp": 68}},
    "Triber": {"1.0 Petrol": {"engine": 1.0, "hp": 72}},
    "Kiger": {
        "1.0 Petrol": {"engine": 1.0, "hp": 72},
        "1.0 Turbo": {"engine": 1.0, "hp": 100}
    },
    "Duster": {
        "1.5 Petrol": {"engine": 1.5, "hp": 106},
        "1.3 Turbo": {"engine": 1.3, "hp": 154}
    },
    "Captur": {"1.5 Petrol": {"engine": 1.5, "hp": 105}},
    "Lodgy": {"1.5 Diesel": {"engine": 1.5, "hp": 85}},
    "Fluence": {"2.0 Petrol": {"engine": 2.0, "hp": 140}},
    "Scala": {"1.5 Petrol": {"engine": 1.5, "hp": 99}},
    "Pulse": {"1.2 Petrol": {"engine": 1.2, "hp": 75}},
    "Koleos": {"2.5 Petrol": {"engine": 2.5, "hp": 170}},
    "Talisman": {"1.6 Turbo": {"engine": 1.6, "hp": 200}},
    "Megane": {"1.3 Turbo": {"engine": 1.3, "hp": 160}},
    "Arkana": {"1.3 Turbo": {"engine": 1.3, "hp": 155}},
    "Zoe": {"Electric": {"engine": 0.0, "hp": 135}},
    "Clio": {"1.0 Petrol": {"engine": 1.0, "hp": 90}},
    "Symbioz": {"1.6 Hybrid": {"engine": 1.6, "hp": 200}},
    "Modus": {"1.2 Petrol": {"engine": 1.2, "hp": 75}},
    "Wind": {"1.2 Petrol": {"engine": 1.2, "hp": 100}},
    "Espace": {"2.0 Petrol": {"engine": 2.0, "hp": 200}},
    "Master": {"2.3 Diesel": {"engine": 2.3, "hp": 135}}
},


"Jeep": {
    "Compass": {
        "1.4 Turbo": {"engine": 1.4, "hp": 160},
        "2.0 Diesel": {"engine": 2.0, "hp": 170}
    },
    "Wrangler": {"3.6 Petrol": {"engine": 3.6, "hp": 285}},
    "Grand Cherokee": {"3.6 Petrol": {"engine": 3.6, "hp": 293}},
    "Meridian": {"2.0 Diesel": {"engine": 2.0, "hp": 170}},
    "Cherokee": {"2.4 Petrol": {"engine": 2.4, "hp": 180}},
    "Renegade": {"1.4 Turbo": {"engine": 1.4, "hp": 160}},
    "Gladiator": {"3.6 Petrol": {"engine": 3.6, "hp": 285}},
    "Patriot": {"2.4 Petrol": {"engine": 2.4, "hp": 172}},
    "Compass Trailhawk": {"2.0 Diesel": {"engine": 2.0, "hp": 170}},
    "Commander": {"2.0 Diesel": {"engine": 2.0, "hp": 170}},
    "Liberty": {"3.7 Petrol": {"engine": 3.7, "hp": 210}},
    "Wagoneer": {"5.7 V8": {"engine": 5.7, "hp": 392}},
    "Grand Wagoneer": {"6.4 V8": {"engine": 6.4, "hp": 471}},
    "Avenger EV": {"Electric": {"engine": 0.0, "hp": 156}},
    "Wrangler Rubicon": {"3.6 Petrol": {"engine": 3.6, "hp": 285}},
    "Wrangler 392": {"6.4 V8": {"engine": 6.4, "hp": 470}},
    "Renegade Trailhawk": {"1.4 Turbo": {"engine": 1.4, "hp": 170}},
    "Cherokee X": {"2.4 Petrol": {"engine": 2.4, "hp": 180}},
    "Compass Hybrid": {"1.3 Hybrid": {"engine": 1.3, "hp": 240}},
    "Wrangler EV": {"Electric": {"engine": 0.0, "hp": 285}}
}

    }

# -------------------------------
# STEP 1 — SELECT COMPANY
# -------------------------------
company_options = ["Select"] + list(car_data.keys())
company = st.selectbox("Select Car Company", company_options)

# -------------------------------
# STEP 2 — SELECT MODEL
# -------------------------------
model_options = ["Select"]
if company != "Select":
    model_options += list(car_data[company].keys())

model_name = st.selectbox("Select Car Model", model_options)

# -------------------------------
# STEP 3 — SELECT VARIANT
# -------------------------------
variant = None
if company != "Select" and model_name != "Select":
    variant = st.selectbox("Select Variant", list(car_data[company][model_name].keys()))

# -------------------------------
# STEP 4 — SHOW SPECS (SAFE)
# -------------------------------
if company != "Select" and model_name != "Select" and variant:
    specs = car_data[company][model_name][variant]
    engine_size = specs["engine"]
    horsepower = specs["hp"]
    st.info(f"Engine Size: **{engine_size} L**, Horsepower: **{horsepower} HP**")

    # ---------------------------------------------------
    # OTHER INPUTS
    # ---------------------------------------------------
year = st.number_input("Year", min_value=1980, max_value=2025, value=2020)

mileage = st.number_input(
        "Mileage (km/l)",
        min_value=0,
        max_value=40,     # Maximum mileage = 40
        value=15
    )

    # ---------------------------------------------------
    # PREDICT BUTTON
    # ---------------------------------------------------
if st.button("Predict Price"):

        # Use existing encoders & model from top of your file
        make_encoded = safe_transform(le_make, company)
        model_encoded = safe_transform(le_model, model_name)

        input_df = pd.DataFrame({
            "make": [make_encoded],
            "model": [model_encoded],
            "year": [year],
            "engine_size": [engine_size],
            "horsepower": [horsepower],
            "mileage": [mileage]
        })

        predicted_price = model.predict(input_df)[0]

        st.success(f"### 💰 Estimated Price: ₹{predicted_price:,.2f}")
