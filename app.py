import streamlit as st
import joblib
import pandas as pd
from features import add_features

st.set_page_config(page_title="Crop Recommendation", page_icon="🌾", layout="wide")

BANGLA = {
    "rice": "ধান", "maize": "ভুট্টা", "chickpea": "ছোলা", "kidneybeans": "রাজমা",
    "pigeonpeas": "অড়হর", "mothbeans": "মথ ডাল", "mungbean": "মুগ ডাল",
    "blackgram": "মাষকলাই", "lentil": "মসুর ডাল", "pomegranate": "ডালিম",
    "banana": "কলা", "mango": "আম", "grapes": "আঙুর", "watermelon": "তরমুজ",
    "muskmelon": "বাঙ্গি", "apple": "আপেল", "orange": "কমলা", "papaya": "পেঁপে",
    "coconut": "নারকেল", "cotton": "তুলা", "jute": "পাট", "coffee": "কফি",
}

EXAMPLES = {
    "Custom (nije dao)": dict(N=50, P=50, K=50, temp=25.0, hum=70.0, ph=6.5, rain=100.0),
    "Example: Rice-like": dict(N=80, P=48, K=40, temp=23.0, hum=82.0, ph=6.4, rain=236.0),
    "Example: Cotton-like": dict(N=118, P=46, K=20, temp=24.0, hum=80.0, ph=6.9, rain=80.0),
    "Example: Apple-like": dict(N=21, P=134, K=200, temp=22.6, hum=92.0, ph=5.9, rain=113.0),
}

@st.cache_resource
def load_bundle():
    return joblib.load("crop_model.pkl")

bundle = load_bundle()
model, le, features = bundle["model"], bundle["label_encoder"], bundle["features"]

st.title("🌾 Smart Crop Recommendation System")
st.caption("Mati r abohawar data diye jante paro kon fosol chash korle bhalo hobe")

tab1, tab2, tab3 = st.tabs(["🔍 Prediction", "📊 Model Performance", "ℹ️ About"])

with st.sidebar:
    st.header("Input Data")
    choice = st.selectbox("Example load koro", list(EXAMPLES.keys()))
    e = EXAMPLES[choice]
    st.subheader("Soil Nutrients")
    N = st.slider("Nitrogen (N)", 0, 140, int(e["N"]))
    P = st.slider("Phosphorus (P)", 5, 145, int(e["P"]))
    K = st.slider("Potassium (K)", 5, 205, int(e["K"]))
    st.subheader("Climate")
    temp = st.slider("Temperature (°C)", 8.0, 44.0, float(e["temp"]))
    hum = st.slider("Humidity (%)", 14.0, 100.0, float(e["hum"]))
    rain = st.slider("Rainfall (mm)", 20.0, 300.0, float(e["rain"]))
    st.subheader("Soil pH")
    ph = st.slider("pH", 3.5, 10.0, float(e["ph"]))
    go = st.button("🌱 Recommend Crop", type="primary", use_container_width=True)

with tab1:
    if go:
        row = pd.DataFrame([{"N": N, "P": P, "K": K, "temperature": temp,
                             "humidity": hum, "ph": ph, "rainfall": rain}])
        row = add_features(row)[features]
        probs = model.predict_proba(row)[0]
        order = probs.argsort()[::-1][:3]

        best = le.classes_[order[0]]
        c1, c2 = st.columns([2, 1])
        with c1:
            st.success(f"### Best crop: {best.title()} ({BANGLA.get(best, '')})")
        with c2:
            st.metric("Confidence", f"{probs[order[0]]*100:.1f}%")

        if probs[order[0]] < 0.6:
            st.warning("Model er confidence kom. Input value gulo abar check koro, ba top 3 er shathe tulona koro.")

        st.subheader("Top 3 Suggestions")
        top = pd.DataFrame({
            "Crop": [le.classes_[i].title() for i in order],
            "বাংলা": [BANGLA.get(le.classes_[i], "") for i in order],
            "Probability (%)": [round(probs[i]*100, 2) for i in order],
        })
        st.dataframe(top, hide_index=True, use_container_width=True)
        st.bar_chart(top.set_index("Crop")["Probability (%)"])

        with st.expander("Tomar input data"):
            st.write(row[["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]])
    else:
        st.info("Left sidebar e value dao, tarpor **Recommend Crop** e click koro.")

with tab2:
    m = bundle.get("test_metrics", {})
    st.subheader(f"Final model: {bundle.get('model_name', 'N/A')}")
    st.caption("Ei result unseen test set (20% data) e")
    cols = st.columns(5)
    items = [("Accuracy (%)", "Test Accuracy (%)"), ("Precision", "Precision"),
             ("Recall", "Recall"), ("F1", "F1"), ("ROC-AUC", "ROC-AUC")]
    for col, (label, key) in zip(cols, items):
        v = m.get(key)
        col.metric(label, f"{v:.4g}" if isinstance(v, (int, float)) else "N/A")
    st.write("Features used:", len(features))
    st.write(features)

with tab3:
    st.markdown("""
**Dataset:** Crop Recommendation Dataset (Kaggle), 2200 sample, 22 crop, 7 input feature.  
**Pipeline:** EDA, Feature Engineering, 8 model compare, Hyperparameter tuning, Ensemble, Evaluation.  
**Limitation:** Dataset ta Bharotiyo context er, Bangladesh er local data diye retrain korle aro bhalo hobe.  
Eta ekta academic project, real chash er age krishi officer er poramorsho nao.
""")