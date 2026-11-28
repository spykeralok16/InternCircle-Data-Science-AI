from pathlib import Path
import joblib, pandas as pd, streamlit as st
st.set_page_config(page_title="ML Classifier Demo",layout="wide")
st.title("Interactive Decision Tree Classifier")
st.warning("Educational demonstration only. Not a medical diagnostic tool.")
model_path=Path(__file__).resolve().parents[1]/"04_ml_classifier"/"artifacts"/"decision_tree_model.joblib"
@st.cache_resource
def load():
    return joblib.load(model_path) if model_path.exists() else None
bundle=load()
if bundle is None:
    st.error("Model not found. Run Project 04 training script and include the artifact.")
    st.stop()
vals={}
st.sidebar.header("Input features")
for f in bundle["feature_names"]:
    vals[f]=st.sidebar.number_input(f,value=float(bundle["defaults"][f]),format="%.5f")
X=pd.DataFrame([vals],columns=bundle["feature_names"])
st.dataframe(X,use_container_width=True)
if st.button("Predict"):
    pred=int(bundle["model"].predict(X)[0]); probs=bundle["model"].predict_proba(X)[0]
    st.metric("Predicted class",bundle["target_names"][pred].title())
    st.bar_chart(pd.Series(probs,index=bundle["target_names"]))
