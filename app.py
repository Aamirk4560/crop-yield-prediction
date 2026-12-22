import pandas as pd
import streamlit as st

from llm import LLMError, ask
from model import DATA_FILE, FEATURES, TARGET, predict, prepare, train_model

st.set_page_config(page_title="Crop Yield Prediction", page_icon="🌾", layout="wide")


@st.cache_resource
def get_model():
    return train_model()


st.title("🌾 Crop Yield Prediction")
st.write("Predict crop yield from field conditions and get advice on how to improve it.")

with st.sidebar:
    st.header("Data")
    uploaded = st.file_uploader("Upload a CSV file", type="csv")
    st.caption("Without a file, the app uses the sample dataset.")
    st.write("Required columns:")
    st.code("\n".join(FEATURES))

try:
    data = prepare(pd.read_csv(uploaded or DATA_FILE))
except (ValueError, pd.errors.ParserError) as error:
    st.error(str(error))
    st.stop()

predictions = predict(get_model(), data)
st.subheader("Predictions")
st.dataframe(pd.concat([predictions.round(1), data], axis=1), height=250)

row = st.number_input("Row to analyse", 0, len(data) - 1, 0)
field = data.loc[row]
left, right = st.columns(2)
left.metric("Predicted yield", f"{predictions[row]:,.0f} kg/ha")
if TARGET in data.columns and pd.notna(field[TARGET]):
    right.metric("Recorded yield", f"{field[TARGET]:,.0f} kg/ha")

if st.button("Get recommendations", type="primary"):
    details = "\n".join(f"- {label}: {field[column]:g}" for column, label in FEATURES.items())
    prompt = (
        f"A field has these conditions:\n{details}\n"
        f"A regression model predicts a yield of {predictions[row]:.0f} kg/ha.\n\n"
        "Explain what is limiting the yield, recommend practical improvements, "
        "and name the main risks. Do not invent measurements that are not listed."
    )
    try:
        with st.spinner("Writing recommendations..."):
            st.markdown(ask(prompt))
    except LLMError as error:
        st.error(str(error))
