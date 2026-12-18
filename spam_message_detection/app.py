"""Streamlit web interface for the trained Spam/Ham classifier."""
from pathlib import Path
import joblib
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "spam_classifier.joblib"

st.set_page_config(page_title="Spam Message Detector", page_icon="📩", layout="centered")


@st.cache_resource
def load_model(model_path: Path):
    return joblib.load(model_path)


def clear_text() -> None:
    st.session_state["message_input"] = ""


def main() -> None:
    st.title("Spam Message Detector")
    st.write("Enter a message below and let the machine-learning model classify it.")

    if not MODEL_PATH.exists():
        st.error(
            "Model not found. Please run train.py first to download the dataset and train the model."
        )
        return

    model = load_model(MODEL_PATH)

    if "message_input" not in st.session_state:
        st.session_state["message_input"] = ""

    message = st.text_area(
        "Your message:",
        height=180,
        key="message_input",
        placeholder="Type or paste a message here...",
    )

    col1, col2 = st.columns([1, 1])
    with col1:
        classify_clicked = st.button("Classify Message", type="primary", use_container_width=True)
    with col2:
        st.button("Clear", on_click=clear_text, use_container_width=True)

    if classify_clicked:
        cleaned_message = message.strip()
        if not cleaned_message:
            st.warning("Please enter a message first.")
            return

        prediction = model.predict([cleaned_message])[0]
        if prediction == "spam":
            st.error("SPAM — This message may be unwanted.")
        else:
            st.success("HAM — This message looks like a normal message.")

    st.caption("Educational demo: predictions are not guaranteed to be correct.")


if __name__ == "__main__":
    main()
   
