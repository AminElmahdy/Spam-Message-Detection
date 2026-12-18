"""Streamlit web interface for the trained Spam/Ham classifier."""
from pathlib import Path
import joblib
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "spam_classifier.joblib"

SAMPLE_SPAM = (
    "URGENT! You have won a FREE $1,000 gift card. "
    "Click http://bit.ly/claim-now immediately to claim your prize!"
)
SAMPLE_HAM = (
    "Hey, are we still meeting at 5 PM near the library to review the project notes?"
)

st.set_page_config(page_title="Spam Message Detector", page_icon="📩", layout="centered")

# تحسين وضوح الأزرار في الثيم الداكن والفاتح
st.markdown(
    """
    <style>
    div.stButton > button[kind="primary"] {
        background-color: #d92d20;
        color: #ffffff;
        border: none;
        font-weight: 600;
    }
    div.stButton > button[kind="primary"]:hover {
        background-color: #b42318;
        color: #ffffff;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model(model_path: Path):
    return joblib.load(model_path)


def set_sample(text: str) -> None:
    st.session_state["message_input"] = text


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

    # أزرار تجارب سريعة
    st.caption("Quick samples:")
    s_col1, s_col2 = st.columns(2)
    with s_col1:
        st.button("Sample Spam", on_click=set_sample, args=(SAMPLE_SPAM,), use_container_width=True)
    with s_col2:
        st.button("Sample Ham", on_click=set_sample, args=(SAMPLE_HAM,), use_container_width=True)

    message = st.text_area(
        "Your message:",
        height=180,
        key="message_input",
        placeholder="Type or paste a message here...",
    )

    col1, col2 = st.columns([2, 1])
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

        confidence_text = ""
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba([cleaned_message])[0]
            classes = list(getattr(model, "classes_", []))
            if str(prediction) in [str(c) for c in classes]:
                idx = [str(c) for c in classes].index(str(prediction))
                confidence_text = f" (Confidence: {probs[idx] * 100:.1f}%)"

        if str(prediction).lower() == "spam":
            st.error(f"SPAM — This message may be unwanted.{confidence_text}")
        else:
            st.success(f"HAM — This message looks like a normal message.{confidence_text}")

    st.caption("Educational demo: predictions are not guaranteed to be correct.")


if __name__ == "__main__":
    main()
