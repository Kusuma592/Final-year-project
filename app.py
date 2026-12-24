from app_utils.results_loader import load_metrics
import streamlit as st
from PIL import Image

st.set_page_config(
    page_title="Hybrid Quantum Classifier",
    page_icon="🛰️",
    layout="wide"
)

st.title("🛰️ Hybrid Quantum Deep Learning")

st.subheader(
    "Earth Observation Image Classification"
)

st.write(
    "Satellite image classification using "
    "fixed patch and superpixel encoding."
)

st.divider()

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Image Preview",
        "Model Comparison",
        "About Project"
    ]
)

if page == "Home":

    st.header("Project Dashboard")

    col1, col2, col3 = st.columns(3)

    col1.metric("Dataset", "SAT-6")
    col2.metric("Encoding", "SLIC")
    col3.metric("Model", "Hybrid Quantum")

    st.subheader("Project Workflow")

    st.code("""
Satellite Image
      |
Preprocessing
      |
Fixed Patch / SLIC Encoding
      |
Hybrid Quantum Model
      |
Land Cover Classification
    """)

elif page == "Image Preview":

    st.header("Image Preview")

    uploaded_file = st.file_uploader(
        "Upload Satellite Image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:

        image = Image.open(uploaded_file)

        st.image(
            image,
            caption="Uploaded Image",
            width=350
        )

        st.write("Image size:", image.size)

        st.info(
            "Preview only. Model integration "
            "is required for prediction."
        )

elif page == "Model Comparison":

    st.header("Model Performance Comparison")

    metrics = load_metrics()

    col1, col2 = st.columns(2)

    for col, key, name in [
        (col1, "baseline", "Fixed Patch"),
        (col2, "slic", "SLIC Superpixel")
    ]:

        with col:

            st.subheader(name)

            data = metrics[key]

            accuracy = data["accuracy"]

            if accuracy is not None:
                st.metric(
                    "Accuracy (%)",
                    f"{accuracy:.2f}"
                )
            else:
                st.write("Accuracy: Pending")

            st.write(
                "Training time (seconds):",
                data["training_time"]
            )

            st.write(
                "Parameters:",
                data["parameters"]
            )

elif page == "About Project":

    st.header("About Project")

    st.write("""
    This project investigates satellite image
    classification using hybrid quantum deep
    learning and superpixel encoding.
    """)

    st.subheader("Objectives")

    st.write("""
    - Preprocess SAT-6 satellite images.
    - Implement fixed patch encoding.
    - Implement SLIC superpixel encoding.
    - Train hybrid quantum models.
    - Compare classification performance.
    """)