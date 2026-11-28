
import streamlit as st
import torch
import joblib
import json
import pandas as pd
import io

from pathlib import Path
from PIL import Image
from transformers import AutoImageProcessor, AutoModel


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="AI Vision | Image Detection",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# ==========================================
# 2. CUSTOM CSS
# ==========================================

st.markdown("""
<style>
.stApp {
    background-color: #0d1117;
    color: #f1f5f9;
}

.brand {
    font-size: 25px;
    font-weight: 800;
    color: #ffffff;
    letter-spacing: 2px;
}

.brand span {
    color: #38bdf8;
}

.status {
    color: #38bdf8;
    font-size: 14px;
}

.hero {
    background: linear-gradient(135deg, #151e30, #102c46);
    border: 1px solid #263b55;
    border-radius: 16px;
    padding: 40px;
    margin: 20px 0;
}

.hero-tag {
    color: #38bdf8;
    font-size: 13px;
    font-weight: bold;
    letter-spacing: 3px;
}

.hero-title {
    font-size: 42px;
    font-weight: 800;
    line-height: 1.3;
    margin: 20px 0;
    color: white;
}

.hero-title span {
    color: #38bdf8;
}

.hero-description,
.section-description {
    color: #aab8ca;
    font-size: 16px;
    line-height: 1.7;
}

.section-heading {
    font-size: 22px;
    font-weight: 700;
    margin-top: 20px;
    color: #f1f5f9;
}

.info-card {
    background: #171f2c;
    border: 1px solid #263b55;
    border-radius: 12px;
    padding: 22px;
}

.info-card h3 {
    color: #38bdf8;
}

.footer {
    text-align: center;
    padding: 30px;
    color: #94a3b8;
}

.result-real {
    background: #103b2c;
    border: 1px solid #22c55e;
    border-radius: 12px;
    padding: 25px;
    color: #86efac;
}

.result-ai {
    background: #451d27;
    border: 1px solid #ef4444;
    border-radius: 12px;
    padding: 25px;
    color: #fca5a5;
}

.result-subtitle {
    font-size: 15px;
}
</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. PROJECT HEADER
# ==========================================

header_left, header_right = st.columns([3, 1])

with header_left:
    st.markdown(
        '<div class="brand">AI <span>VISION</span></div>',
        unsafe_allow_html=True
    )

with header_right:
    st.markdown(
        '<div style="text-align:right;padding-top:7px;">'
        '<span class="status">● SYSTEM READY</span>'
        '</div>',
        unsafe_allow_html=True
    )



# ==========================================
# 4. HERO SECTION
# ==========================================

st.html("""
<div class="hero">
    <div class="hero-tag">
        INTELLIGENT IMAGE ANALYSIS
    </div>

    <div class="hero-title">
        Discover What's <span>Real.</span><br>
        Detect What's AI.
    </div>

    <div class="hero-description">
        An intelligent image detection system that uses
        DINOv2 feature extraction and Machine Learning
        algorithms to distinguish authentic images
        from AI-generated content.
    </div>
</div>
""")


# ==========================================
# 5. LOAD PROJECT ARTIFACTS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
ARTIFACT_DIR = BASE_DIR / "artifacts"

CLASSIFIER_PATH = ARTIFACT_DIR / "best_classifier.joblib"
METADATA_PATH = ARTIFACT_DIR / "model_metadata.json"
COMPARISON_PATH = ARTIFACT_DIR / "model_comparison.csv"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@st.cache_resource
def load_artifacts():

    classifier = joblib.load(CLASSIFIER_PATH)

    processor = AutoImageProcessor.from_pretrained(
        "facebook/dinov2-small"
    )

    feature_model = AutoModel.from_pretrained(
        "facebook/dinov2-small"
    ).to(DEVICE)

    feature_model.eval()

    with open(METADATA_PATH, "r") as f:
        metadata = json.load(f)

    return classifier, processor, feature_model, metadata


# Check required files

if not ARTIFACT_DIR.exists():
    st.error("Artifacts folder not found!")
    st.stop()

if not CLASSIFIER_PATH.exists():
    st.error("Trained classifier not found!")
    st.stop()

if not METADATA_PATH.exists():
    st.error("Model metadata not found!")
    st.stop()


try:
    classifier, processor, feature_model, metadata = load_artifacts()

except Exception as e:
    st.error(f"Unable to load project models: {e}")
    st.stop()


# ==========================================
# 6. IMAGE UPLOAD SECTION
# ==========================================

st.markdown(
    '<div class="section-heading">01. Upload Your Image</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="section-description">'
    'Select an image from your device to begin the detection process.'
    '</div>',
    unsafe_allow_html=True
)

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png", "webp"],
    help="Supported formats: JPG, JPEG, PNG and WEBP"
)


# ==========================================
# 7. FEATURE EXTRACTION
# ==========================================

def extract_features(image):

    image = image.convert("RGB")

    inputs = processor(
        images=image,
        return_tensors="pt"
    )

    inputs = {
        key: value.to(DEVICE)
        for key, value in inputs.items()
    }

    feature_model.eval()

    with torch.inference_mode():

        outputs = feature_model(**inputs)

        # DINOv2 CLS token
        embedding = (
            outputs.last_hidden_state[:, 0, :]
            .cpu()
            .numpy()
        )

    return embedding


# ==========================================
# 8. PREDICTION FUNCTION
# ==========================================

def predict_image(image):

    embedding = extract_features(image)

    prediction = int(
        classifier.predict(embedding)[0]
    )

    if prediction == 0:
        label = "Real Image"
    else:
        label = "AI-Generated Image"

    confidence = None

    if hasattr(classifier, "predict_proba"):

        probabilities = classifier.predict_proba(embedding)[0]

        classes = list(classifier.classes_)
        class_index = classes.index(prediction)

        confidence = float(probabilities[class_index])

    return label, confidence


# ==========================================
# 9. IMAGE PREVIEW AND ANALYSIS
# ==========================================

if uploaded_file is not None:

    try:

        image_bytes = uploaded_file.getvalue()

        image = Image.open(
            io.BytesIO(image_bytes)
        ).convert("RGB")

        # Identify the current upload
        upload_signature = (
            uploaded_file.name,
            len(image_bytes)
        )

        col1, col2 = st.columns([1, 1], gap="large")

        with col1:

            st.markdown(
                '<div class="section-heading">Image Preview</div>',
                unsafe_allow_html=True
            )

            st.image(
                image,
                caption=uploaded_file.name,
                use_container_width=True
            )

            st.caption(
                f"Image dimensions: {image.width} × {image.height}"
            )

        with col2:

            st.markdown(
                '<div class="section-heading">Image Analysis</div>',
                unsafe_allow_html=True
            )

            with st.container(border=True):

                st.markdown(
                    "**Ready for Detection**"
                )

                st.write(
                    "Our AI detection pipeline will analyze "
                    "your image using DINOv2 and the trained classifier."
                )

                analyze_button = st.button(
                    "🔍  Analyze Image",
                    use_container_width=True,
                    type="primary"
                )

                if analyze_button:

                    with st.spinner(
                        "Extracting features and analyzing image..."
                    ):

                        label, confidence = predict_image(image)

                    st.session_state["prediction_result"] = {
                        "signature": upload_signature,
                        "label": label,
                        "confidence": confidence
                    }

        # Display result only for the currently uploaded image

        result = st.session_state.get("prediction_result")

        if (
            result is not None
            and result["signature"] == upload_signature
        ):

            st.divider()

            st.markdown(
                '<div class="section-heading">02. Detection Result</div>',
                unsafe_allow_html=True
            )

            if result["label"] == "Real Image":

                st.markdown("""
                <div class="result-real">
                    <h2>✓ REAL IMAGE</h2>
                    <div class="result-subtitle">
                        The model classified this image as authentic.
                    </div>
                </div>
                """, unsafe_allow_html=True)

            else:

                st.markdown("""
                <div class="result-ai">
                    <h2>✦ AI-GENERATED IMAGE</h2>
                    <div class="result-subtitle">
                        The model classified this image as AI-generated.
                    </div>
                </div>
                """, unsafe_allow_html=True)

            st.write("")

            result_col1, result_col2 = st.columns(2)

            with result_col1:

                st.metric(
                    "Predicted Category",
                    result["label"]
                )

            with result_col2:

                if result["confidence"] is not None:

                    st.metric(
                        "Predicted Class Probability",
                        f'{result["confidence"] * 100:.2f}%'
                    )

                else:

                    st.metric(
                        "Predicted Class Probability",
                        "Not available"
                    )

            st.caption(
                "The displayed probability is the classifier's "
                "predicted-class probability, not a guarantee of correctness."
            )

    except Exception as e:

        st.error(f"Unable to process image: {e}")


else:

    st.markdown("""
    <div class="info-card">
        <h3>📁 Ready to Analyze?</h3>
        <p>
            Upload an image using the upload section above.
            Your image will be displayed here before detection.
        </p>
    </div>
    """, unsafe_allow_html=True)


# ==========================================
# 10. MODEL INFORMATION
# ==========================================

st.divider()

st.markdown(
    '<div class="section-heading">03. About the Detection Model</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="section-description">'
    'Technical information about the models powering this application.'
    '</div>',
    unsafe_allow_html=True
)

info1, info2, info3 = st.columns(3)

with info1:

    st.markdown(f"""
    <div class="info-card">
        <h3>DINOv2-Small</h3>
        <p>Pretrained Vision Transformer used for image feature extraction.</p>
    </div>
    """, unsafe_allow_html=True)

with info2:

    st.markdown(f"""
    <div class="info-card">
        <h3>{metadata["embedding_dimension"]}</h3>
        <p>Dimensional image embedding extracted from the CLS token.</p>
    </div>
    """, unsafe_allow_html=True)

with info3:

    st.markdown(f"""
    <div class="info-card">
        <h3>2 Classes</h3>
        <p>Classification categories: Real and AI-Generated.</p>
    </div>
    """, unsafe_allow_html=True)


# ==========================================
# 11. MODEL COMPARISON
# ==========================================

st.divider()

st.markdown(
    '<div class="section-heading">04. Model Performance Comparison</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="section-description">'
    'Explore the evaluation results of the five machine learning algorithms.'
    '</div>',
    unsafe_allow_html=True
)

if COMPARISON_PATH.exists():

    comparison = pd.read_csv(COMPARISON_PATH)

    with st.expander("📊 View Model Comparison Table"):

        st.dataframe(
            comparison.style.format({
                col: "{:.4f}"
                for col in comparison.select_dtypes(
                    include="number"
                ).columns
            }),
            use_container_width=True,
            hide_index=True
        )

else:

    st.info("Model comparison file is not available.")


# ==========================================
# 12. PROJECT FOOTER
# ==========================================

st.divider()


st.markdown("""
<div style="
    background-color: #101B30;
    padding: 22px;
    border-radius: 12px;
    text-align: center;
    margin-top: 50px;
    border-top: 1px solid #263957;
">
    <p style="
        color: #AAB8CC;
        font-size: 14px;
        margin: 0;
    ">
        AI VISION | AI-Generated Image Detection
    </p>
    <p style="
        color: #71839D;
        font-size: 12px;
        margin-top: 8px;
    ">
        Powered by DINOv2 and Machine Learning
    </p>
</div>
""", unsafe_allow_html=True)

