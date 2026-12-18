
import streamlit as st
from ultralytics import YOLO
from pathlib import Path
from PIL import Image
import tempfile
import io
import hashlib


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="PotholeAI | Detection System",
    page_icon="🚧",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>
    .stApp {
        background-color: #0E1117;
    }

    [data-testid="stHeader"] {
        background-color: transparent;
    }

    [data-testid="stSidebar"] {
        display: none;
    }

    .block-container {
        max-width: 1200px;
        padding-top: 2.5rem;
        padding-bottom: 2rem;
    }

    .hero {
        text-align: center;
        padding: 35px 20px 28px 20px;
    }

    .hero-icon {
        font-size: 2.8rem;
        margin-bottom: 8px;
    }

    .hero-title {
        color: #F8FAFC;
        font-size: 2.8rem;
        font-weight: 800;
        letter-spacing: -1.5px;
        margin: 0;
    }

    .hero-subtitle {
        color: #94A3B8;
        font-size: 1.05rem;
        margin-top: 12px;
        line-height: 1.7;
    }

    .hero-tag {
        display: inline-block;
        background: #172554;
        color: #93C5FD;
        border: 1px solid #1E40AF;
        border-radius: 20px;
        padding: 6px 15px;
        font-size: 0.78rem;
        font-weight: 600;
        margin-bottom: 16px;
    }

    .section-heading {
        color: #E2E8F0;
        font-size: 1.3rem;
        font-weight: 700;
        margin-bottom: 5px;
    }

    .section-description {
        color: #94A3B8;
        font-size: 0.9rem;
        margin-bottom: 18px;
    }

    .stApp [data-testid="stFileUploader"] {
        background-color: #151B26;
        border: 1px dashed #475569;
        border-radius: 12px;
        padding: 18px;
    }

    div[data-testid="stMetric"] {
        background-color: #151B26;
        border: 1px solid #263244;
        padding: 17px;
        border-radius: 12px;
    }

    div[data-testid="stMetricLabel"] {
        color: #94A3B8;
    }

    div[data-testid="stMetricValue"] {
        color: #F1F5F9;
    }

    div.stButton > button[kind="primary"] {
        background-color: #2563EB;
        border: none;
        border-radius: 9px;
        font-weight: 650;
        min-height: 46px;
    }

    div.stButton > button[kind="primary"]:hover {
        background-color: #1D4ED8;
        border: none;
    }

    div[data-testid="stDownloadButton"] button {
        border-radius: 9px;
        min-height: 44px;
    }

    .model-info {
        background-color: #151B26;
        border: 1px solid #263244;
        border-radius: 12px;
        padding: 20px 24px;
        color: #CBD5E1;
    }

    .model-info-title {
        font-size: 1rem;
        font-weight: 700;
        color: #F1F5F9;
        margin-bottom: 10px;
    }

    .model-info p {
        color: #94A3B8;
        font-size: 0.9rem;
        margin-bottom: 5px;
    }

    hr {
        border-color: #263244;
        margin-top: 25px;
        margin-bottom: 25px;
    }

    footer {
        visibility: hidden;
    }
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# MODEL CONFIGURATION
# --------------------------------------------------

MODEL_PATH = (
    Path(__file__).resolve().parent.parent
    / "runs"
    / "pothole_yolo11n_v1"
    / "weights"
    / "best.pt"
)


@st.cache_resource
def load_model():
    return YOLO(str(MODEL_PATH))


# --------------------------------------------------
# LANDING PAGE
# --------------------------------------------------

left, center, right = st.columns([1, 3, 1])

with center:
    st.markdown(
        "<h1 style='text-align:center; font-size:2.8rem;'>"
        "🚧 PotholeAI"
        "</h1>",
        unsafe_allow_html=True
    )

    st.markdown(
        "<p style='text-align:center; color:#94A3B8; "
        "font-size:1.05rem;'>"
        "AI-Powered Road Damage Detection"
        "</p>",
        unsafe_allow_html=True
    )

    st.markdown(
        "<p style='text-align:center; color:#94A3B8;'>"
        "Detect potholes in road images using a custom-trained "
        "YOLO11n model. Upload an image, adjust the confidence "
        "threshold, and visualize the detection results."
        "</p>",
        unsafe_allow_html=True
    )

st.divider()


# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

if not MODEL_PATH.is_file():
    st.error(f"Trained model checkpoint not found: {MODEL_PATH}")
    st.stop()

try:
    with st.spinner("Initializing detection model..."):
        model = load_model()

except Exception as e:
    st.error(f"Unable to load the trained model: {e}")
    st.stop()


# --------------------------------------------------
# IMAGE UPLOAD
# --------------------------------------------------

st.markdown(
    '<div class="section-heading">Analyze a Road Image</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="section-description">'
    'Upload a road image to identify potholes and visualize the predictions.'
    '</div>',
    unsafe_allow_html=True
)

with st.container(border=True):

    uploaded_file = st.file_uploader(
        "Choose an image",
        type=["jpg", "jpeg", "png"],
        help="Supported formats: JPG, JPEG and PNG."
    )

    if uploaded_file is not None:

        try:
            image = Image.open(
                io.BytesIO(uploaded_file.getvalue())
            ).convert("RGB")

        except Exception:
            st.error(
                "Unable to read this image. "
                "Please upload a valid JPG or PNG file."
            )
            st.stop()

        st.caption(
            f"Image dimensions: {image.width} × {image.height} pixels"
        )

        st.image(
            image,
            use_container_width=True
        )

        st.divider()

        confidence = st.slider(
            "Detection Confidence Threshold",
            min_value=0.10,
            max_value=1.00,
            value=0.25,
            step=0.05,
            help="Adjust the minimum confidence required for a detection."
        )

        st.caption(
            "Increase the threshold to filter out lower-confidence predictions."
        )

        detect_button = st.button(
            "🔍  Detect Potholes",
            type="primary",
            use_container_width=True
        )

    else:
        confidence = 0.25
        detect_button = False
        st.caption("Supported formats: JPG, JPEG and PNG")


# --------------------------------------------------
# INFERENCE
# --------------------------------------------------

if uploaded_file is not None:

    image_bytes = uploaded_file.getvalue()

    current_key = hashlib.sha256(
        image_bytes + str(confidence).encode()
    ).hexdigest()

    if detect_button:

        with st.spinner("Analyzing road image..."):

            temp_path = None

            try:
                with tempfile.NamedTemporaryFile(
                    suffix=".jpg",
                    delete=False
                ) as temp:

                    temp_path = temp.name
                    image.save(temp_path, format="JPEG")

                results = model.predict(
                    source=temp_path,
                    conf=confidence,
                    imgsz=640,
                    verbose=False
                )

                result = results[0]

                annotated_array = result.plot()

                annotated_image = Image.fromarray(
                    annotated_array[:, :, ::-1]
                )

                detection_scores = [
                    float(box.conf[0])
                    for box in result.boxes
                ]

                detection_count = len(detection_scores)

                st.session_state["pothole_results"] = {
                    "key": current_key,
                    "annotated_image": annotated_image,
                    "detection_scores": detection_scores,
                    "detection_count": detection_count
                }

            except Exception as e:

                st.error(f"Prediction failed: {e}")

                st.session_state.pop(
                    "pothole_results",
                    None
                )

            finally:

                if temp_path and Path(temp_path).exists():
                    Path(temp_path).unlink(missing_ok=True)


    # --------------------------------------------------
    # DETECTION RESULTS
    # --------------------------------------------------

    saved_results = st.session_state.get("pothole_results")

    if (
        saved_results is not None
        and saved_results["key"] == current_key
    ):

        annotated_image = saved_results["annotated_image"]
        detection_scores = saved_results["detection_scores"]
        detection_count = saved_results["detection_count"]

        st.divider()

        st.markdown(
            '<div class="section-heading">Detection Results</div>',
            unsafe_allow_html=True
        )

        st.markdown(
            '<div class="section-description">'
            'Visualized pothole predictions from the trained model.'
            '</div>',
            unsafe_allow_html=True
        )

        average_confidence = (
            sum(detection_scores) / detection_count
            if detection_count > 0 else 0
        )

        metric1, metric2, metric3 = st.columns(3)

        with metric1:
            st.metric(
                "Potholes Detected",
                detection_count
            )

        with metric2:
            st.metric(
                "Average Confidence",
                f"{average_confidence:.1%}"
            )

        with metric3:
            st.metric(
                "Confidence Threshold",
                f"{confidence:.0%}"
            )

        st.write("")

        st.markdown("#### Image Comparison")

        col1, col2 = st.columns(2, gap="large")

        with col1:
            st.markdown("**Original Image**")

            st.image(
                image,
                use_container_width=True
            )

        with col2:
            st.markdown("**Detected Potholes**")

            st.image(
                annotated_image,
                use_container_width=True
            )

        st.write("")

        if detection_count > 0:

            with st.container(border=True):

                st.markdown("#### Detection Details")

                st.caption(
                    f"{detection_count} pothole(s) detected."
                )

                for i, score in enumerate(
                    detection_scores,
                    start=1
                ):

                    st.markdown(
                        f"**Pothole {i}** — {score:.1%} confidence"
                    )

                    st.progress(score)

        else:

            st.info(
                "No potholes detected at this confidence threshold."
            )

        image_buffer = io.BytesIO()

        annotated_image.save(
            image_buffer,
            format="PNG"
        )

        st.download_button(
            "⬇️ Download Annotated Image",
            data=image_buffer.getvalue(),
            file_name="pothole_detection.png",
            mime="image/png",
            use_container_width=True
        )

    elif saved_results is not None:

        st.info(
            "The image or confidence threshold has changed. "
            "Run detection again to update the results."
        )



# --------------------------------------------------
# PROJECT INFORMATION
# --------------------------------------------------

st.divider()

with st.container(border=True):

    st.markdown("### About This Project")

    st.write(
        "PotholeAI is a computer vision project that uses "
        "a custom-trained YOLO11n model to detect potholes "
        "in road images."
    )

    st.markdown("**Model:** YOLO11n")
    st.markdown("**Approach:** Transfer Learning")

# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown("""
<div style="
    text-align: center;
    color: #64748B;
    padding: 25px 0 5px 0;
    font-size: 0.82rem;
">
    PotholeAI · YOLO11n Pothole Detection Project
</div>
""", unsafe_allow_html=True)
