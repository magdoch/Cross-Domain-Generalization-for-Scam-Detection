from datetime import datetime
from io import BytesIO
from pathlib import Path
import html
import re

import joblib
import pandas as pd
import streamlit as st


# ==================================================
# Page configuration
# ==================================================

st.set_page_config(
    page_title="CrossGuard AI",
    page_icon="🛡️",
    layout="centered",
    initial_sidebar_state="collapsed"
)


# ==================================================
# Custom styling
# ==================================================

st.markdown(
    """
    <style>
        .stApp {
            background:
                radial-gradient(
                    circle at top left,
                    rgba(37, 99, 235, 0.10),
                    transparent 32%
                ),
                radial-gradient(
                    circle at top right,
                    rgba(14, 165, 233, 0.08),
                    transparent 28%
                );
        }

        .main-title {
            color: #2563eb;
            font-size: 2.8rem;
            font-weight: 800;
            margin-bottom: 0;
        }

        .main-subtitle {
            color: #64748b;
            font-size: 1.15rem;
            margin-top: 0.25rem;
            margin-bottom: 1.5rem;
        }

        .result-card {
            border-radius: 14px;
            padding: 1.25rem 1.4rem;
            margin: 1rem 0;
            box-shadow: 0 6px 18px rgba(15, 23, 42, 0.08);
        }

        .risk-high {
            background-color: #fef2f2;
            border-left: 6px solid #ef4444;
            color: #7f1d1d;
        }

        .risk-elevated {
            background-color: #fff7ed;
            border-left: 6px solid #f97316;
            color: #7c2d12;
        }

        .risk-moderate {
            background-color: #fffbeb;
            border-left: 6px solid #eab308;
            color: #713f12;
        }

        .risk-low {
            background-color: #f0fdf4;
            border-left: 6px solid #22c55e;
            color: #14532d;
        }

        .result-card h3 {
            margin-top: 0;
            margin-bottom: 0.5rem;
        }

        .result-card p {
            margin-bottom: 0;
        }

        .counter-short {
            color: #d97706;
            font-weight: 600;
        }

        .counter-good {
            color: #16a34a;
            font-weight: 600;
        }

        .counter-long {
            color: #2563eb;
            font-weight: 600;
        }

        .small-note {
            color: #64748b;
            font-size: 0.88rem;
        }

        div.stButton > button {
            border-radius: 10px;
            font-weight: 650;
            min-height: 2.8rem;
        }

        div[data-testid="stTextArea"] textarea {
            border-radius: 12px;
        }

        @media (max-width: 700px) {
            .main-title {
                font-size: 2.1rem;
            }

            .main-subtitle {
                font-size: 1rem;
            }

            .result-card {
                padding: 1rem;
            }
        }
    </style>
    """,
    unsafe_allow_html=True
)


# ==================================================
# Paths
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "final_lightgbm_pipeline.joblib"
)


# ==================================================
# Session state
# ==================================================

if "job_text" not in st.session_state:
    st.session_state.job_text = ""

if "last_result" not in st.session_state:
    st.session_state.last_result = None

if "history" not in st.session_state:
    st.session_state.history = []

if "uploaded_file_signature" not in st.session_state:
    st.session_state.uploaded_file_signature = None


# ==================================================
# Example text
# ==================================================

EXAMPLE_JOB_POSTING = """
We are looking for a Data Entry Assistant to work remotely from home.
No previous experience is required and training will be provided.
The successful candidate will earn up to $45 per hour and can choose
their own working schedule.

To receive the necessary equipment, selected applicants must complete
a refundable equipment payment before their first working day.
Interviews will be conducted through an online messaging application.

Please send your full name, home address, phone number and banking
information to our recruitment team immediately. Positions are limited,
so applicants should respond today.
""".strip()


# ==================================================
# Model and preprocessing
# ==================================================

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file was not found: {MODEL_PATH}"
        )

    return joblib.load(MODEL_PATH)


def clean_text(text):
    text = html.unescape(str(text))

    text = re.sub(
        r"<[^>]+>",
        " ",
        text
    )

    text = re.sub(
        r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
        " EMAILTOKEN ",
        text
    )

    text = re.sub(
        r"https?://\S+|www\.\S+",
        " URLTOKEN ",
        text
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    return text


def get_risk_information(score):
    if score >= 0.75:
        return {
            "level": "High",
            "icon": "🔴",
            "css_class": "risk-high"
        }

    if score >= 0.50:
        return {
            "level": "Elevated",
            "icon": "🟠",
            "css_class": "risk-elevated"
        }

    if score >= 0.25:
        return {
            "level": "Moderate",
            "icon": "🟡",
            "css_class": "risk-moderate"
        }

    return {
        "level": "Low",
        "icon": "🟢",
        "css_class": "risk-low"
    }


# ==================================================
# Additional visible warning patterns
# These are not SHAP explanations of the prediction.
# ==================================================

def detect_visible_warning_patterns(text):
    lowered_text = text.lower()
    patterns = []

    generic_email_pattern = (
        r"\b[\w.+-]+@"
        r"(gmail|yahoo|hotmail|outlook|aol)\."
    )

    if re.search(generic_email_pattern, lowered_text):
        patterns.append(
            "The advertisement contains a generic email address."
        )

    if re.search(
        r"https?://\S+|www\.\S+",
        lowered_text
    ):
        patterns.append(
            "The advertisement contains an external link."
        )

    payment_terms = [
        "registration fee",
        "training fee",
        "equipment fee",
        "refundable payment",
        "pay upfront",
        "send money",
        "wire transfer",
        "gift card",
        "bitcoin",
        "crypto"
    ]

    if any(term in lowered_text for term in payment_terms):
        patterns.append(
            "The text mentions an upfront payment, fee or money transfer."
        )

    urgency_terms = [
        "respond immediately",
        "apply immediately",
        "urgent",
        "limited positions",
        "act now",
        "today only"
    ]

    if any(term in lowered_text for term in urgency_terms):
        patterns.append(
            "The wording creates urgency or pressure to respond quickly."
        )

    sensitive_information_terms = [
        "banking information",
        "bank details",
        "credit card",
        "passport copy",
        "social security number",
        "identity document"
    ]

    if any(
        term in lowered_text
        for term in sensitive_information_terms
    ):
        patterns.append(
            "The advertisement asks for sensitive personal information."
        )

    unrealistic_offer_terms = [
        "no experience required",
        "easy money",
        "guaranteed income",
        "earn up to",
        "work from home"
    ]

    if sum(
        term in lowered_text
        for term in unrealistic_offer_terms
    ) >= 2:
        patterns.append(
            "The offer combines remote work or minimal requirements "
            "with unusually attractive earnings."
        )

    return patterns


# ==================================================
# File extraction
# ==================================================

def extract_uploaded_text(uploaded_file):
    suffix = Path(uploaded_file.name).suffix.lower()

    if suffix == ".txt":
        return uploaded_file.getvalue().decode(
            "utf-8",
            errors="replace"
        )

    if suffix == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as error:
            raise ImportError(
                "PDF support requires the pypdf package."
            ) from error

        reader = PdfReader(
            BytesIO(uploaded_file.getvalue())
        )

        pages = [
            page.extract_text() or ""
            for page in reader.pages
        ]

        extracted_text = "\n".join(pages).strip()

        if not extracted_text:
            raise ValueError(
                "No readable text was found in the PDF."
            )

        return extracted_text

    raise ValueError(
        "Only TXT and PDF files are supported."
    )


# ==================================================
# Button callbacks
# ==================================================

def insert_example():
    st.session_state.job_text = EXAMPLE_JOB_POSTING
    st.session_state.last_result = None
    st.session_state.uploaded_file_signature = None


def clear_current_analysis():
    st.session_state.job_text = ""
    st.session_state.last_result = None
    st.session_state.uploaded_file_signature = None


# ==================================================
# Header
# ==================================================

st.markdown(
    """
    <div class="main-title">🛡️ CrossGuard AI</div>
    <div class="main-subtitle">
        Check a job advertisement for suspicious patterns in seconds.
    </div>
    """,
    unsafe_allow_html=True
)

st.write(
    """
    Paste the complete job posting below. CrossGuard will compare its
    wording with patterns found in genuine and fraudulent job
    advertisements.
    """
)


# ==================================================
# Input controls
# ==================================================

example_column, clear_column = st.columns(2)

with example_column:
    st.button(
        "📋 Insert suspicious example",
        on_click=insert_example,
        use_container_width=True
    )

with clear_column:
    st.button(
        "🧹 Clear",
        on_click=clear_current_analysis,
        use_container_width=True
    )


uploaded_file = st.file_uploader(
    "Upload a job advertisement",
    type=["txt", "pdf"],
    help="You can upload a TXT or text-based PDF file."
)

if uploaded_file is not None:
    file_signature = (
        uploaded_file.name,
        uploaded_file.size
    )

    if (
        file_signature
        != st.session_state.uploaded_file_signature
    ):
        try:
            st.session_state.job_text = (
                extract_uploaded_text(uploaded_file)
            )

            st.session_state.last_result = None

            st.session_state.uploaded_file_signature = (
                file_signature
            )

            st.rerun()

        except Exception as error:
            st.error(
                f"The uploaded file could not be read: {error}"
            )


job_text = st.text_area(
    "Paste the job advertisement",
    height=280,
    key="job_text",
    placeholder=(
        "Include the job description, company information, "
        "salary, requirements and contact details..."
    ),
    help=(
        "The model was trained on English-language job advertisements. "
        "A complete posting gives more context than a short title."
    )
)


# ==================================================
# Word counter
# ==================================================

word_count = len(job_text.split())

if word_count == 0:
    st.markdown(
        '<span class="small-note">No text entered yet.</span>',
        unsafe_allow_html=True
    )

elif word_count < 30:
    st.markdown(
        f"""
        <span class="counter-short">
            ⚠️ {word_count} words — the text may be too short.
        </span>
        """,
        unsafe_allow_html=True
    )

elif word_count <= 300:
    st.markdown(
        f"""
        <span class="counter-good">
            ✅ {word_count} words — good amount of context.
        </span>
        """,
        unsafe_allow_html=True
    )

else:
    st.markdown(
        f"""
        <span class="counter-long">
            ℹ️ {word_count} words — long text, but still acceptable.
        </span>
        """,
        unsafe_allow_html=True
    )


analyze_button = st.button(
    "🔍 Check job posting",
    type="primary",
    use_container_width=True
)


# ==================================================
# Run prediction
# ==================================================

if analyze_button:
    if not job_text.strip():
        st.warning(
            "Please paste or upload a job advertisement first."
        )

    elif word_count < 5:
        st.warning(
            "Please enter at least a few complete sentences."
        )

    else:
        try:
            with st.spinner(
                "Analyzing the job advertisement..."
            ):
                model = load_model()

                cleaned_text = clean_text(
                    job_text
                )

                suspicion_score = float(
                    model.predict_proba(
                        [cleaned_text]
                    )[0, 1]
                )

                prediction = int(
                    suspicion_score >= 0.50
                )

                risk = get_risk_information(
                    suspicion_score
                )

                warning_patterns = (
                    detect_visible_warning_patterns(
                        job_text
                    )
                )

                result = {
                    "timestamp": datetime.now().strftime(
                        "%Y-%m-%d %H:%M"
                    ),
                    "prediction": prediction,
                    "score": suspicion_score,
                    "risk_level": risk["level"],
                    "risk_icon": risk["icon"],
                    "css_class": risk["css_class"],
                    "word_count": word_count,
                    "warning_patterns": warning_patterns,
                    "preview": (
                        job_text[:90].replace("\n", " ")
                        + ("..." if len(job_text) > 90 else "")
                    )
                }

                st.session_state.last_result = result

                st.session_state.history.insert(
                    0,
                    {
                        "Time": result["timestamp"],
                        "Risk": result["risk_level"],
                        "Suspicion score": (
                            f"{result['score']:.1%}"
                        ),
                        "Words": result["word_count"],
                        "Text preview": result["preview"]
                    }
                )

                st.session_state.history = (
                    st.session_state.history[:10]
                )

        except FileNotFoundError as error:
            st.error(
                "The trained model could not be found."
            )

            with st.expander(
                "Technical error details"
            ):
                st.code(str(error))

        except Exception as error:
            st.error(
                "The job posting could not be analyzed."
            )

            with st.expander(
                "Technical error details"
            ):
                st.code(str(error))


# ==================================================
# Persistent result
# ==================================================

result = st.session_state.last_result

if result is not None:
    st.divider()

    st.subheader("Analysis result")

    if result["prediction"] == 1:
        result_title = "⚠️ This job posting looks suspicious"
        result_description = (
            "Its wording contains patterns that the model often "
            "associates with fraudulent job advertisements."
        )
    else:
        result_title = "✅ No strong scam patterns detected"
        result_description = (
            "The model did not identify strong patterns associated "
            "with fraudulent job advertisements."
        )

    st.markdown(
        f"""
        <div class="result-card {result['css_class']}">
            <h3>{result_title}</h3>
            <p>
                Risk level:
                <b>{result['risk_icon']} {result['risk_level']}</b>
                &nbsp;·&nbsp;
                Suspicion score:
                <b>{result['score']:.0%}</b>
            </p>
            <p>{result_description}</p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.progress(
        result["score"]
    )

    st.caption(
        """
        The score measures how strongly the wording resembles
        fraudulent postings in the training data. It is not a confirmed
        probability that the employer is fraudulent.
        """
    )


    # ----------------------------------------------
    # Visible warning patterns
    # ----------------------------------------------

    if result["warning_patterns"]:
        st.markdown(
            "### Signals worth checking"
        )

        for warning in result["warning_patterns"]:
            st.warning(warning)

        st.caption(
            """
            These signals are simple text checks provided for clarity.
            They are not individual explanations generated by the
            machine-learning model.
            """
        )


    # ----------------------------------------------
    # Safety checklist
    # ----------------------------------------------

    if result["score"] >= 0.50:
        st.markdown(
            "### ✅ What to verify before applying"
        )

        checklist_items = [
            "The company has a real and independent official website.",
            "The vacancy appears on the company's official careers page.",
            "The recruiter uses the official company email domain.",
            "The employer does not request money for equipment or training.",
            "The salary and working conditions appear realistic.",
            "No banking or identity documents are requested too early."
        ]

        result_key = result["timestamp"].replace(
            " ",
            "_"
        ).replace(
            ":",
            "_"
        )

        for index, item in enumerate(checklist_items):
            st.checkbox(
                item,
                key=f"check_{result_key}_{index}"
            )


    # ----------------------------------------------
    # Downloadable report
    # ----------------------------------------------

    report_text = f"""
CrossGuard AI — Job Posting Analysis

Date: {result["timestamp"]}
Risk level: {result["risk_level"]}
Suspicion score: {result["score"]:.1%}
Text length: {result["word_count"]} words

Result:
{result_title}

Important:
This result is an indication based on wording patterns.
It is not proof that the employer or company is fraudulent.

Visible signals:
{chr(10).join("- " + item for item in result["warning_patterns"])
 if result["warning_patterns"]
 else "- No obvious rule-based warning patterns were detected."}
""".strip()

    st.download_button(
        "⬇️ Download result",
        data=report_text,
        file_name="crossguard_analysis.txt",
        mime="text/plain",
        use_container_width=True
    )


# ==================================================
# History
# ==================================================

if st.session_state.history:
    st.divider()

    with st.expander(
        "🕘 Recent checks"
    ):
        history_df = pd.DataFrame(
            st.session_state.history
        )

        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True
        )

        if st.button(
            "Clear history",
            use_container_width=True
        ):
            st.session_state.history = []
            st.rerun()


# ==================================================
# Explanation and limitations
# ==================================================

st.divider()

with st.expander("How does CrossGuard work?"):
    st.write(
        """
        CrossGuard learned from examples of genuine and fraudulent job
        advertisements. It examines the wording of a new advertisement
        and estimates how similar it is to patterns found in the
        fraudulent examples.

        A higher score means greater similarity to those patterns.
        The result is an indication, not proof of fraud.
        """
    )


with st.expander("Important limitations"):
    st.write(
        """
        - The model was trained specifically on job advertisements.
        - It works best with English-language text.
        - New or unusual scam strategies may not be detected.
        - A genuine advertisement may occasionally be flagged.
        - A low score does not guarantee that an employer is legitimate.
        """
    )


with st.expander("Technical and research details"):
    st.write(
        """
        The application uses TF-IDF text features and a tuned LightGBM
        classifier trained on the job-scam domain of DIFrauD.

        The final model achieved a deceptive-class F1 score of 0.627 on
        the independent job-scam test set.

        In the cross-domain experiment, the strongest transfer was
        observed for phishing and SMS. Performance decreased
        substantially in unrelated domains, showing that a model trained
        on job scams does not automatically learn universal indicators
        of deception.
        """
    )


# ==================================================
# Feedback
# ==================================================

st.markdown(
    """
    **Found an incorrect result?**
    [Report an issue or suggest an improvement on GitHub]
    (https://github.com/magdoch/Cross-Domain-Generalization-for-Scam-Detection/issues)
    """
)


# ==================================================
# Footer
# ==================================================

st.caption(
    """
    CrossGuard AI · Research and portfolio demonstration ·
    Always verify employers independently
    """
)