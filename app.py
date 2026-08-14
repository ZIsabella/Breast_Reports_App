# app.py

import tempfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

import streamlit as st

from agent_engine import MedicalImagingAgent
from config import (
    ENV_LOADED,
    ENV_ERROR,
    GAPGPT_API_KEY,
    GAPGPT_MODEL,
    SUPPORTED_IMAGE_EXT,
    SUPPORTED_DICOM_EXT,
    MAX_IMAGES_PER_PATIENT,
    MIN_IMAGES_PER_PATIENT,
)
from utils import (
    generate_pdf_report,
    is_supported_content,
    load_image_from_file,
)


ALLOWED_EXTENSIONS = list(
    dict.fromkeys(
        SUPPORTED_IMAGE_EXT + SUPPORTED_DICOM_EXT
    )
)


# ============================================================================
# Section 1: Session State
# ============================================================================

def init_session_state() -> None:
    """Initializes Streamlit session state variables."""
    defaults = {
        "analysis_result": None,
        "patient_ready": False,
        "pf_first": "",
        "pf_last": "",
        "pf_phone": "",
        "pf_nid": "",
        "image_reports": [],
        "aggregate_report": "",
        "uploaded_paths": [],
        "uploader_key": 0,
    }

    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


# ============================================================================
# Section 2: Sidebar
# ============================================================================

def render_sidebar() -> None:
    """Renders the application sidebar."""
    with st.sidebar:
        st.title("Configuration")

        st.markdown("---")

        st.markdown(
            """
            <div style="text-align: justify;">
                <strong>Breast Imaging Mode</strong><br>
                Optimized for mammography, breast ultrasound,
                and breast MRI analysis.
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("---")

        if not ENV_LOADED:
            st.error(ENV_ERROR or "Unable to load .env file.")
        elif not GAPGPT_API_KEY:
            st.error(
                "GAPGPT_API_KEY in .env file is missing or empty."
            )
        else:
            st.success("GapGPT configuration loaded from .env")
            st.caption(f"Model: {GAPGPT_MODEL}")

        st.divider()

        st.markdown(
            """
            <div style="
                text-align: justify;
                background-color: #f0f7ff;
                padding: 10px;
                border-radius: 5px;
                border-left: 4px solid #4CAF50;
            ">
                <strong>Educational Use Only</strong><br>
                This application is intended for educational
                and research use.
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("<br>", unsafe_allow_html=True)

        st.markdown(
            """
            <div style="
                text-align: justify;
                background-color: #fff3cd;
                padding: 10px;
                border-radius: 5px;
                border-left: 4px solid #ffc107;
            ">
                <strong>Medical Disclaimer</strong><br>
                This software is not a diagnostic system. All results
                must be reviewed by a qualified healthcare professional.
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("<br>", unsafe_allow_html=True)

        supported_formats = ", ".join(
            extension.upper()
            for extension in ALLOWED_EXTENSIONS
        )

        st.markdown(
            f"""
            <div style="text-align: justify; color: #666; font-size: 0.9em;">
                <strong>Supported formats:</strong>
                {supported_formats}<br>
                Files without extensions are also checked by content.
            </div>
            """,
            unsafe_allow_html=True,
        )


# ============================================================================
# Section 3: Patient Information
# ============================================================================

def build_patient_info(
    first_name: str,
    last_name: str,
    phone: str,
    national_id: str,
) -> Dict[str, str]:
    """Builds a patient information dictionary."""
    info: Dict[str, str] = {}

    first_name = first_name.strip()
    last_name = last_name.strip()
    phone = phone.strip()
    national_id = national_id.strip()

    full_name = " ".join(
        value for value in (first_name, last_name)
        if value
    )

    if full_name:
        info["Patient Name"] = full_name

    if phone:
        info["Phone"] = phone

    if national_id:
        info["National ID"] = national_id

    return info


def render_patient_form() -> Dict[str, str]:
    """Renders the patient information form."""
    with st.form(
        "patient_info_form",
        clear_on_submit=False,
    ):
        st.subheader("Patient Information")

        st.caption(
            "Enter the patient details below. This information "
            "is added to the report and PDF."
        )

        col1, col2 = st.columns(2)

        with col1:
            first_name = st.text_input(
                "First Name",
                value=st.session_state.get("pf_first", ""),
            )

            phone = st.text_input(
                "Phone",
                value=st.session_state.get("pf_phone", ""),
            )

        with col2:
            last_name = st.text_input(
                "Last Name",
                value=st.session_state.get("pf_last", ""),
            )

            national_id = st.text_input(
                "National ID",
                value=st.session_state.get("pf_nid", ""),
                max_chars=10,
            )

        st.caption(
            "Images are analyzed only after saving patient information."
        )

        save_clicked = st.form_submit_button(
            "Save Patient Info",
            type="primary",
        )

    st.session_state["pf_first"] = first_name
    st.session_state["pf_last"] = last_name
    st.session_state["pf_phone"] = phone
    st.session_state["pf_nid"] = national_id

    if save_clicked:
        st.session_state["patient_ready"] = True

    if st.session_state.get("patient_ready"):
        return build_patient_info(
            first_name,
            last_name,
            phone,
            national_id,
        )

    return {}


def patient_info_to_markdown(
    info: Dict[str, str],
    title: str = "Patient Information",
) -> str:
    """Converts patient information to Markdown."""
    if not info:
        return ""

    rows = "\n".join(
        f"| {key} | {value} |"
        for key, value in info.items()
    )

    return f"""## {title}

| Field | Value |
|---|---|
{rows}

"""


# ============================================================================
# Section 4: File Validation and Saving
# ============================================================================

def validate_file(uploaded_file: Any) -> bool:
    """
    Validates an uploaded file using its content.

    Supports:
    - Standard image files
    - DICOM files with extension
    - DICOM files without extension
    """
    try:
        return bool(is_supported_content(uploaded_file))
    except Exception:
        return False


def validate_extension(uploaded_file: Any) -> bool:
    """
    Backward-compatible alias for validate_file().

    Validation is content-aware and does not depend only on filename.
    """
    return validate_file(uploaded_file)


def enforce_upload_limits(uploaded_files: List[Any]) -> bool:
    """Validates the number of uploaded files."""
    count = len(uploaded_files)

    if count < MIN_IMAGES_PER_PATIENT:
        st.error(
            f"Please upload at least "
            f"{MIN_IMAGES_PER_PATIENT} image(s)."
        )
        return False

    if count > MAX_IMAGES_PER_PATIENT:
        excess = count - MAX_IMAGES_PER_PATIENT

        st.error(
            f"You can upload at most "
            f"{MAX_IMAGES_PER_PATIENT} image(s). "
            f"Please remove {excess} file(s)."
        )
        return False

    return True


def _get_upload_bytes(uploaded_file: Any) -> bytes:
    """
    Reads bytes from Streamlit UploadedFile or a generic file-like object.
    """
    if hasattr(uploaded_file, "getvalue"):
        try:
            return bytes(uploaded_file.getvalue())
        except Exception:
            pass

    if hasattr(uploaded_file, "getbuffer"):
        try:
            return bytes(uploaded_file.getbuffer())
        except Exception:
            pass

    current_position = None

    try:
        current_position = uploaded_file.tell()
    except Exception:
        pass

    try:
        uploaded_file.seek(0)
        data = uploaded_file.read()
        return bytes(data)
    finally:
        if current_position is not None:
            try:
                uploaded_file.seek(current_position)
            except Exception:
                pass


def _temporary_suffix(uploaded_file: Any) -> str:
    """
    Determines a temporary filename suffix.

    Files without an extension receive .dcm. Actual file type is determined
    by content before saving, and load_image_from_file() also detects content.
    """
    filename = str(
        getattr(uploaded_file, "name", "")
        or ""
    )

    suffix = Path(filename).suffix.lower()

    if suffix:
        return suffix

    return ".dcm"


def save_uploads_to_temp(
    uploaded_files: List[Any],
) -> Tuple[List[str], List[str]]:
    """
    Saves valid uploaded files to temporary paths.

    Returns:
        (
            list_of_temporary_file_paths,
            list_of_invalid_file_names,
        )
    """
    temp_paths: List[str] = []
    invalid_files: List[str] = []

    for uploaded_file in uploaded_files:
        filename = str(
            getattr(uploaded_file, "name", "")
            or "unnamed file"
        )

        try:
            if not validate_file(uploaded_file):
                invalid_files.append(filename)
                continue

            file_bytes = _get_upload_bytes(uploaded_file)

            if not file_bytes:
                invalid_files.append(filename)
                continue

            suffix = _temporary_suffix(uploaded_file)

            with tempfile.NamedTemporaryFile(
                mode="wb",
                delete=False,
                suffix=suffix,
            ) as temporary_file:
                temporary_file.write(file_bytes)
                temporary_file.flush()
                temp_paths.append(temporary_file.name)

        except Exception as error:
            invalid_files.append(
                f"{filename} ({error})"
            )

    return temp_paths, invalid_files


# ============================================================================
# Section 5: Analysis
# ============================================================================

def run_analysis(
    medical_agent: MedicalImagingAgent,
    temp_paths: List[str],
) -> Tuple[List[str], str]:
    """
    Analyzes all images individually and generates an aggregate report.
    """
    image_reports: List[str] = []
    aggregate_report = ""

    total = len(temp_paths)

    if total == 0:
        return image_reports, aggregate_report

    progress_bar = st.progress(
        0.0,
        text="Analyzing images...",
    )

    for index, path in enumerate(temp_paths, start=1):
        st.info(
            f"Analyzing image {index} of {total}..."
        )

        try:
            report = medical_agent.analyze_image(path)
            image_reports.append(str(report))

        except Exception as error:
            error_message = (
                f"Image {index} failed to analyze: {error}"
            )

            st.error(error_message)

            image_reports.append(
                f"*{error_message}*"
            )

        progress_bar.progress(
            index / total,
            text=f"Analyzed {index}/{total} images",
        )

    progress_bar.empty()

    if image_reports:
        st.info("Generating consolidated report...")

        try:
            aggregate_report = str(
                medical_agent.aggregate_reports(image_reports)
            )

        except Exception as error:
            error_message = (
                f"Consolidated report generation failed: {error}"
            )

            st.error(error_message)
            aggregate_report = f"*{error_message}*"

    return image_reports, aggregate_report


# ============================================================================
# Section 6: Report Formatting
# ============================================================================

def merge_image_reports(
    patient_markdown: str,
    image_reports: List[str],
    aggregate_report: str,
) -> str:
    """Combines patient information and image reports into Markdown."""
    sections: List[str] = []

    if patient_markdown.strip():
        sections.append(patient_markdown.strip())

    for index, report in enumerate(image_reports, start=1):
        report_text = str(report or "").strip()

        sections.append(
            f"## Image {index} Analysis\n\n"
            f"{report_text}"
        )

    if aggregate_report and aggregate_report.strip():
        sections.append(
            "## Consolidated Report\n\n"
            f"{aggregate_report.strip()}"
        )

    return "\n\n---\n\n".join(sections)


def _reset_state() -> None:
    """Clears report/patient state and forces the file_uploader widget
    to remount empty by rotating its dynamic key."""
    for key in (
        "analysis_result", "patient_ready",
        "image_reports", "aggregate_report", "uploaded_paths",
        "pf_first", "pf_last", "pf_phone", "pf_nid",
    ):
        st.session_state.pop(key, None)

    st.session_state["uploader_key"] = st.session_state.get("uploader_key", 0) + 1


def render_report(
    patient_info: Dict[str, str],
    image_reports: List[str],
    aggregate_report: str,
) -> None:
    """Renders reports and provides PDF and Markdown downloads."""
    patient_markdown = patient_info_to_markdown(patient_info)

    st.markdown("---")
    st.subheader("Analysis Results")

    with st.expander(
        "Individual Image Analyses",
        expanded=False,
    ):
        for index, report in enumerate(image_reports, start=1):
            st.markdown(f"### Image {index}")
            st.markdown(report)
            st.markdown("---")

    if aggregate_report:
        st.markdown("### Consolidated Report")
        st.markdown(aggregate_report)

    combined_markdown = merge_image_reports(
        patient_markdown,
        image_reports,
        aggregate_report,
    )

    st.session_state["analysis_result"] = combined_markdown

    st.markdown("---")
    st.subheader("Download Report")

    try:
        pdf_bytes = generate_pdf_report(combined_markdown)
        st.download_button(
            label="Download PDF Report",
            data=pdf_bytes,
            file_name="breast_imaging_report.pdf",
            mime="application/pdf",
            key="download_pdf_report",
            on_click=_reset_state,
        )
    except Exception as error:
        st.error(f"PDF generation failed: {error}")

    st.download_button(
        label="Download Markdown Report",
        data=combined_markdown,
        file_name="breast_imaging_report.md",
        mime="text/markdown",
        key="download_md_report",
        on_click=_reset_state,
    )


def cleanup_temp_files(temp_paths: List[str]) -> None:
    """Removes temporary files created during analysis."""
    for path in temp_paths:
        try:
            Path(path).unlink(missing_ok=True)
        except Exception as error:
            print(f"Warning: Failed to clean up {path}: {error}")


# ============================================================================
# Section 7: Main Application Logic
# ============================================================================

def main() -> None:
    """Main function to run the Streamlit application."""
    st.set_page_config(
        page_title="Breast Medical Imaging Analysis Agent",
        page_icon="🩻",
        layout="wide"
    )

    init_session_state()
    render_sidebar()

    st.title("🩻 Breast Medical Imaging Analysis Agent")
    st.write(
        f"Upload {MIN_IMAGES_PER_PATIENT}–{MAX_IMAGES_PER_PATIENT} breast medical images "
        "(mammography, ultrasound, MRI) for educational AI-assisted analysis."
    )

    if not ENV_LOADED:
        st.error(f"Configuration file not found: `{Path.cwd() / '.env'}`")
        st.stop()

    if not GAPGPT_API_KEY:
        st.error("API key not loaded. Please set `GAPGPT_API_KEY` in your .env file.")
        st.stop()

    try:
        medical_agent = MedicalImagingAgent()
    except (ValueError, RuntimeError) as error:
        st.error(f"Error initializing AI agent: {error}")
        st.stop()

    # --- Handling Previous Results ---
    if st.session_state.get("analysis_result"):
        if st.button("🔄 New Analysis", type="secondary"):
            for key in (
                "analysis_result", "patient_ready",
                "image_reports", "aggregate_report", "uploaded_paths",
            ):
                st.session_state.pop(key, None)
            st.session_state["uploader_key"] = st.session_state.get("uploader_key", 0) + 1
            st.rerun()

    # --- Patient Information Form ---
    patient_info = render_patient_form()

    # --- File Uploader (multiple) ---
    uploaded_files = st.file_uploader(
        f"Upload Breast Medical Images or DICOM ({MIN_IMAGES_PER_PATIENT} to {MAX_IMAGES_PER_PATIENT} files)",
        type=None,
        accept_multiple_files=True,
        key=f"uploader_{st.session_state['uploader_key']}",
        help=(
            f"Supported formats: {', '.join(f.upper() for f in ALLOWED_EXTENSIONS)}. "
            f"Upload between {MIN_IMAGES_PER_PATIENT} and {MAX_IMAGES_PER_PATIENT} images."
        ),
    )

    if uploaded_files:
        if not enforce_upload_limits(uploaded_files):
            st.stop()

        # Show previews
        st.subheader("🖼️ Uploaded Images")
        cols = st.columns(min(len(uploaded_files), 3))
        for idx, uploaded_file in enumerate(uploaded_files):
            try:
                image = load_image_from_file(uploaded_file)
                with cols[idx % len(cols)]:
                    st.image(image, caption=f"Image {idx + 1}", use_container_width=True)
            except Exception as error:
                with cols[idx % len(cols)]:
                    st.warning(f"Could not preview {uploaded_file.name}: {error}")

        # --- Analyze button ---
        analyze_clicked = st.button("🔬 Analyze Images", type="primary", disabled=not st.session_state.get("patient_ready"))

        if analyze_clicked:
            if not st.session_state.get("patient_ready"):
                st.warning("Please save patient information before analyzing images.")
            else:
                temp_paths, invalid_files = save_uploads_to_temp(uploaded_files)

                if invalid_files:
                    st.warning(f"Skipped unsupported files: {', '.join(invalid_files)}")

                if not temp_paths:
                    st.error("No valid files to analyze.")
                else:
                    try:
                        image_reports, aggregate_report = run_analysis(medical_agent, temp_paths)
                        st.session_state["image_reports"] = image_reports
                        st.session_state["aggregate_report"] = aggregate_report
                        st.session_state["uploaded_paths"] = temp_paths
                        render_report(patient_info, image_reports, aggregate_report)
                    finally:
                        cleanup_temp_files(temp_paths)


if __name__ == "__main__":
    main()
