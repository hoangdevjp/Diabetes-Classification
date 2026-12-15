"""M07 / Duc Anh: Streamlit web demo for diabetes health-indicator classification."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.predictor import (  # noqa: E402
    AGE_OPTIONS,
    EDUCATION_OPTIONS,
    GEN_HLTH_OPTIONS,
    INCOME_OPTIONS,
    SAMPLE_PROFILES,
    SEX_OPTIONS,
    load_pipeline,
    predict_record,
    resolve_model_artifact,
    validate_and_build_input_df,
)

BINARY_LABELS: dict[int, str] = {
    0: "0 — Không",
    1: "1 — Có",
}

DEFAULT_PROFILE_NAME = "Hồ sơ mẫu: Nguy cơ thấp"
STATE_PREFIX = "input_"


@st.cache_resource(show_spinner="Đang nạp pipeline mô hình...")
def _cached_load_pipeline(path_str: str, mtime_ns: int, expected_sha256: str | None) -> Any:
    """Cache fitted pipeline by path and modification timestamp."""
    del mtime_ns  # Used as cache invalidation key when artifact is replaced.
    return load_pipeline(Path(path_str), expected_sha256)


def _init_form_state() -> None:
    """Seed Streamlit session_state with a valid default profile on first load."""
    default_values = SAMPLE_PROFILES[DEFAULT_PROFILE_NAME]
    for col, val in default_values.items():
        key = f"{STATE_PREFIX}{col}"
        if key not in st.session_state:
            st.session_state[key] = int(val)


def _apply_profile(profile_name: str) -> None:
    """Copy a preset profile's 21 feature values into form session_state."""
    profile = SAMPLE_PROFILES[profile_name]
    for col, val in profile.items():
        st.session_state[f"{STATE_PREFIX}{col}"] = int(val)


def _binary_select(label: str, col_name: str, help_text: str | None = None) -> int:
    return int(
        st.selectbox(
            label,
            options=[0, 1],
            format_func=lambda v: BINARY_LABELS[v],
            key=f"{STATE_PREFIX}{col_name}",
            help=help_text,
        )
    )


def _render_sidebar(model_info: dict[str, Any], score_method_hint: str) -> float:
    """Render preset loader and decision threshold controls in the sidebar."""
    with st.sidebar:
        st.header("Cấu hình thử nghiệm")

        st.subheader("Nạp nhanh hồ sơ mẫu")
        selected_preset = st.selectbox(
            "Chọn hồ sơ tham khảo",
            options=list(SAMPLE_PROFILES.keys()),
            index=0,
        )
        if st.button("Điền hồ sơ mẫu vào biểu mẫu", width="stretch"):
            _apply_profile(selected_preset)
            st.rerun()

        st.divider()
        st.subheader("Ngưỡng quyết định")
        meta_threshold = model_info.get("default_threshold")
        if model_info["is_final_model"]:
            threshold = float(meta_threshold)
            st.caption(f"Ngưỡng đã chốt trên validation M06: {threshold:.6f}")
        elif score_method_hint == "decision_function":
            default_thr = 0.0 if meta_threshold is None else float(meta_threshold)
            threshold = float(
                st.number_input(
                    "Ngưỡng điểm biên (margin)",
                    min_value=-5.0,
                    max_value=5.0,
                    value=default_thr,
                    step=0.05,
                    help="Áp dụng cho mô hình dùng decision_function (mặc định 0.0).",
                )
            )
        else:
            raw_default = 0.50 if meta_threshold is None else float(meta_threshold)
            default_thr = min(max(raw_default, 0.01), 0.99)
            threshold = float(
                st.slider(
                    "Ngưỡng xác suất lớp 1",
                    min_value=0.01,
                    max_value=0.99,
                    value=default_thr,
                    step=0.01,
                    help=(
                        "Mặc định 0.50 (hoặc ngưỡng từ metadata thử nghiệm). "
                        "Hạ ngưỡng giúp tăng độ nhạy (Recall) nhưng có thể giảm Precision."
                    ),
                )
            )
            st.caption(f"Ngưỡng mặc định của cấu hình: `{default_thr:.2f}`")

        st.divider()
        st.caption(
            "Dữ liệu tham chiếu: CDC Diabetes Health Indicators (BRFSS 2015, UCI #891) — "
            "21 đặc trưng đầu vào chuẩn hóa."
        )
    return threshold


def _render_input_form() -> tuple[bool, dict[str, int]]:
    """Render the 21 BRFSS health indicators grouped into 4 clear clinical sections."""
    with st.form("diabetes_prediction_form"):
        st.subheader("1. Chỉ số cơ thể và tiền sử bệnh lý")
        c1, c2 = st.columns(2)
        with c1:
            bmi = int(
                st.number_input(
                    "Chỉ số khối cơ thể (BMI, từ 12 đến 98)",
                    min_value=12,
                    max_value=98,
                    step=1,
                    key=f"{STATE_PREFIX}BMI",
                    help="BMI = cân nặng (kg) / [chiều cao (m)]², làm tròn số nguyên.",
                )
            )
            high_bp = _binary_select(
                "Huyết áp cao (HighBP)",
                "HighBP",
                "Đã từng được bác sĩ/nhân viên y tế thông báo bị huyết áp cao.",
            )
            high_chol = _binary_select(
                "Cholesterol máu cao (HighChol)",
                "HighChol",
                "Đã từng được thông báo có mức cholesterol trong máu cao.",
            )
            chol_check = _binary_select(
                "Kiểm tra cholesterol trong 5 năm qua (CholCheck)",
                "CholCheck",
            )
        with c2:
            stroke = _binary_select("Tiền sử đột quỵ (Stroke)", "Stroke")
            heart_disease = _binary_select(
                "Bệnh mạch vành hoặc nhồi máu cơ tim (HeartDiseaseorAttack)",
                "HeartDiseaseorAttack",
            )
            diff_walk = _binary_select(
                "Khó khăn nghiêm trọng khi đi bộ hoặc leo cầu thang (DiffWalk)",
                "DiffWalk",
            )

        st.divider()
        st.subheader("2. Tự đánh giá sức khỏe trong 30 ngày gần nhất")
        h1, h2, h3 = st.columns(3)
        with h1:
            gen_hlth = int(
                st.selectbox(
                    "Sức khỏe tổng quát (GenHlth)",
                    options=list(GEN_HLTH_OPTIONS.keys()),
                    format_func=lambda v: GEN_HLTH_OPTIONS[v],
                    key=f"{STATE_PREFIX}GenHlth",
                )
            )
        with h2:
            ment_hlth = int(
                st.number_input(
                    "Số ngày sức khỏe tinh thần không tốt (MentHlth, 0–30)",
                    min_value=0,
                    max_value=30,
                    step=1,
                    key=f"{STATE_PREFIX}MentHlth",
                    help="Bao gồm căng thẳng, trầm cảm hoặc vấn đề cảm xúc trong 30 ngày qua.",
                )
            )
        with h3:
            phys_hlth = int(
                st.number_input(
                    "Số ngày sức khỏe thể chất không tốt (PhysHlth, 0–30)",
                    min_value=0,
                    max_value=30,
                    step=1,
                    key=f"{STATE_PREFIX}PhysHlth",
                    help="Bao gồm ốm đau hoặc chấn thương thể chất trong 30 ngày qua.",
                )
            )

        st.divider()
        st.subheader("3. Lối sống và tiếp cận dịch vụ y tế")
        l1, l2 = st.columns(2)
        with l1:
            phys_activity = _binary_select(
                "Có hoạt động thể lực ngoài công việc trong 30 ngày qua (PhysActivity)",
                "PhysActivity",
            )
            fruits = _binary_select(
                "Ăn trái cây ít nhất 1 lần/ngày (Fruits)",
                "Fruits",
            )
            veggies = _binary_select(
                "Ăn rau xanh ít nhất 1 lần/ngày (Veggies)",
                "Veggies",
            )
            smoker = _binary_select(
                "Đã hút ít nhất 100 điếu thuốc trong đời (Smoker)",
                "Smoker",
            )
        with l2:
            hvy_alcohol = _binary_select(
                "Sử dụng rượu bia mức cao (HvyAlcoholConsump)",
                "HvyAlcoholConsump",
                "Nam > 14 ly/tuần hoặc Nữ > 7 ly/tuần.",
            )
            any_healthcare = _binary_select(
                "Có bảo hiểm y tế hoặc gói chăm sóc sức khỏe (AnyHealthcare)",
                "AnyHealthcare",
            )
            no_doc_cost = _binary_select(
                "Từng không thể đi khám bác sĩ vì chi phí trong 12 tháng qua (NoDocbcCost)",
                "NoDocbcCost",
            )

        st.divider()
        st.subheader("4. Thông tin nhân khẩu học")
        d1, d2 = st.columns(2)
        with d1:
            sex = int(
                st.selectbox(
                    "Giới tính sinh học (Sex)",
                    options=list(SEX_OPTIONS.keys()),
                    format_func=lambda v: SEX_OPTIONS[v],
                    key=f"{STATE_PREFIX}Sex",
                )
            )
            age = int(
                st.selectbox(
                    "Nhóm tuổi (Age — 13 bậc BRFSS)",
                    options=list(AGE_OPTIONS.keys()),
                    format_func=lambda v: AGE_OPTIONS[v],
                    key=f"{STATE_PREFIX}Age",
                )
            )
        with d2:
            education = int(
                st.selectbox(
                    "Trình độ học vấn cao nhất (Education)",
                    options=list(EDUCATION_OPTIONS.keys()),
                    format_func=lambda v: EDUCATION_OPTIONS[v],
                    key=f"{STATE_PREFIX}Education",
                )
            )
            income = int(
                st.selectbox(
                    "Thu nhập hộ gia đình hàng năm (Income — thang USD gốc BRFSS)",
                    options=list(INCOME_OPTIONS.keys()),
                    format_func=lambda v: INCOME_OPTIONS[v],
                    key=f"{STATE_PREFIX}Income",
                )
            )

        submitted = st.form_submit_button(
            "Chạy dự đoán nguy cơ",
            type="primary",
            width="stretch",
        )

    collected = {
        "HighBP": high_bp,
        "HighChol": high_chol,
        "CholCheck": chol_check,
        "BMI": bmi,
        "Smoker": smoker,
        "Stroke": stroke,
        "HeartDiseaseorAttack": heart_disease,
        "PhysActivity": phys_activity,
        "Fruits": fruits,
        "Veggies": veggies,
        "HvyAlcoholConsump": hvy_alcohol,
        "AnyHealthcare": any_healthcare,
        "NoDocbcCost": no_doc_cost,
        "GenHlth": gen_hlth,
        "MentHlth": ment_hlth,
        "PhysHlth": phys_hlth,
        "DiffWalk": diff_walk,
        "Sex": sex,
        "Age": age,
        "Education": education,
        "Income": income,
    }
    return submitted, collected


def _render_prediction_result(result: dict[str, Any], input_df: Any) -> None:
    """Display model classification output, score details, and observed indicators."""
    st.divider()
    st.subheader("Kết quả dự đoán từ mô hình")

    label = result["predicted_label"]
    threshold = result["threshold"]
    probability = result["probability"]

    if label == 1:
        st.warning(
            "**Phân loại mô hình: Nhãn 1 — Thuộc nhóm nguy cơ (tiền tiểu đường hoặc tiểu đường)**  \n"
            "Điểm dự đoán của mô hình đạt hoặc vượt ngưỡng quyết định hiện tại. "
            "Đây chỉ là tín hiệu sàng lọc thống kê trên dữ liệu khảo sát, không phải kết luận bệnh lý."
        )
    else:
        st.success(
            "**Phân loại mô hình: Nhãn 0 — Không thuộc nhóm nguy cơ theo ngưỡng hiện tại**  \n"
            "Điểm dự đoán của mô hình thấp hơn ngưỡng quyết định hiện tại."
        )

    m1, m2, m3 = st.columns(3)
    if probability is not None:
        m1.metric("Xác suất ước lượng lớp 1", f"{probability:.2%}")
        m2.metric("Ngưỡng quyết định đang dùng", f"{threshold:.2%}")
        m3.metric("Nhãn dự đoán", f"{label}")
        st.progress(min(max(probability, 0.0), 1.0))
    else:
        m1.metric("Điểm biên (decision_function)", f"{result['score']:.4f}")
        m2.metric("Ngưỡng biên đang dùng", f"{threshold:.4f}")
        m3.metric("Nhãn dự đoán", f"{label}")
        st.caption(
            "Lưu ý: Mô hình hiện tại xuất điểm biên khoảng cách (`decision_function`), "
            "không phải xác suất đã hiệu chuẩn."
        )

    st.markdown("**Các chỉ báo sức khỏe đáng chú ý ghi nhận từ biểu mẫu:**")
    if result["risk_factors"]:
        for item in result["risk_factors"]:
            st.markdown(f"- {item}")
    else:
        st.markdown("- Không ghi nhận chỉ báo nguy cơ nổi bật nào trong danh sách kiểm tra nhanh.")

    with st.expander("Xem bảng dữ liệu chuẩn hóa đưa vào Pipeline (1 × 21 cột int64)"):
        st.dataframe(input_df, width="stretch", hide_index=True)


def main() -> None:
    st.set_page_config(
        page_title="Dự đoán nguy cơ tiểu đường — Nhóm 17",
        layout="wide",
    )
    _init_form_state()

    st.title("Dự đoán nguy cơ tiểu đường từ chỉ báo sức khỏe")
    st.caption(
        "Bài tập lớn môn Machine Learning — Phân loại nhị phân trên bộ dữ liệu "
        "CDC Diabetes Health Indicators (BRFSS 2015). Nhãn `1` gộp tiền tiểu đường và tiểu đường."
    )
    st.info(
        "**Lưu ý giới hạn sử dụng:** Ứng dụng chỉ minh họa kết quả dự đoán của mô hình học máy "
        "phục vụ mục đích học tập, **không thay thế tư vấn, xét nghiệm hay chẩn đoán y khoa**."
    )

    try:
        model_info = resolve_model_artifact()
    except ValueError as exc:
        st.error(str(exc))
        return
    model_path: Path | None = model_info["path"]

    if model_path is None:
        st.error(
            "**Chưa tìm thấy mô hình đã huấn luyện trong thư mục `artifacts/`.**  \n"
            "Do file `.joblib` không lưu trên Git, vui lòng chạy các lệnh sau ở thư mục gốc dự án rồi tải lại trang:\n"
            "```bash\n"
            "python scripts/download_data.py\n"
            "python -m src.cleaning\n"
            "python -m src.data_split\n"
            "python -m src.final_model fit\n"
            "```"
        )
        return

    try:
        pipeline = _cached_load_pipeline(str(model_path), model_path.stat().st_mtime_ns,
                                         model_info.get("model_sha256"))
    except Exception as exc:
        st.error(f"Không thể nạp file mô hình `{model_path.name}`: {exc}")
        return

    score_method_hint = (
        "predict_proba" if hasattr(pipeline, "predict_proba") else "decision_function"
    )
    if model_info["is_final_model"]:
        st.caption(f"Trạng thái mô hình: **Bản chốt chính thức M06** (`{model_info['label']}`)")
    else:
        st.caption(
            f"Trạng thái mô hình: **Chế độ thử nghiệm** — `{model_info['label']}` (`{model_path.name}`)."
        )

    threshold = _render_sidebar(model_info, score_method_hint)
    submitted, raw_inputs = _render_input_form()

    if submitted:
        try:
            input_df = validate_and_build_input_df(raw_inputs)
            prediction = predict_record(pipeline, input_df, threshold=threshold)
        except Exception as exc:
            st.error(f"Lỗi kiểm tra dữ liệu hoặc dự đoán: {exc}")
        else:
            _render_prediction_result(prediction, input_df)


if __name__ == "__main__":
    main()
