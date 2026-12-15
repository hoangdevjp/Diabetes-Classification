"""M07 / Duc Anh: Input schema validation, model loading, and prediction helpers.

Keeps ML inference and validation decoupled from Streamlit UI widgets so the
end-to-end prediction flow can be unit-tested independently and easily switched
from preview models (M04) to the locked M06 ``artifacts/best_model.joblib``.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from src.cleaning import BINARY_COLUMNS, RANGED_COLUMNS
from src.data_split import ROOT, load_config, sha256_file
from src.evaluation import get_continuous_scores

# Human-readable Vietnamese option labels matching BRFSS 2015 / docs/data_dictionary.md.
SEX_OPTIONS: dict[int, str] = {
    0: "0 — Nữ",
    1: "1 — Nam",
}

GEN_HLTH_OPTIONS: dict[int, str] = {
    1: "1 — Rất tốt (Excellent)",
    2: "2 — Tốt (Very good)",
    3: "3 — Khá (Good)",
    4: "4 — Trung bình / Yếu (Fair)",
    5: "5 — Kém (Poor)",
}

AGE_OPTIONS: dict[int, str] = {
    1: "1 — 18–24 tuổi",
    2: "2 — 25–29 tuổi",
    3: "3 — 30–34 tuổi",
    4: "4 — 35–39 tuổi",
    5: "5 — 40–44 tuổi",
    6: "6 — 45–49 tuổi",
    7: "7 — 50–54 tuổi",
    8: "8 — 55–59 tuổi",
    9: "9 — 60–64 tuổi",
    10: "10 — 65–69 tuổi",
    11: "11 — 70–74 tuổi",
    12: "12 — 75–79 tuổi",
    13: "13 — 80 tuổi trở lên",
}

EDUCATION_OPTIONS: dict[int, str] = {
    1: "1 — Chưa từng đi học / Mẫu giáo",
    2: "2 — Tiểu học (lớp 1–8)",
    3: "3 — Trung học chưa tốt nghiệp (lớp 9–11)",
    4: "4 — Tốt nghiệp THPT (lớp 12 / GED)",
    5: "5 — Cao đẳng / Đại học chưa tốt nghiệp",
    6: "6 — Tốt nghiệp Đại học trở lên",
}

INCOME_OPTIONS: dict[int, str] = {
    1: "1 — Dưới $10,000 / năm",
    2: "2 — $10,000 đến dưới $15,000",
    3: "3 — $15,000 đến dưới $20,000",
    4: "4 — $20,000 đến dưới $25,000",
    5: "5 — $25,000 đến dưới $35,000",
    6: "6 — $35,000 đến dưới $50,000",
    7: "7 — $50,000 đến dưới $75,000",
    8: "8 — Từ $75,000 trở lên",
}

# Preset profiles for quick demo & manual verification during presentation.
SAMPLE_PROFILES: dict[str, dict[str, int]] = {
    "Hồ sơ mẫu: Nguy cơ thấp": {
        "HighBP": 0, "HighChol": 0, "CholCheck": 1, "BMI": 22,
        "Smoker": 0, "Stroke": 0, "HeartDiseaseorAttack": 0,
        "PhysActivity": 1, "Fruits": 1, "Veggies": 1, "HvyAlcoholConsump": 0,
        "AnyHealthcare": 1, "NoDocbcCost": 0,
        "GenHlth": 1, "MentHlth": 0, "PhysHlth": 0, "DiffWalk": 0,
        "Sex": 0, "Age": 3, "Education": 6, "Income": 8,
    },
    "Hồ sơ mẫu: Nguy cơ trung bình": {
        "HighBP": 1, "HighChol": 1, "CholCheck": 1, "BMI": 29,
        "Smoker": 1, "Stroke": 0, "HeartDiseaseorAttack": 0,
        "PhysActivity": 1, "Fruits": 0, "Veggies": 1, "HvyAlcoholConsump": 0,
        "AnyHealthcare": 1, "NoDocbcCost": 0,
        "GenHlth": 3, "MentHlth": 3, "PhysHlth": 5, "DiffWalk": 0,
        "Sex": 1, "Age": 8, "Education": 5, "Income": 6,
    },
    "Hồ sơ mẫu: Nguy cơ cao": {
        "HighBP": 1, "HighChol": 1, "CholCheck": 1, "BMI": 38,
        "Smoker": 1, "Stroke": 0, "HeartDiseaseorAttack": 1,
        "PhysActivity": 0, "Fruits": 0, "Veggies": 0, "HvyAlcoholConsump": 0,
        "AnyHealthcare": 1, "NoDocbcCost": 0,
        "GenHlth": 5, "MentHlth": 10, "PhysHlth": 20, "DiffWalk": 1,
        "Sex": 1, "Age": 11, "Education": 3, "Income": 2,
    },
}


def get_expected_features(config: dict[str, Any] | None = None) -> list[str]:
    """Return the canonical 21-feature order from configs/experiment.yaml."""
    if config is None:
        config = load_config()
    return list(config["dataset"]["feature_columns"])


def validate_and_build_input_df(
    user_input: dict[str, Any],
    config: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Validate all 21 user inputs against data_dictionary.md and return a 1-row DataFrame."""
    expected_cols = get_expected_features(config)
    missing = [col for col in expected_cols if col not in user_input]
    unexpected = [col for col in user_input if col not in expected_cols]
    if missing:
        raise ValueError(f"Thiếu đặc trưng đầu vào: {missing}")
    if unexpected:
        raise ValueError(f"Có đặc trưng không nằm trong schema: {unexpected}")

    cleaned: dict[str, int] = {}
    for col in expected_cols:
        raw_val = user_input[col]
        if isinstance(raw_val, bool):
            val_int = int(raw_val)
        elif isinstance(raw_val, (int, float)) and math.isfinite(float(raw_val)):
            if float(raw_val) != int(raw_val):
                raise ValueError(f"Cột '{col}' yêu cầu số nguyên, nhận được {raw_val!r}.")
            val_int = int(raw_val)
        else:
            raise ValueError(f"Giá trị không hợp lệ cho cột '{col}': {raw_val!r}.")

        if col in BINARY_COLUMNS and val_int not in (0, 1):
            raise ValueError(f"Cột nhị phân '{col}' chỉ nhận giá trị 0 hoặc 1, nhận được {val_int}.")
        if col in RANGED_COLUMNS:
            lo, hi = RANGED_COLUMNS[col]
            if not (lo <= val_int <= hi):
                raise ValueError(f"Cột '{col}' phải nằm trong khoảng [{lo}, {hi}], nhận được {val_int}.")

        cleaned[col] = val_int

    return pd.DataFrame([cleaned], columns=expected_cols).astype("int64")


def resolve_model_artifact(
    artifacts_dir: Path | None = None,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Locate the locked M06 best_model.joblib or fall back to an M04 preview artifact."""
    if config is None:
        config = load_config()
    base_dir = Path(artifacts_dir) if artifacts_dir is not None else ROOT / config["paths"]["artifacts"]

    best_path = base_dir / "best_model.joblib"
    if best_path.exists():
        try:
            meta = json.loads((base_dir / "best_model_metadata.json").read_text(encoding="utf-8"))
            if not isinstance(meta, dict):
                raise ValueError("Metadata must be a JSON object")
            threshold = meta["decision_threshold"]
            model_name = meta["model_name"]
            if (not isinstance(threshold, (int, float)) or isinstance(threshold, bool)
                    or not math.isfinite(threshold)
                    or not isinstance(model_name, str) or not model_name.strip()):
                raise ValueError("Invalid M06 metadata")

            lock_sha = meta.get("lock_sha256")
            model_sha = meta.get("model_sha256")
            has_lock_sha = isinstance(lock_sha, str) and bool(lock_sha.strip())
            has_model_sha = isinstance(model_sha, str) and bool(model_sha.strip())

            # Phương án A: chỉ gắn nhãn bản chốt M06 sau khi kiểm tra đủ lock_sha256,
            # model_sha256, quyết định M06 và khớp SHA-256 thực tế của best_model.joblib.
            if has_lock_sha:
                if not has_model_sha:
                    raise ValueError("M06 metadata missing model_sha256")
                decision_path = ROOT / "results/final/model_lock.json"
                decision = json.loads(decision_path.read_text(encoding="utf-8"))
                if (sha256_file(decision_path) != lock_sha
                        or float(threshold) != float(decision["decision_threshold"])
                        or model_name != decision["model_name"]
                        or sha256_file(best_path) != model_sha):
                    raise ValueError("Model metadata differs from the validation decision")
                return {
                    "path": best_path,
                    "is_final_model": True,
                    "label": model_name,
                    "default_threshold": float(threshold),
                    "model_sha256": model_sha,
                }

            # Nếu chỉ có model_sha256 mà không có lock_sha256, vẫn kiểm hash file mô hình
            # nhưng hạ xuống chế độ thử nghiệm vì thiếu xác thực đối chiếu model_lock.json.
            if has_model_sha and sha256_file(best_path) != model_sha:
                raise ValueError("Model artifact does not match metadata model_sha256")
        except (OSError, ValueError, TypeError, KeyError) as exc:
            raise ValueError("Thiếu hoặc sai metadata M06. Hãy khôi phục cặp mô hình và metadata bằng "
                             "`python -m src.final_model fit`.") from exc
        return {
            "path": best_path,
            "is_final_model": False,
            "label": f"{model_name} (chưa xác thực khóa M06 — chế độ thử nghiệm)",
            "default_threshold": float(threshold),
            "model_sha256": model_sha if has_model_sha else None,
        }

    # Preview fallback before M06 handoff (prefer tuned Random Forest).
    for candidate_name in ("random_forest", "linear_svm", "rbf_svm", "knn", "gaussian_nb"):
        candidate_path = base_dir / f"{candidate_name}.joblib"
        if candidate_path.exists():
            return {
                "path": candidate_path,
                "is_final_model": False,
                "label": f"{candidate_name} (M04 preview — chưa chốt M06)",
                "default_threshold": None,
            }

    return {
        "path": None,
        "is_final_model": False,
        "label": None,
        "default_threshold": None,
    }


def load_pipeline(model_path: Path, expected_sha256: str | None = None) -> Any:
    """Load a fitted sklearn Pipeline exported with joblib."""
    if expected_sha256 is not None and sha256_file(model_path) != expected_sha256:
        raise ValueError("Mô hình và metadata M06 không khớp. Hãy chạy `python -m src.final_model fit`.")
    return joblib.load(model_path)


def summarize_risk_factors(record: dict[str, int]) -> list[str]:
    """Highlight clinically notable self-reported indicators present in the input."""
    highlights: list[str] = []
    if record.get("HighBP") == 1:
        highlights.append("Có tiền sử huyết áp cao (`HighBP = 1`)")
    if record.get("HighChol") == 1:
        highlights.append("Có tiền sử cholesterol cao (`HighChol = 1`)")
    if record.get("BMI", 0) >= 30:
        highlights.append(f"BMI ở mức béo phì (`BMI = {record['BMI']}` ≥ 30)")
    elif record.get("BMI", 0) >= 25:
        highlights.append(f"BMI ở mức thừa cân (`BMI = {record['BMI']}` trong [25, 29])")
    if record.get("GenHlth", 1) >= 4:
        highlights.append(f"Tự đánh giá sức khỏe chung ở mức yếu/kém (`GenHlth = {record['GenHlth']}`)")
    if record.get("HeartDiseaseorAttack") == 1:
        highlights.append("Có tiền sử bệnh mạch vành / nhồi máu cơ tim")
    if record.get("Stroke") == 1:
        highlights.append("Có tiền sử đột quỵ")
    if record.get("DiffWalk") == 1:
        highlights.append("Gặp khó khăn khi đi lại / leo cầu thang")
    if record.get("Age", 1) >= 8:
        highlights.append(f"Nhóm tuổi từ 55 trở lên (`Age = {record['Age']}`)")
    if record.get("PhysActivity") == 0:
        highlights.append("Không có hoạt động thể lực trong 30 ngày qua")
    if record.get("Smoker") == 1:
        highlights.append("Có tiền sử hút thuốc (≥ 100 điếu)")
    return highlights


def predict_record(
    pipeline: Any,
    input_df: pd.DataFrame,
    *,
    threshold: float | None = None,
) -> dict[str, Any]:
    """Run inference on a validated 1-row DataFrame supporting proba & margin models."""
    scores, score_method = get_continuous_scores(pipeline, input_df)
    raw_score = float(scores[0])

    if score_method == "predict_proba":
        used_threshold = 0.5 if threshold is None else float(threshold)
        probability: float | None = raw_score
        predicted_label = int(raw_score >= used_threshold)
    else:
        # Uncalibrated decision_function (e.g., LinearSVC / RBF SVC without probability=True).
        used_threshold = 0.0 if threshold is None else float(threshold)
        probability = None
        predicted_label = int(raw_score >= used_threshold)

    row_dict = {col: int(input_df.iloc[0][col]) for col in input_df.columns}
    return {
        "predicted_label": predicted_label,
        "score": raw_score,
        "score_method": score_method,
        "probability": probability,
        "threshold": used_threshold,
        "risk_factors": summarize_risk_factors(row_dict),
    }
