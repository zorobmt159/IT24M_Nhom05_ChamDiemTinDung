"""Web Demo Streamlit cho Đề tài DT03: Hệ thống Chấm điểm Tín dụng & Thẩm định Khoản vay."""

import os
import sys
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
from sklearn.metrics import confusion_matrix, precision_score, recall_score
from sklearn.model_selection import train_test_split

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(BASE_DIR, "src"))

from features import CATEGORICAL_FEATURES, NUMERIC_FEATURES, add_loan_features  # noqa: E402

st.set_page_config(
    page_title="DT03 — Credit Scoring | Nhóm 05",
    page_icon="🏦",
    layout="wide",
)

# Phối màu 60-30-10 Sáng vừa:
# 60% Nền dịu: #F1F5F9 | 30% Thẻ & Khối phụ: #FFFFFF + #1E3A8A | 10% Điểm nhấn: #1D4ED8 / #16A34A
st.markdown(
    """
<style>
html, body, [class*="css"] {
    font-family: 'Segoe UI', system-ui, -apple-system, BlinkMacSystemFont, sans-serif;
}
.block-container {
    padding-top: 2.2rem;
    padding-bottom: 0.5rem;
    max-width: 1380px;
}
.decision-approve {
    background: #ECFDF5;
    border: 1px solid #86EFAC;
    border-left: 4px solid #16A34A;
    border-radius: 10px;
    padding: 0.85rem 1.1rem;
    color: #166534;
    margin-bottom: 0.5rem;
}
.decision-reject {
    background: #FEF2F2;
    border: 1px solid #FCA5A5;
    border-left: 4px solid #DC2626;
    border-radius: 10px;
    padding: 0.85rem 1.1rem;
    color: #991B1B;
    margin-bottom: 0.5rem;
}
.kpi-row {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 0.6rem;
    margin-top: 0.4rem;
}
.kpi-item {
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    padding: 0.65rem 0.8rem;
}
.kpi-label {
    font-size: 0.72rem;
    color: #64748B;
    font-weight: 600;
    text-transform: uppercase;
}
.kpi-val {
    font-family: 'Fira Code', monospace;
    font-size: 1.05rem;
    font-weight: 700;
    color: #0F172A;
    margin-top: 0.15rem;
}
.tip-wrap {
    position: relative;
    display: inline-flex;
    align-items: center;
    gap: 4px;
}
.tip-icon {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 15px;
    height: 15px;
    border-radius: 50%;
    border: 1px solid #94A3B8;
    color: #475569;
    font-size: 10px;
    font-weight: 700;
    cursor: help;
    background: #FFFFFF;
    vertical-align: middle;
}
.tip-icon:hover {
    border-color: #1D4ED8;
    color: #1D4ED8;
    background: #EFF6FF;
}
.tip-wrap .tip-box {
    visibility: hidden;
    opacity: 0;
    position: absolute;
    bottom: 130%;
    left: 50%;
    transform: translateX(-50%);
    width: 230px;
    background: #0F172A;
    color: #F8FAFC;
    font-size: 0.76rem;
    font-weight: 400;
    line-height: 1.4;
    padding: 8px 10px;
    border-radius: 8px;
    box-shadow: 0 6px 18px rgba(15, 23, 42, 0.25);
    z-index: 9999;
    text-transform: none;
    pointer-events: none;
    transition: opacity 0.15s ease;
}
.tip-wrap:hover .tip-box {
    visibility: visible;
    opacity: 1;
}
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource
def load_pipeline():
    model_path = os.path.join(BASE_DIR, "models", "best_pipeline.joblib")
    try:
        return joblib.load(model_path)
    except Exception:
        # Fallback: tự train lại nhanh (<0.5s) nếu khác phiên bản scikit-learn trên Cloud
        from sklearn.compose import ColumnTransformer
        from sklearn.ensemble import ExtraTreesClassifier
        from sklearn.impute import SimpleImputer
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import OneHotEncoder, StandardScaler

        df = pd.read_csv(os.path.join(BASE_DIR, "data", "loan_data.csv"))
        if "Loan_ID" in df.columns:
            df = df.drop(columns=["Loan_ID"])
        df = df.dropna(subset=["Loan_Status"]).copy()
        y = df["Loan_Status"].map({"Y": 1, "N": 0, 1: 1, 0: 0}).astype(int)
        X = add_loan_features(df.drop(columns=["Loan_Status"]))[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
        X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
        prep = ColumnTransformer(
            [
                ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), NUMERIC_FEATURES),
                ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), CATEGORICAL_FEATURES),
            ]
        )
        pipe = Pipeline([("preprocessor", prep), ("model", ExtraTreesClassifier(n_estimators=200, max_depth=6, random_state=42))])
        pipe.fit(X_train, y_train)
        return pipe


@st.cache_data
def load_sample_scored():
    """Đọc và chấm điểm sẵn 614 hồ sơ mẫu 1 lần duy nhất (cache tăng tốc tối đa)."""
    df_raw = pd.read_csv(os.path.join(BASE_DIR, "data", "loan_data.csv"))
    feat = add_loan_features(df_raw)
    probs = load_pipeline().predict_proba(feat[NUMERIC_FEATURES + CATEGORICAL_FEATURES])[:, 1]
    return df_raw, probs


@st.cache_data
def get_test_predictions():
    df = pd.read_csv(os.path.join(BASE_DIR, "data", "loan_data.csv"))
    if "Loan_ID" in df.columns:
        df = df.drop(columns=["Loan_ID"])
    df = df.dropna(subset=["Loan_Status"]).copy()
    y = df["Loan_Status"].map({"Y": 1, "N": 0, 1: 1, 0: 0}).astype(int)
    X = add_loan_features(df.drop(columns=["Loan_Status"]))[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    pipe = load_pipeline()
    y_prob = pipe.predict_proba(X_test)[:, 1]
    return y_test.values, y_prob


@st.cache_data
def get_pr_curve_data():
    y_true_t, y_prob_t = get_test_predictions()
    ths = np.linspace(0.30, 0.80, 21)
    precs = [precision_score(y_true_t, (y_prob_t >= t).astype(int), zero_division=0) for t in ths]
    recs = [recall_score(y_true_t, (y_prob_t >= t).astype(int), zero_division=0) for t in ths]
    return ths, precs, recs


@st.cache_data
def get_feature_importance_df():
    pipe = load_pipeline()
    prep = pipe.named_steps["preprocessor"]
    model = pipe.named_steps["model"]
    clean_names = [n.replace("num__", "").replace("cat__", "") for n in prep.get_feature_names_out()]
    return (
        pd.DataFrame({"Feature": clean_names, "Importance": model.feature_importances_})
        .sort_values("Importance", ascending=True)
        .tail(8)
    )


def build_score_ring_html(prob: float, threshold: float, approved: bool) -> str:
    """Tạo thẻ Điểm Tín dụng & Ngưỡng quyết định dạng vòng tròn SVG trực quan."""
    score = int(round(300 + prob * 550))
    th_score = int(round(300 + threshold * 550))
    pct = max(0.0, min(1.0, (score - 300) / 550.0))
    th_pct = max(0.0, min(1.0, (th_score - 300) / 550.0))

    # Vòng tròn SVG chu vi r=82 -> C = 515.22
    circumference = 515.22
    dash_offset = circumference * (1.0 - pct)
    th_angle_deg = th_pct * 360.0 - 90.0

    main_color = "#16A34A" if approved else "#DC2626"
    badge_bg = "#DCFCE7" if approved else "#FEE2E2"
    badge_txt = "#166534" if approved else "#991B1B"
    status_txt = "DUYỆT VAY" if approved else "TỪ CHỐI"
    diff = score - th_score
    diff_str = f"+{diff}" if diff >= 0 else f"{diff}"

    return f"""
<!DOCTYPE html>
<html>
<head>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; font-family: 'Segoe UI', system-ui, sans-serif; }}
  body {{ background: transparent; display: flex; justify-content: center; align-items: center; height: 236px; overflow: hidden; }}
  .score-card {{
    width: 100%;
    height: 220px;
    border-radius: 14px;
    background: linear-gradient(145deg, #FFFFFF 0%, #F8FAFC 100%);
    border: 1px solid #E2E8F0;
    box-shadow: 0 4px 14px rgba(15, 23, 42, 0.05);
    display: flex;
    align-items: center;
    justify-content: space-around;
    padding: 0 20px;
  }}
  .ring-wrap {{
    position: relative;
    width: 190px;
    height: 190px;
    display: flex;
    align-items: center;
    justify-content: center;
  }}
  .ring-svg {{ transform: rotate(-90deg); width: 190px; height: 190px; }}
  .center-text {{
    position: absolute;
    text-align: center;
  }}
  .score-num {{ font-size: 40px; font-weight: 800; color: #0F172A; line-height: 1; letter-spacing: -1px; }}
  .score-lbl {{ font-size: 11px; font-weight: 600; color: #64748B; margin-top: 4px; text-transform: uppercase; letter-spacing: 0.5px; }}
  .score-diff {{ font-size: 12px; font-weight: 700; color: {main_color}; margin-top: 3px; }}
  .notch {{
    position: absolute;
    width: 100%;
    height: 100%;
    top: 0; left: 0;
    transform: rotate({th_angle_deg:.1f}deg);
    pointer-events: none;
  }}
  .notch::after {{
    content: '';
    position: absolute;
    right: 6px;
    top: 50%;
    transform: translateY(-50%);
    width: 18px;
    height: 5px;
    background: #1E3A8A;
    border: 1.5px solid #FFFFFF;
    border-radius: 3px;
    box-shadow: 0 2px 6px rgba(30,58,138,0.45);
  }}
  .info-panel {{
    display: flex;
    flex-direction: column;
    gap: 10px;
    min-width: 145px;
  }}
  .pill {{
    display: inline-block;
    background: {badge_bg};
    color: {badge_txt};
    font-size: 12px;
    font-weight: 800;
    padding: 5px 12px;
    border-radius: 999px;
    text-align: center;
    border: 1px solid {main_color}44;
  }}
  .meta-row {{ font-size: 12px; color: #475569; }}
  .meta-row b {{ color: #0F172A; font-size: 14px; }}
</style>
</head>
<body>
  <div class="score-card">
    <div class="ring-wrap">
      <svg class="ring-svg" viewBox="0 0 200 200">
        <circle cx="100" cy="100" r="82" fill="none" stroke="#E2E8F0" stroke-width="14"/>
        <circle cx="100" cy="100" r="82" fill="none" stroke="{main_color}" stroke-width="14"
                stroke-linecap="round"
                stroke-dasharray="{circumference}"
                stroke-dashoffset="{dash_offset:.2f}"
                style="transition: stroke-dashoffset 0.45s cubic-bezier(0.22,1,0.36,1);"/>
      </svg>
      <div class="notch" title="Vạch ngưỡng quyết định"></div>
      <div class="center-text">
        <div class="score-num">{score}</div>
        <div class="score-lbl">Điểm quy đổi (300–850)</div>
        <div class="score-diff">{diff_str} so với ngưỡng</div>
      </div>
    </div>
    <div class="info-panel">
      <div class="pill">{status_txt}</div>
      <div class="meta-row">Xác suất được duyệt<br><b>{prob*100:.1f}%</b></div>
      <div class="meta-row">Vạch ngưỡng xanh đậm<br><b>{th_score} điểm ({threshold*100:.0f}%)</b></div>
    </div>
  </div>
</body>
</html>
"""


def build_score_gauge(prob: float, threshold: float) -> go.Figure:
    score = int(round(300 + prob * 550))
    th_score = int(round(300 + threshold * 550))
    bar_color = "#16A34A" if prob >= threshold else "#DC2626"

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number+delta",
            value=score,
            delta={
                "reference": th_score,
                "font": {"size": 16},
                "increasing": {"color": "#16A34A"},
                "decreasing": {"color": "#DC2626"},
            },
            number={"font": {"size": 38, "family": "Fira Code", "color": "#0F172A"}},
            title={"text": "ĐIỂM TÍN DỤNG (300 – 850)", "font": {"size": 12, "color": "#475569"}},
            gauge={
                "axis": {"range": [300, 850], "tickwidth": 1, "tickcolor": "#94A3B8", "tickfont": {"size": 10, "color": "#475569"}},
                "bar": {"color": bar_color, "thickness": 0.25},
                "bgcolor": "#F8FAFC",
                "borderwidth": 1,
                "bordercolor": "#CBD5E1",
                "steps": [
                    {"range": [300, 550], "color": "rgba(220, 38, 38, 0.14)"},
                    {"range": [550, 650], "color": "rgba(217, 119, 6, 0.14)"},
                    {"range": [650, 740], "color": "rgba(29, 78, 216, 0.14)"},
                    {"range": [740, 850], "color": "rgba(22, 163, 74, 0.14)"},
                ],
                "threshold": {"line": {"color": "#0F172A", "width": 2.5}, "thickness": 0.75, "value": th_score},
            },
        )
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=20, r=20, t=35, b=5),
        height=205,
    )
    return fig


def explain_risk(row: dict, prob: float, threshold: float) -> list[str]:
    reasons = []
    if row["Credit_History"] == 0:
        reasons.append("Cảnh báo quy tắc: Lịch sử tín dụng bằng 0 (`Credit_History = 0`).")
    total_inc = row["ApplicantIncome"] + row["CoapplicantIncome"]
    annual_inc = total_inc * 12.0
    loan_val = row["LoanAmount"] * 1000.0
    if annual_inc > 0 and loan_val > 5.0 * annual_inc:
        reasons.append(f"Cảnh báo quy tắc: Số tiền vay ({loan_val:,.0f}) vượt quá 5 lần thu nhập năm ({annual_inc:,.0f}).")
    if prob < threshold and not reasons:
        reasons.append(f"Xác suất được duyệt ({prob * 100:.1f}%) thấp hơn ngưỡng quyết định ({threshold * 100:.0f}%).")
    return reasons


pipeline = load_pipeline()

# Sidebar
st.sidebar.markdown("### 🏦 DT03 — Nhóm 05")
st.sidebar.caption("Khẩu vị Rủi ro Ngân hàng")
threshold = st.sidebar.slider(
    "Ngưỡng quyết định duyệt vay",
    min_value=0.30,
    max_value=0.80,
    value=0.50,
    step=0.05,
    help="Ngưỡng xác suất tối thiểu để duyệt vay. Tăng ngưỡng giúp giảm duyệt nhầm hồ sơ rủi ro (Precision tăng) nhưng dễ bỏ sót hồ sơ tốt (Recall giảm).",
)
y_true_sb, y_prob_sb = get_test_predictions()
y_pred_sb = (y_prob_sb >= threshold).astype(int)
prec = precision_score(y_true_sb, y_pred_sb, zero_division=0)
rec = recall_score(y_true_sb, y_pred_sb, zero_division=0)
_, fp_err, fn_err, _ = confusion_matrix(y_true_sb, y_pred_sb).ravel()

s1, s2 = st.sidebar.columns(2)
s1.metric(
    "Precision",
    f"{prec * 100:.1f}%",
    help="Độ chính xác khi duyệt: Trong số hồ sơ AI khuyên duyệt, có bao nhiêu % thực sự được phê duyệt trong lịch sử. Precision cao giúp giảm Sai số Loại I (duyệt nhầm hồ sơ không đạt).",
)
s2.metric(
    "Recall",
    f"{rec * 100:.1f}%",
    help="Độ phủ hồ sơ đạt: Trong toàn bộ hồ sơ được phê duyệt thực tế, AI giữ lại được bao nhiêu %. Recall cao giúp giảm Sai số Loại II (từ chối nhầm hồ sơ đạt).",
)
st.sidebar.caption(f"Tập Test (123 hồ sơ): Duyệt nhầm không đạt **{fp_err}** | Bỏ sót hồ sơ đạt **{fn_err}**")

if threshold <= 0.40:
    st.sidebar.info("Chính sách Nới lỏng: Dễ duyệt vay, ưu tiên Recall.")
elif threshold >= 0.65:
    st.sidebar.warning("Chính sách Thắt chặt: Lọc gắt hồ sơ không đạt, ưu tiên Precision.")
else:
    st.sidebar.success("Chính sách Cân bằng: Khuyến nghị mặc định.")

tab1, tab2, tab3 = st.tabs(["Thẩm định Hồ sơ", "Chấm hàng loạt (CSV)", "Phân tích Mô hình"])

PRESETS = {
    "normal": dict(app_inc=6000, co_inc=2000, loan=140, term=360, ch=1, area="Urban"),
    "bad_credit": dict(app_inc=25000, co_inc=5000, loan=150, term=360, ch=0, area="Urban"),
    "high_loan": dict(app_inc=2000, co_inc=0, loan=350, term=360, ch=1, area="Rural"),
}


def apply_preset(name: str) -> None:
    p = PRESETS[name]
    st.session_state["k_app_inc"] = p["app_inc"]
    st.session_state["k_co_inc"] = p["co_inc"]
    st.session_state["k_loan"] = p["loan"]
    st.session_state["k_term"] = p["term"]
    st.session_state["k_ch"] = p["ch"]
    st.session_state["k_area"] = p["area"]


if "k_app_inc" not in st.session_state:
    apply_preset("normal")

with tab1:
    b1, b2, b3 = st.columns(3)
    b1.button("Hồ sơ chuẩn (Tốt)", width="stretch", on_click=apply_preset, args=("normal",))
    b2.button("Ca biên: Nợ xấu cũ", width="stretch", on_click=apply_preset, args=("bad_credit",))
    b3.button("Ca biên: Vay > 5x thu nhập", width="stretch", on_click=apply_preset, args=("high_loan",))

    left_col, right_col = st.columns([1.1, 1], gap="medium")

    with left_col:
        with st.container(border=True):
            st.markdown("#### Thông số Hồ sơ Cốt lõi")
            c1, c2 = st.columns(2)
            app_income = c1.number_input(
                "Thu nhập chính / tháng (USD)", 0, 100000, step=500, key="k_app_inc",
                help="Thu nhập hàng tháng của người đứng tên vay chính (ApplicantIncome)."
            )
            co_income = c2.number_input(
                "Thu nhập đồng vay / tháng (USD)", 0, 100000, step=500, key="k_co_inc",
                help="Thu nhập hàng tháng của người đồng vay/bảo lãnh (CoapplicantIncome). Nhập 0 nếu vay cá nhân."
            )
            loan_amount = c1.number_input(
                "Số tiền xin vay (nghìn USD)", 1, 2000, step=10, key="k_loan",
                help="Tổng số tiền muốn vay, tính theo đơn vị nghìn USD (VD: 140 = 140,000 USD)."
            )
            loan_term = c2.selectbox(
                "Kỳ hạn trả góp (tháng)", [120, 180, 240, 300, 360, 480], key="k_term",
                help="Thời gian trả hết khoản vay (tính theo tháng). Kỳ hạn dài giúp giảm tiền góp hàng tháng (EMI)."
            )

            credit_history = st.radio(
                "Lịch sử tín dụng (Credit_History)",
                options=[1, 0],
                horizontal=True,
                format_func=lambda x: "Tốt (1 — Không nợ xấu)" if x == 1 else "Xấu (0 — Từng nợ xấu)",
                key="k_ch",
                help="Yếu tố quan trọng nhất trong mô hình: 1 là chưa từng nợ xấu/trả chậm; 0 là từng có lịch sử nợ xấu.",
            )

            with st.expander("Thông tin bổ sung (nhân khẩu học & tài sản)"):
                e1, e2 = st.columns(2)
                property_area = e1.selectbox(
                    "Khu vực",
                    ["Urban", "Semiurban", "Rural"],
                    key="k_area",
                )
                education = e2.selectbox("Học vấn", ["Graduate", "Not Graduate"])
                gender = e1.selectbox("Giới tính", ["Male", "Female"])
                married = e2.selectbox("Hôn nhân", ["Yes", "No"])
                dependents = e1.selectbox("Người phụ thuộc", ["0", "1", "2", "3+"])
                self_employed = e2.selectbox("Tự kinh doanh", ["No", "Yes"])

    raw_row = {
        "Gender": gender,
        "Married": married,
        "Dependents": dependents,
        "Education": education,
        "Self_Employed": self_employed,
        "ApplicantIncome": app_income,
        "CoapplicantIncome": co_income,
        "LoanAmount": loan_amount,
        "Loan_Amount_Term": loan_term,
        "Credit_History": float(credit_history),
        "Property_Area": property_area,
    }
    feat_df = add_loan_features(pd.DataFrame([raw_row]))
    prob = float(pipeline.predict_proba(feat_df[NUMERIC_FEATURES + CATEGORICAL_FEATURES])[0, 1])
    approved = prob >= threshold

    with right_col:
        with st.container(border=True):
            if approved:
                st.markdown(
                    f"""
<div class="decision-approve">
  <div style="font-size:0.75rem;text-transform:uppercase;letter-spacing:0.06em;">Kết luận Thẩm định</div>
  <div style="font-size:1.25rem;font-weight:700;margin-top:2px;">DUYỆT KHOẢN VAY • {prob * 100:.1f}%</div>
</div>
""",
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f"""
<div class="decision-reject">
  <div style="font-size:0.75rem;text-transform:uppercase;letter-spacing:0.06em;">Kết luận Thẩm định</div>
  <div style="font-size:1.25rem;font-weight:700;margin-top:2px;">TỪ CHỐI KHOẢN VAY • {prob * 100:.1f}%</div>
</div>
""",
                    unsafe_allow_html=True,
                )

            components.html(build_score_ring_html(prob, threshold, approved), height=240)

            st.markdown(
                f"""
<div class="kpi-row">
  <div class="kpi-item">
    <div class="kpi-label">Tổng thu nhập
      <span class="tip-wrap"><span class="tip-icon">?</span>
        <span class="tip-box"><b>Total_Income:</b> Tổng thu nhập hàng tháng của người vay chính + người đồng vay, giúp đánh giá năng lực tài chính chung.</span>
      </span>
    </div>
    <div class="kpi-val">${feat_df['Total_Income'].iloc[0]:,.0f}</div>
  </div>
  <div class="kpi-item">
    <div class="kpi-label">Nợ / Thu nhập
      <span class="tip-wrap"><span class="tip-icon">?</span>
        <span class="tip-box"><b>Loan_to_Income:</b> Tỷ lệ giữa tổng khoản vay và thu nhập tháng. Tỷ lệ càng cao thì áp lực trả nợ càng lớn, làm giảm khả năng được duyệt.</span>
      </span>
    </div>
    <div class="kpi-val">{feat_df['Loan_to_Income'].iloc[0]:.1f}x</div>
  </div>
  <div class="kpi-item">
    <div class="kpi-label">Gốc ước tính (EMI)
      <span class="tip-wrap"><span class="tip-icon">?</span>
        <span class="tip-box"><b>EMI ước tính:</b> Khoản gốc chia đều mỗi tháng (= Khoản vay / Kỳ hạn, chưa tính lãi suất). Dùng để ước lượng áp lực chi trả hàng tháng.</span>
      </span>
    </div>
    <div class="kpi-val">{feat_df['EMI'].iloc[0]:,.0f}</div>
  </div>
</div>
""",
                unsafe_allow_html=True,
            )

            reasons = explain_risk(raw_row, prob, threshold)
            if reasons:
                st.warning("**Cảnh báo rủi ro:**\n- " + "\n- ".join(reasons))

def render_batch_results(df_raw: pd.DataFrame, key_prefix: str, cached_probs=None) -> None:
    """Chấm điểm hàng loạt và hiển thị bảng kết quả có tô màu nổi bật."""
    try:
        df_res = df_raw.copy()
        if cached_probs is not None:
            probs = cached_probs
        else:
            feat_up = add_loan_features(df_res)
            probs = pipeline.predict_proba(feat_up[NUMERIC_FEATURES + CATEGORICAL_FEATURES])[:, 1]
        decisions = ["Duyet" if p >= threshold else "Tu choi" for p in probs]
        df_res["Quyet_Dinh"] = decisions
        df_res["Diem_Tin_Dung"] = [int(round(300 + p * 550)) for p in probs]
        df_res["Xac_Suat_Duyet (%)"] = (probs * 100).round(1)

        m1, m2, m3, m4 = st.columns(4)
        n_ok = sum(1 for d in decisions if d == "Duyet")
        n_rej = len(df_res) - n_ok
        m1.metric("Tổng hồ sơ", len(df_res))
        m2.metric("Được duyệt", n_ok, f"{n_ok / len(df_res) * 100:.1f}%")
        m3.metric("Bị từ chối", n_rej, f"{n_rej / len(df_res) * 100:.1f}%", delta_color="inverse")
        loc = m4.radio(
            "Lọc hiển thị:",
            ["Tất cả", "Chỉ Từ chối", "Chỉ Duyệt"],
            horizontal=True,
            key=f"{key_prefix}_filter",
        )

        # Đưa các cột kết quả quan trọng lên đầu bảng để dễ nhìn
        priority_cols = [c for c in ["Loan_ID", "Quyet_Dinh", "Diem_Tin_Dung", "Xac_Suat_Duyet (%)", "Credit_History", "ApplicantIncome", "LoanAmount"] if c in df_res.columns]
        other_cols = [c for c in df_res.columns if c not in priority_cols]
        df_ordered = df_res[priority_cols + other_cols]

        # Chỉ hiển thị các cột cốt lõi trên màn hình để vừa khít 100% chiều ngang (không bị cắt cột)
        display_cols = [
            c for c in [
                "Loan_ID", "Quyet_Dinh", "Diem_Tin_Dung", "Xac_Suat_Duyet (%)",
                "Credit_History", "ApplicantIncome", "CoapplicantIncome", "LoanAmount",
                "Loan_Amount_Term", "Property_Area"
            ] if c in df_ordered.columns
        ]
        df_display_src = df_ordered[display_cols]

        if loc == "Chỉ Từ chối":
            df_view = df_display_src[df_display_src["Quyet_Dinh"] == "Tu choi"].head(50)
        elif loc == "Chỉ Duyệt":
            df_view = df_display_src[df_display_src["Quyet_Dinh"] == "Duyet"].head(50)
        else:
            df_view = df_display_src.head(50)

        def style_row(row: pd.Series) -> list[str]:
            if row["Quyet_Dinh"] == "Tu choi":
                return ["background-color: #FEF2F2; color: #7F1D1D;"] * len(row)
            return [""] * len(row)

        def style_decision(val: str) -> str:
            if val == "Duyet":
                return "background-color: #BBF7D0; color: #14532D; font-weight: 700;"
            return "background-color: #FECACA; color: #7F1D1D; font-weight: 700;"

        def style_score(val: float) -> str:
            if val >= 740:
                return "background-color: #BBF7D0; color: #14532D; font-weight: 700;"
            if val >= 650:
                return "background-color: #BFDBFE; color: #1E3A8A; font-weight: 700;"
            if val >= 550:
                return "background-color: #FDE68A; color: #78350F; font-weight: 700;"
            return "background-color: #FECACA; color: #7F1D1D; font-weight: 700;"

        def style_prob(val: float) -> str:
            if val >= threshold * 100:
                return "background-color: #DCFCE7; color: #166534; font-weight: 700;"
            return "background-color: #FECACA; color: #991B1B; font-weight: 700;"

        def style_credit(val: float) -> str:
            if val == 0:
                return "background-color: #FECACA; color: #7F1D1D; font-weight: 700;"
            if val == 1:
                return "background-color: #DCFCE7; color: #166534; font-weight: 600;"
            return ""

        fmt = {"Xac_Suat_Duyet (%)": "{:.1f}%"}
        for int_col in ["Credit_History", "ApplicantIncome", "CoapplicantIncome", "LoanAmount", "Loan_Amount_Term"]:
            if int_col in df_view.columns:
                fmt[int_col] = "{:,.0f}"

        styled = (
            df_view.style
            .apply(style_row, axis=1)
            .map(style_decision, subset=["Quyet_Dinh"])
            .map(style_score, subset=["Diem_Tin_Dung"])
            .map(style_prob, subset=["Xac_Suat_Duyet (%)"])
            .format(fmt, na_rep="—")
        )
        if "Credit_History" in df_view.columns:
            styled = styled.map(style_credit, subset=["Credit_History"])

        st.dataframe(styled, width="stretch", height=430, hide_index=True)

        st.download_button(
            "📥 Tải toàn bộ kết quả CSV",
            df_ordered.to_csv(index=False).encode("utf-8-sig"),
            "ket_qua_tham_dinh.csv",
            "text/csv",
            key=f"{key_prefix}_dl",
        )
    except KeyError as e:
        st.error(f"File CSV thiếu cột bắt buộc: {e}. Vui lòng dùng đúng cấu trúc như `data/loan_data.csv`.")


with tab2:
    sub_upload, sub_sample = st.tabs(["📂 Tải lên File CSV từ máy", "⚡ Test nhanh 614 Khách mẫu"])
    with sub_upload:
        up = st.file_uploader("Chọn file CSV cùng cấu trúc (có cột ApplicantIncome, LoanAmount, Credit_History...)", type=["csv"])
        if up is not None:
            render_batch_results(pd.read_csv(up), "upload")
    with sub_sample:
        st.caption("Demo tính năng chấm hàng loạt trên toàn bộ 614 hồ sơ gốc (`data/loan_data.csv`). Lưu ý: độ chính xác mô hình được đánh giá riêng trên 123 hồ sơ Test.")
        df_sample, sample_probs = load_sample_scored()
        render_batch_results(df_sample, "sample", cached_probs=sample_probs)

with tab3:
    view_mode = st.radio(
        "Chọn góc nhìn phân tích:",
        ["So sánh 6 Mô hình & Đặc trưng", "Precision–Recall & Ma trận Nhầm lẫn"],
        horizontal=True,
        label_visibility="collapsed",
        help="Chuyển đổi nhanh giữa bảng đối chứng 6 thuật toán (Kinh điển vs Hiện đại) và biểu đồ điều chỉnh ngưỡng rủi ro.",
    )

    if view_mode == "So sánh 6 Mô hình & Đặc trưng":
        st.markdown(
            '<span style="font-size:0.88rem;color:#475569;">Đối chứng 3 mô hình Kinh điển vs 3 mô hình Hiện đại trên tập Test (123 hồ sơ) '
            '<span class="tip-wrap"><span class="tip-icon">?</span>'
            '<span class="tip-box"><b>Mục tiêu CLO2 vs CLO3:</b> So sánh trực tiếp nhóm Kinh điển (Logistic, k-NN, Decision Tree) với Hiện đại (Random Forest, ExtraTrees, Deep MLP BatchNorm+Dropout). ExtraTrees đạt ROC-AUC cao nhất (0.8858).</span>'
            '</span></span>',
            unsafe_allow_html=True,
        )
        comparison = pd.DataFrame(
            [
                {"Mô hình": "ExtraTreesClassifier (Hiện đại)", "Precision": 0.8317, "Recall": 0.9882, "F1": 0.9032, "ROC_AUC": 0.8858},
                {"Mô hình": "KNeighborsClassifier (Kinh điển)", "Precision": 0.8617, "Recall": 0.9529, "F1": 0.9050, "ROC_AUC": 0.8783},
                {"Mô hình": "LogisticRegression (Kinh điển)", "Precision": 0.8400, "Recall": 0.9882, "F1": 0.9081, "ROC_AUC": 0.8734},
                {"Mô hình": "RandomForestClassifier (Hiện đại)", "Precision": 0.8469, "Recall": 0.9765, "F1": 0.9071, "ROC_AUC": 0.8709},
                {"Mô hình": "DecisionTreeClassifier (Kinh điển)", "Precision": 0.8632, "Recall": 0.9647, "F1": 0.9111, "ROC_AUC": 0.8025},
                {"Mô hình": "Deep MLP BatchNorm+Dropout (Hiện đại)", "Precision": 0.8384, "Recall": 0.9765, "F1": 0.9022, "ROC_AUC": 0.7985},
            ]
        )
        st.dataframe(comparison, width="stretch", height=245)

        c_l, c_r = st.columns(2)
        with c_l:
            st.markdown(
                '<span style="font-size:0.85rem;font-weight:600;color:#0F172A;">So sánh ROC-AUC &amp; F1-Score '
                '<span class="tip-wrap"><span class="tip-icon">?</span>'
                '<span class="tip-box"><b>ROC-AUC:</b> Điểm đo khả năng phân biệt 2 nhóm Duyệt/Từ chối (gần 1.0 càng tốt). <b>F1-Score:</b> Trung bình điều hòa giữa Precision và Recall tại ngưỡng 0.50.</span>'
                '</span></span>',
                unsafe_allow_html=True,
            )
            fig_m = go.Figure()
            fig_m.add_trace(go.Bar(name="ROC-AUC", x=comparison["Mô hình"], y=comparison["ROC_AUC"], marker_color="#1D4ED8"))
            fig_m.add_trace(go.Bar(name="F1-Score", x=comparison["Mô hình"], y=comparison["F1"], marker_color="#16A34A"))
            fig_m.update_layout(
                barmode="group",
                height=275,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#0F172A", size=11),
                yaxis=dict(range=[0.7, 1.0]),
                margin=dict(l=20, r=20, t=20, b=30),
            )
            st.plotly_chart(fig_m, width="stretch")

        with c_r:
            st.markdown(
                '<span style="font-size:0.85rem;font-weight:600;color:#0F172A;">Top 8 Đặc trưng Quan trọng (Feature Importance) '
                '<span class="tip-wrap"><span class="tip-icon">?</span>'
                '<span class="tip-box"><b>Feature Importance:</b> Bảng xếp hạng mức độ đóng góp của từng thông tin vào quyết định của ExtraTrees. Credit_History đứng số 1.</span>'
                '</span></span>',
                unsafe_allow_html=True,
            )
            imp_df = get_feature_importance_df()
            fig_imp = go.Figure(
                go.Bar(x=imp_df["Importance"], y=imp_df["Feature"], orientation="h", marker_color="#1E3A8A")
            )
            fig_imp.update_layout(
                height=275,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#0F172A", size=11),
                margin=dict(l=20, r=20, t=20, b=30),
            )
            st.plotly_chart(fig_imp, width="stretch")
    else:
        st.markdown(
            '<span style="font-size:0.88rem;color:#475569;">Tác động của Ngưỡng (Threshold) lên Độ chính xác & Sai số Loại I / Loại II '
            '<span class="tip-wrap"><span class="tip-icon">?</span>'
            '<span class="tip-box"><b>Giải thích khi bảo vệ:</b> Kéo ngưỡng lên cao giúp giảm Sai số Loại I (duyệt nhầm nợ xấu), nhưng tăng Sai số Loại II (từ chối nhầm khách tốt). Ngân hàng chọn ngưỡng theo khẩu vị rủi ro từng thời kỳ.</span>'
            '</span></span>',
            unsafe_allow_html=True,
        )
        y_true_t, y_prob_t = get_test_predictions()
        c_pr, c_cm = st.columns(2)
        with c_pr:
            ths, precs, recs = get_pr_curve_data()
            fig_pr = go.Figure()
            fig_pr.add_trace(go.Scatter(x=ths, y=precs, mode="lines+markers", name="Precision (Độ chính xác)", line=dict(color="#1D4ED8", width=3)))
            fig_pr.add_trace(go.Scatter(x=ths, y=recs, mode="lines+markers", name="Recall (Độ phủ khách tốt)", line=dict(color="#16A34A", width=3)))
            fig_pr.add_vline(x=threshold, line_dash="dash", line_color="#DC2626", annotation_text=f"Ngưỡng {threshold:.2f}")
            fig_pr.update_layout(
                title=f"Precision – Recall Trade-off (Ngưỡng {threshold:.2f})",
                xaxis_title="Ngưỡng duyệt vay (Threshold)",
                yaxis_title="Điểm số (0 – 1)",
                yaxis=dict(range=[0.2, 1.05]),
                height=420,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#0F172A"),
                margin=dict(l=20, r=20, t=50, b=40),
            )
            st.plotly_chart(fig_pr, width="stretch")

        with c_cm:
            y_pred_t = (y_prob_t >= threshold).astype(int)
            cm = confusion_matrix(y_true_t, y_pred_t)
            tn, fp, fn, tp = cm.ravel()
            z_text = [
                [f"Đúng: {tn}<br>(Từ chối hồ sơ N)", f"Loại I (FP): {fp}<br>(Duyệt nhầm hồ sơ N)"],
                [f"Loại II (FN): {fn}<br>(Từ chối hồ sơ Y)", f"Đúng: {tp}<br>(Duyệt hồ sơ Y)"],
            ]
            fig_cm = go.Figure(
                data=go.Heatmap(
                    z=cm,
                    x=["Dự đoán: Từ chối (0)", "Dự đoán: Duyệt (1)"],
                    y=["Thực tế: Không đạt (N)", "Thực tế: Được duyệt (Y)"],
                    text=z_text,
                    texttemplate="%{text}",
                    colorscale=[[0, "#EFF6FF"], [1, "#1D4ED8"]],
                    showscale=False,
                )
            )
            fig_cm.update_layout(
                title=f"Ma trận Nhầm lẫn tại Ngưỡng {threshold:.2f}",
                height=420,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#0F172A"),
                margin=dict(l=20, r=20, t=50, b=40),
            )
            st.plotly_chart(fig_cm, width="stretch")
