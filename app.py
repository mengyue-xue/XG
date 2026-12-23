import warnings
warnings.filterwarnings("ignore")

import os
import streamlit as st
import joblib
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap

# ===================== 页面配置 =====================
st.set_page_config(
    page_title="多黏菌素E甲磺酸钠平均稳态血药浓度达标预测",
    page_icon=":pill:",
    layout="wide",
    initial_sidebar_state="collapsed",
)

plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = 15
plt.rcParams["axes.labelsize"] = 15
plt.rcParams["xtick.labelsize"] = 13
plt.rcParams["ytick.labelsize"] = 13

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# V3 终稿口径：8 项常规指标（相关性热图去共线 + RFE），随机森林 300 棵树
FEATURE_COLS = ["WBC", "ALT", "BUN", "GGT", "PLT", "TBIL", "BMI", "Lymphocyte"]

# V3 判定阈值：训练集约登指数最大处 0.8355（正文约 0.836，非默认 0.5）
THRESHOLD = 0.8355

# 输入规格：默认值取论文图 4-9 示例样本（验证集第 1 条，f(x)=0.919）；范围为 V3 训练集极值
INPUT_SPEC = {
    "WBC":        dict(label="WBC 白细胞 (10⁹/L)",          value=8.42,  min=0.18, max=34.84,  step=0.01, fmt="%.2f"),
    "ALT":        dict(label="ALT 丙氨酸转氨酶 (U/L)",       value=12.0,  min=2.5,  max=467.0,  step=0.1,  fmt="%.1f"),
    "BUN":        dict(label="BUN 尿素氮 (mmol/L)",         value=14.24, min=3.26, max=224.0,  step=0.01, fmt="%.2f"),
    "GGT":        dict(label="GGT γ-谷氨酰转肽酶 (U/L)",     value=27.0,  min=11.0, max=948.0,  step=0.1,  fmt="%.1f"),
    "PLT":        dict(label="PLT 血小板 (10⁹/L)",          value=196,   min=23.0, max=1125.0, step=1.0,  fmt="%.0f"),
    "TBIL":       dict(label="TBIL 总胆红素 (μmol/L)",      value=8.0,   min=3.1,  max=171.2,  step=0.1,  fmt="%.1f"),
    "BMI":        dict(label="BMI 体质指数 (kg/m²)",        value=23.7,  min=15.0, max=32.0,   step=0.1,  fmt="%.1f"),
    "Lymphocyte": dict(label="Lymphocyte 淋巴细胞 (10⁹/L)", value=0.97,  min=0.13, max=4.45,   step=0.01, fmt="%.2f"),
}

INPUT_GAP = 40

# ===================== 加载模型 / 背景数据 =====================
@st.cache_resource
def load_model():
    m = joblib.load(os.path.join(BASE_DIR, "rf_model.pkl"))
    return m

@st.cache_resource
def load_bg():
    # SHAP interventional 背景：V3 训练集 143 条，与论文图 4-9 同源
    d = pd.read_csv(os.path.join(BASE_DIR, "traindata.csv"))
    return d[[str(f) for f in FEATURE_COLS]]

model = load_model()
bg_df = load_bg()
if hasattr(model, "feature_names_in_"):
    FEATURE_COLS = [str(f) for f in model.feature_names_in_]

missing = [f for f in FEATURE_COLS if f not in INPUT_SPEC]
if missing:
    st.error("模型文件包含未定义的输入项：" + ", ".join(missing) + "，请确认 rf_model.pkl 与 app.py 已同步更新。")
    st.stop()

# ===================== 样式 =====================
PAGE_CSS = """
<style>
  .stApp { background: #f6f8fb; }
  .block-container { padding-top: 3.6rem; padding-bottom: 2rem; max-width: 1500px; }

  [data-testid="stHorizontalBlock"]:has([data-testid="stNumberInput"]) > [data-testid="stColumn"]:first-child {
    background: #eef2f7;
    border-radius: 16px;
    padding: 26px 26px 30px 26px;
  }
  .input-title {
    font-family: 'Times New Roman', 'Microsoft YaHei', serif;
    font-weight: 700;
    font-size: 1.7rem !important;
    color: #37474f;
    margin-bottom: 18px;
  }
  .main-title {
    font-family: 'Times New Roman', 'Microsoft YaHei', serif;
    font-weight: 800;
    font-size: 2.55rem;
    line-height: 1.3;
    color: #263238;
    margin: 10px 0 10px 0;
    letter-spacing: -0.5px;
  }
  .sub-title { color: #607d8b; font-size: 1.5rem !important; margin-bottom: 22px; font-weight: 600; }

  [data-testid="stNumberInput"] > div {
    background: #ffffff;
    border: 1px solid #d7dee6;
    border-radius: 9px;
  }
  [data-testid="stNumberInput"] label,
  [data-testid="stNumberInput"] [data-testid="stWidgetLabel"],
  [data-testid="stNumberInput"] [data-testid="stWidgetLabel"] * {
    font-family: 'Times New Roman','Microsoft YaHei',serif !important;
    color: #455a64 !important;
    font-size: 1.5rem !important;
    font-weight: 600 !important;
  }
  [data-testid="stNumberInput"] input {
    font-family: 'Times New Roman', serif;
    font-size: 1.3rem !important;
    font-weight: 600;
    color: #263238;
    padding-top: 11px !important;
    padding-bottom: 11px !important;
  }
  [data-testid="stNumberInput"] button { font-size: 1.25rem !important; }
  [data-testid="stElementContainer"]:has([data-testid="stNumberInput"]) {
    margin-bottom: __INPUT_GAP__px !important;
  }

  .stButton > button {
    border: 1.5px solid #b0bec5;
    border-radius: 24px;
    background: #ffffff;
    color: #263238;
    font-family: 'Times New Roman','Microsoft YaHei',serif;
    font-weight: 600;
    font-size: 1.45rem !important;
    padding: 0.7rem 1.6rem;
    transition: all .2s;
  }
  .stButton > button:hover {
    border-color: #1f4e79; color: #1f4e79; background: #f2f7fc;
  }

  .section-title {
    font-family: 'Times New Roman','Microsoft YaHei',serif;
    font-weight: 700; font-size: 1.55rem !important; color: #263238; margin: 22px 0 6px 0;
  }
  .result-line {
    font-family: 'Times New Roman','Microsoft YaHei',serif;
    font-size: 1.25rem !important; color: #37474f; margin: 4px 0;
  }
  .note {
    font-family: 'Times New Roman','Microsoft YaHei',serif;
    font-size: 1.35rem !important; color: #546e7a; line-height: 1.6; margin-top: 14px;
  }

  .verdict-card {
    border-radius: 18px;
    padding: 22px 26px 20px 26px;
    margin: 12px 0 10px 0;
    color: #ffffff;
    box-shadow: 0 8px 22px rgba(0, 0, 0, .16);
  }
  .verdict-yes { background: linear-gradient(135deg, #16a34a 0%, #065f46 100%); }
  .verdict-no  { background: linear-gradient(135deg, #dc2626 0%, #7f1d1d 100%); }
  .verdict-head {
    font-family: 'Times New Roman','Microsoft YaHei',serif;
    font-size: 1.4rem !important; font-weight: 700; letter-spacing: .3px;
  }
  .verdict-big {
    font-family: 'Times New Roman','Microsoft YaHei',serif;
    font-size: 3rem; font-weight: 800; line-height: 1.1; margin: 6px 0 4px 0;
  }
  .verdict-sub {
    font-family: 'Times New Roman','Microsoft YaHei',serif;
    font-size: 1.25rem !important; opacity: .94;
  }
  .verdict-bar {
    height: 12px; background: rgba(255, 255, 255, .32);
    border-radius: 8px; margin: 14px 0 6px 0; overflow: hidden;
  }
  .verdict-bar > i { display: block; height: 100%; background: #ffffff; border-radius: 8px; }
  .verdict-tip {
    font-family: 'Times New Roman','Microsoft YaHei',serif;
    font-size: 1.2rem !important; margin-top: 10px; padding-top: 10px;
    border-top: 1px solid rgba(255, 255, 255, .38); opacity: .96;
  }
  [data-testid="stImage"] { max-width: 640px; }
  hr { border: 0; border-top: 1px solid #e0e6ed; margin: 20px 0; }
</style>
"""
st.markdown(PAGE_CSS.replace("__INPUT_GAP__", str(INPUT_GAP)), unsafe_allow_html=True)


# ===================== 布局：左输入 / 右结果 =====================
left_col, right_col = st.columns([1, 1], gap="large")

with left_col:
    st.markdown('<div class="input-title">Please enter the patient\'s details ／ 请填写患者指标</div>',
                unsafe_allow_html=True)

    values = {}
    for feat in FEATURE_COLS:
        spec = INPUT_SPEC[feat]
        values[feat] = st.number_input(
            spec["label"],
            min_value=float(spec["min"]),
            max_value=float(spec["max"]),
            value=float(spec["value"]),
            step=float(spec["step"]),
            format=spec["fmt"],
            key=f"in_{feat}",
        )

with right_col:
    st.markdown('<div class="main-title">Colistimethate Sodium (CMS)<br>Target Attainment Predictor</div>',
                unsafe_allow_html=True)
    st.markdown('<div class="sub-title">多黏菌素E甲磺酸钠平均稳态血药浓度达标预测（V3）</div>',
                unsafe_allow_html=True)

    predict_btn = st.button("Predict Target Attainment ／ 预测是否达标", use_container_width=True)

    if predict_btn:
        input_df = pd.DataFrame([[values[f] for f in FEATURE_COLS]], columns=FEATURE_COLS)

        proba = model.predict_proba(input_df)[0]
        prob_yes = float(proba[1])   # 类别 1 = 达标
        prob_no = float(proba[0])    # 类别 0 = 不达标
        attained = prob_yes >= THRESHOLD

        st.markdown('<div class="section-title">📈 Predicted Result ／ 预测结果</div>',
                    unsafe_allow_html=True)

        if attained:
            card_cls = "verdict-yes"
            verdict_head = "预测判定 ／ Prediction Result"
            verdict_big = "达标 YES"
            verdict_tip = "模型估算达标概率较高；临床决策仍应结合实测血药浓度、AUC 估算与共识靶值综合判断。"
        else:
            card_cls = "verdict-no"
            verdict_head = "预测判定 ／ Prediction Result"
            verdict_big = "未达标 NO"
            verdict_tip = "模型估算达标概率偏低，提示可优先安排治疗药物监测（TDM）或剂量复核。"

        st.markdown(
            f'<div class="verdict-card {card_cls}">'
            f'<div class="verdict-head">{verdict_head}</div>'
            f'<div class="verdict-big">{verdict_big}</div>'
            f'<div class="verdict-sub">达标概率 (Yes) = <b>{prob_yes:.2%}</b>'
            f'　｜　不达标概率 (No) = <b>{prob_no:.2%}</b>'
            f'　｜　判定阈值 = {THRESHOLD:.4f}</div>'
            f'<div class="verdict-bar"><i style="width:{prob_yes * 100:.2f}%"></i></div>'
            f'<div class="verdict-tip">{verdict_tip}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        st.markdown("---")
        st.markdown('<div class="section-title">🔍 SHAP Explanation ／ SHAP 解释（达标概率分解，class 1）</div>',
                    unsafe_allow_html=True)

        try:
            # 与论文图 4-9 同源：interventional TreeSHAP，背景为 V3 训练集全部 143 条，
            # 解释类别 1（达标概率）。基线 E[f(X)]=0.865，示例样本 f(x)=0.919。
            try:
                masker = shap.maskers.Independent(bg_df, max_samples=len(bg_df))
                explainer = shap.TreeExplainer(model, data=masker,
                                               feature_perturbation="interventional",
                                               model_output="raw")
            except TypeError:
                # 旧版 shap 无 maskers/参数差异时回退（会抽样 100 条，基线略有差异）
                explainer = shap.TreeExplainer(model, data=bg_df,
                                               feature_perturbation="interventional",
                                               model_output="raw")
            sv = explainer.shap_values(input_df, check_additivity=False)
            ev = np.asarray(explainer.expected_value).reshape(-1)

            # 兼容不同 shap 版本：统一取「类别 1 = 达标」的 SHAP 值与基线
            if isinstance(sv, list):
                vals1 = np.asarray(sv[1])[0]
            else:
                arr = np.asarray(sv)
                if arr.ndim == 3:
                    vals1 = arr[0, :, 1]
                else:
                    vals1 = arr[0]
            vals1 = np.asarray(vals1).reshape(-1)
            base1 = float(ev[1]) if ev.size > 1 else float(ev[0])

            explanation = shap.Explanation(
                values=vals1,
                base_values=base1,
                data=input_df.values[0],
                feature_names=FEATURE_COLS,
            )

            fig = plt.figure(figsize=(8.4, 4.6))
            shap.waterfall_plot(explanation, max_display=len(FEATURE_COLS), show=False)
            plt.tight_layout()
            st.pyplot(fig, width='content')
            plt.close(fig)
        except Exception as e:
            st.warning(f"瀑布图绘制失败：{e}")
            st.info("请确认 shap 与 traindata.csv 已随 app.py 一同更新。")

    st.markdown("---")
    st.markdown(
        '<div class="note">⚠️ <b>Attention please ／ 注意</b>：'
        '本工具结局为群体典型值（η=0）补算的 Css,avg，非实测稳态血药浓度或实测 AUC；'
        '未达标事件仅 26 例、训练集 EPV=2.5，且缺乏外部验证。'
        '现阶段定位为研究性辅助手段与后续前瞻性验证的可复现原型，不用于临床剂量调整；'
        '临床决策仍应以实测血药浓度、AUC 估算与共识靶值为准。<br>'
        '<b>Disclaimer</b>: For research use only; not for clinical dose adjustment.</div>',
        unsafe_allow_html=True,
    )
