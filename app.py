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
    page_title="多黏菌素E甲磺酸钠达标风险预测模型",
    page_icon=":pill:",
    layout="wide",
    initial_sidebar_state="collapsed",
)

plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = 15            # SHAP 图内文字整体放大（论文截图更清晰）
plt.rcParams["axes.labelsize"] = 15
plt.rcParams["xtick.labelsize"] = 13
plt.rcParams["ytick.labelsize"] = 13

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# 最终模型：Boruta Confirmed 9 个协变量，顺序必须与训练时完全一致
FEATURE_COLS = ["CL", "BUN", "Cr", "TBIL", "PLT", "Lymphocyte", "Weight", "BMI", "ALB"]

# 默认判定阈值（与第四章结果一致：敏感度 0.865 / 特异度 0.600）
THRESHOLD = 0.50

# 各输入的推荐取值范围（基于训练集 145 条的四分位与极值，仅作输入约束）
INPUT_SPEC = {
    "CL":         dict(label="CL 清除率 (L/h)",          value=3.06,  min=0.0,  max=20.0,  step=0.01, fmt="%.2f"),
    "BUN":        dict(label="BUN 尿素氮 (mmol/L)",      value=11.34, min=0.0,  max=300.0, step=0.01, fmt="%.2f"),
    "Cr":         dict(label="Cr 肌酐 (μmol/L)",         value=78.5,  min=0.0,  max=600.0, step=0.1,  fmt="%.1f"),
    "TBIL":       dict(label="TBIL 总胆红素 (μmol/L)",   value=13.3,  min=0.0,  max=200.0, step=0.1,  fmt="%.1f"),
    "PLT":        dict(label="PLT 血小板 (10⁹/L)",       value=223.0, min=0.0,  max=1200.0,step=1.0,  fmt="%.0f"),
    "Lymphocyte": dict(label="Lymphocyte 淋巴细胞 (10⁹/L)", value=0.97, min=0.0, max=10.0, step=0.01, fmt="%.2f"),
    "Weight":     dict(label="Weight 体重 (kg)",         value=70.0,  min=10.0, max=150.0, step=0.5,  fmt="%.1f"),
    "BMI":        dict(label="BMI 体质指数 (kg/m²)",     value=23.7,  min=10.0, max=60.0,  step=0.1,  fmt="%.1f"),
    "ALB":        dict(label="ALB 白蛋白 (g/L)",         value=30.3,  min=5.0,  max=90.0,  step=0.1,  fmt="%.1f"),
}

# ===================== 样式 =====================
PAGE_CSS = """
<style>
  .stApp { background: #f6f8fb; }
  .block-container { padding-top: 1.6rem; padding-bottom: 2rem; max-width: 1500px; }

  /* 输入侧浅灰卡片（纯 CSS 定位左栏，不包裹组件树，避免 rerun 时 DOM 冲突） */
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
    line-height: 1.12;
    color: #263238;
    margin: 4px 0 10px 0;
    letter-spacing: -0.5px;
  }
  .sub-title { color: #607d8b; font-size: 1.5rem !important; margin-bottom: 22px; font-weight: 600; }

  /* 数字输入框：标签、框内数字整体放大 */
  [data-testid="stNumberInput"] > div {
    background: #ffffff;
    border: 1px solid #d7dee6;
    border-radius: 9px;
  }
  /* 字段标签（CL 清除率 (L/h) 等）——覆盖 stWidgetLabel 各种渲染结构，确保放大生效 */
  [data-testid="stNumberInput"] label,
  [data-testid="stNumberInput"] [data-testid="stWidgetLabel"],
  [data-testid="stNumberInput"] [data-testid="stWidgetLabel"] * {
    font-family: 'Times New Roman','Microsoft YaHei',serif !important;
    color: #455a64 !important;
    font-size: 1.5rem !important;
    font-weight: 600 !important;
  }
  /* 框内数字与加减按钮字号；上下加内边距让输入框更高更饱满 */
  [data-testid="stNumberInput"] input {
    font-family: 'Times New Roman', serif;
    font-size: 1.3rem !important;
    font-weight: 600;
    color: #263238;
    padding-top: 11px !important;
    padding-bottom: 11px !important;
  }
  [data-testid="stNumberInput"] button { font-size: 1.25rem !important; }
  /* 拉开每个指标之间的垂直间距，使 9 个指标整体高度贴近右栏结果区（参考图：铺满整栏） */
  [data-testid="stElementContainer"]:has([data-testid="stNumberInput"]) {
    margin-bottom: 20px !important;
  }

  /* 预测按钮 */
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

  /* 醒目的判定结果卡片（完整闭合 div，安全） */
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
  /* SHAP 瀑布图：限制显示宽度，避免撑满半栏后过大 */
  [data-testid="stImage"] { max-width: 640px; }
  hr { border: 0; border-top: 1px solid #e0e6ed; margin: 20px 0; }
</style>
"""
st.markdown(PAGE_CSS, unsafe_allow_html=True)


# ===================== 加载模型 =====================
@st.cache_resource
def load_model():
    return joblib.load(os.path.join(BASE_DIR, "rf_model.pkl"))

model = load_model()


# ===================== 布局：左输入 / 右结果 =====================
left_col, right_col = st.columns([1, 1], gap="large")   # 左右对半分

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
    st.markdown('<div class="sub-title">多黏菌素E甲磺酸钠达标风险预测</div>',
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
            verdict_tip = "该患者达标可能性较高，可按常规方案给药并维持随访监测。"
        else:
            card_cls = "verdict-no"
            verdict_head = "预测判定 ／ Prediction Result"
            verdict_big = "不达标 NO"
            verdict_tip = "该患者不达标风险较高，建议密切治疗药物监测并考虑个体化剂量调整。"

        st.markdown(
            f'<div class="verdict-card {card_cls}">'
            f'<div class="verdict-head">{verdict_head}</div>'
            f'<div class="verdict-big">{verdict_big}</div>'
            f'<div class="verdict-sub">达标概率 (Yes) = <b>{prob_yes:.2%}</b>'
            f'　｜　不达标概率 (No) = <b>{prob_no:.2%}</b>'
            f'　｜　判定阈值 = {THRESHOLD:.2f}</div>'
            f'<div class="verdict-bar"><i style="width:{prob_yes * 100:.2f}%"></i></div>'
            f'<div class="verdict-tip">{verdict_tip}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        st.markdown("---")
        st.markdown('<div class="section-title">🔍 SHAP Feature Importance ／ 特征贡献解释</div>',
                    unsafe_allow_html=True)

        try:
            explainer = shap.TreeExplainer(model)
            sv = explainer.shap_values(input_df, check_additivity=False)

            # 统一取「类别 1 = 达标」的 SHAP 值，兼容不同 shap 版本返回结构
            if isinstance(sv, list):
                values_yes = np.asarray(sv[1])[0]
                base = np.asarray(explainer.expected_value)[1]
            else:
                arr = np.asarray(sv)
                if arr.ndim == 3:
                    values_yes = arr[0, :, 1]
                    base = np.asarray(explainer.expected_value)[1]
                else:
                    values_yes = arr[0]
                    ev = np.asarray(explainer.expected_value).reshape(-1)
                    base = ev[1] if ev.size > 1 else ev[0]

            values_yes = np.asarray(values_yes).reshape(-1)
            base = float(np.asarray(base).reshape(-1)[0])

            explanation = shap.Explanation(
                values=values_yes,
                base_values=base,
                data=input_df.values[0],
                feature_names=FEATURE_COLS,
            )

            fig = plt.figure(figsize=(8.4, 4.6))
            shap.waterfall_plot(explanation, max_display=9, show=False)
            plt.tight_layout()
            st.pyplot(fig, width='content')
            plt.close(fig)
        except Exception as e:
            st.warning(f"瀑布图绘制失败：{e}")
            st.info("可尝试在 requirements.txt 中固定 shap==0.46.0 后重新部署。")

        st.markdown(
            '<div class="note">💡 <b>Interpretation ／ 图释</b>：'
            '红色条表示该指标使「达标」概率升高，蓝色条表示使「达标」概率降低；'
            'E[f(X)] 为模型基线输出，f(x) 为该患者的最终模型输出。</div>',
            unsafe_allow_html=True,
        )

    st.markdown("---")
    st.markdown(
        '<div class="note">⚠️ <b>Attention please ／ 注意</b>：'
        '本工具仅用于科研演示，不能替代临床判断。CL 由本研究的群体药代动力学最终模型估算，'
        '实际决策须结合患者病情综合评估。<br>'
        '<b>Disclaimer</b>: For research demonstration only; not a substitute for clinical judgment.</div>',
        unsafe_allow_html=True,
    )
