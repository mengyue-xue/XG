# 多黏菌素E甲磺酸钠达标风险预测模型（V3 · Streamlit）

基于随机森林（Random Forest）+ 8 项常规指标的二分类达标预测网页（**V3 终稿口径**）。
输入 8 项给药前常规指标，实时输出达标概率、达标判定与 SHAP 瀑布图（达标概率分解，class 1）。

> 本文件夹与论文终稿《最终内容_含第四章_V3口径_5000字内_终稿.docx》口径完全一致：
> 148 例 / 202 条、8 特征（含 Lymphocyte、不含 ALB）、阈值 0.8355、
> 随机森林 300 棵树、SHAP 解释类别 1（基线 E[f(X)]=0.865，示例 f(x)=0.919，对应论文图 4-9）。

## 文件说明

| 文件 | 作用 |
|---|---|
| `app.py` | Streamlit 主程序（入口文件，V3 口径） |
| `rf_model.pkl` | V3 随机森林模型（300 棵树、8 特征，166,677 字节，约 163 KB） |
| `traindata.csv` | V3 训练集 143 条（8 特征 + Outcome），兼作 SHAP interventional 背景数据 |
| `requirements.txt` | Python 依赖（与已成功部署的环境一致） |

## 模型信息（V3）

- **结局定义**：`Css,avg ≥ 2 mg/L`（PopPK 群体典型值 η=0 的模型估算暴露，非实测稳态 AUC 或谷浓度）。
- **特征顺序（不可更改）**：`WBC, ALT, BUN, GGT, PLT, TBIL, BMI, Lymphocyte`，由相关性热图去共线联合 RFE 从 19 个候选特征中筛出。
- **防泄漏**：建模已排除清除率 CL、其构成协变量与给药剂量，故本工具只需给药前常规指标。
- **最终解释模型**：随机森林（300 棵树），训练集 AUC 0.869、验证集 AUC 0.871、乐观度 0.156。
  （验证集 AUC 最高为 SVM 0.909，但重复交叉验证仅 0.618±0.066、稳定性最差，故未作为最终解释模型。）
- **判定阈值**：0.8355（训练集约登指数最大处，**非默认 0.5**；正文四舍五入约 0.836）。
- **SHAP 瀑布图**：解释类别 1（达标概率），interventional TreeSHAP，背景为 V3 训练集全部 143 条，
  基线 E[f(X)]=0.865；与论文图 4-9 同源。红条推高达标概率、蓝条降低。
- **数据集**：148 例 / 202 条；训练 143 条 / 103 例（20 例未达标，EPV=2.5），
  验证 59 条 / 45 例（6 例未达标），患者级分组划分。
- **注意**：验证集仅 6 例未达标，DeLong 21 组比较经 Bonferroni 校正后均无统计学意义；
  缺乏外部验证，本工具现阶段定位为研究性辅助手段，不用于临床剂量调整。

## 一、本地运行

```bash
pip install -r requirements.txt
streamlit run app.py
```

浏览器会自动打开 `http://localhost:8501`。默认输入为论文图 4-9 的示例样本
（WBC 8.42、ALT 12.0、BUN 14.24、GGT 27.0、PLT 196、TBIL 8.0、BMI 23.7、Lymphocyte 0.97），
点击「预测」可复现达标概率 0.919、判定「达标 YES」与对应 SHAP 瀑布图（E[f(X)]=0.865）。

## 二、部署到 Streamlit Cloud（推荐，免费）

1. 注册 / 登录 [GitHub](https://github.com)，新建一个公开仓库（例如 `cms-predictor-v3`，建议**空仓库、不要勾选 README**）。
2. 把本文件夹里的**全部 4 个文件**上传到仓库根目录：
   - 网页上传：仓库页面 → `Add file` → `Upload files`，选中全部文件拖入；
   - 或命令行：
     ```bash
     git init
     git remote add origin https://github.com/<你的用户名>/<仓库名>.git
     git add .
     git commit -m "V3 model"
     git branch -M main
     git push -u origin main
     ```
3. 注册 / 登录 [Streamlit Cloud](https://share.streamlit.io)（可用 GitHub 账号直接登录）。
4. 点击 **New app** → 依次选择：仓库、分支 `main`、主文件 `app.py`。
5. **关键一步：点开 Advanced settings → Python version 选 `3.11`**。Streamlit Cloud 默认可能用 3.13/3.14，太新会导致 pillow 等包源码编译失败（报错 `Failed to build pillow ... zlib`）。
6. 点 **Deploy**。等待构建完成，即可得到形如 `https://<用户名>-<仓库名>-<哈希>.streamlit.app` 的公开链接。

> 已部署的应用若报错，进入应用左下角 **Manage app → Settings → Python version** 改成 3.11，保存后自动重启重建。
>
> 依赖按 `requirements.txt` 精确固定。若仍出现 pillow 编译失败，把 Python 版本改成 3.10 再试。
>
> 注意：仓库里**不要**残留旧版 `app.py`、`rf_model.pkl` 或 `traindata.csv`，必须用本文件夹 4 个文件整体替换。

## 三、更新网站内容

以后在 GitHub 网页上直接编辑 `app.py` 或重新上传文件（commit），Streamlit Cloud 会自动重新部署，无需手动操作。

> **重要：`app.py`、`rf_model.pkl`、`traindata.csv` 必须一起更新。**
> - `app.py` 定义了 8 个输入项与阈值 0.8355；
> - `rf_model.pkl` 是 V3 模型（8 特征、300 棵树，166,677 字节）；
> - `traindata.csv` 既作训练数据备份，也作 SHAP 背景（143 条，缺了会导致瀑布图失败）。
>
> 用文件大小快速判断模型版本：
> - **V3 终稿版（本文件夹，正确）**：`rf_model.pkl` 约 **163 KB**（166,677 字节），8 特征含 Lymphocyte；
> - **旧 V5 版**：约 **275 KB**（281,215 字节），8 特征含 ALB、无 Lymphocyte、阈值 0.8604。
>
> 本 `app.py` 会读取模型的 `feature_names_in_` 自动决定输入项；模型未同步时页面会显示提示而不报错，
> 但论文对应的正确版本仍需上传 V3 的 8 特征 pkl。
>
> 论文中的旧网址 `https://vw5npyhthp6qtktdzknrja.streamlit.app/` 对应 V5 口径，
> 用本文件夹重新部署后，请把论文正文中的网址更新为新链接。

## 注意

- 本工具现阶段定位为研究性辅助手段与后续前瞻性验证的可复现原型，不用于临床剂量调整；
  实际决策须结合实测血药浓度、AUC 估算与患者病情综合评估。
- 若 `rf_model.pkl` 在不同 scikit-learn 版本下加载报错，请保持训练与部署环境版本一致（`scikit-learn>=1.5` 通常兼容）。
- 页面美化全部用 CSS 实现，未用裸 `<div>` 包裹 Streamlit 组件，以避免点击预测触发重绘（rerun）时出现 `Failed to execute 'removeChild'` 前端错误。如需进一步美化，请沿用 CSS 选择器方式。
