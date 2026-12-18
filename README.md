# 多黏菌素E甲磺酸钠达标风险预测模型（V5 · Streamlit）

基于随机森林（Random Forest）+ 8 项常规指标的二分类达标预测网页（**V5 抗过拟合口径**）。
输入 8 项给药前常规指标，实时输出达标概率、达标判定与 SHAP 瀑布图（未达标概率分解）。

> 本文件夹已按最新版单文件网页（`CMS达标预测_V5_RF.html`）的口径同步更新：
> 8 特征、阈值 0.8604、400 棵树、SHAP 解释类别 0（未达标）。网页与本项目数值一致。

## 文件说明

| 文件 | 作用 |
|---|---|
| `app.py` | Streamlit 主程序（入口文件，V5 口径） |
| `rf_model.pkl` | V5 随机森林模型（400 棵树、8 特征，约 275 KB） |
| `traindata.csv` | V5 训练集 139 条（8 特征 + Outcome），兼作 SHAP interventional 背景数据 |
| `requirements.txt` | Python 依赖 |
| `.streamlit/config.toml` | 界面主题配置（蓝灰配色、衬线字体） |

## 模型信息（V5）

- **结局定义**：`Css,avg ≥ 2 mg/L`（共识暴露口径，群体典型值 η=0 的模型估算暴露，非实测稳态 AUC）。
- **特征顺序（不可更改）**：`BMI, WBC, PLT, ALB, TBIL, ALT, GGT, BUN`，均由 RFECV + VIF 筛选。
- **防泄漏**：建模已排除清除率 CL、其构成协变量与给药剂量，故本工具只需给药前常规指标。
- **最优模型**：随机森林（400 棵树），验证集 AUC 0.849（95%CI 0.698–0.986）。
- **判定阈值**：0.8604（训练集约登指数最大处，**非默认 0.5**；因达标率约 87%、类别高度不平衡）。
- **SHAP 瀑布图**：解释类别 0（未达标概率），interventional TreeSHAP，背景为训练集全 139 条，
  基线 E[f(x)]=0.133；与论文图 4-7 同源。红条推高未达标概率、蓝条降低。
- **数据集**：训练集 139 条 / 验证集 58 条（患者级分组划分）。
- **注意**：验证集仅 6 例未达标，模型间 AUC 差异经 Bonferroni 校正后无统计学意义；
  缺乏外部验证，本工具仅用于科研演示。

## 一、本地运行

```bash
cd 网页部署_GitHub
pip install -r requirements.txt
streamlit run app.py
```

浏览器会自动打开 `http://localhost:8501`。默认输入为论文图 4-7 的示例样本
（BMI 23.7、WBC 8.42、PLT 196、ALB 36.9、TBIL 8、ALT 12、GGT 27、BUN 14.24），
点击「预测」可复现未达标概率 0.093 与对应 SHAP 瀑布图。

## 二、部署到 Streamlit Cloud（推荐，免费）

1. 注册 / 登录 [GitHub](https://github.com)，新建一个公开仓库（例如 `cms-predictor-v5`，建议**空仓库、不要勾选 README**）。
2. 把本文件夹里的**全部内容**（含隐藏的 `.streamlit` 文件夹与 `.python-version`）上传到仓库根目录：
   - 网页上传：仓库页面 → `Add file` → `Upload files`，选中全部文件拖入；
   - 或命令行：
     ```bash
     git init
     git remote add origin https://github.com/<你的用户名>/<仓库名>.git
     git add .
     git commit -m "V5 model"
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
> 注意：仓库里**不要**残留旧版 requirements（例如旧的特征/版本），否则会拉回不兼容的依赖。必须用本文件夹里的 `requirements.txt` 覆盖。

## 三、更新网站内容

以后在 GitHub 网页上直接编辑 `app.py` 或重新上传文件（commit），Streamlit Cloud 会自动重新部署，无需手动操作。

> **重要：`app.py`、`rf_model.pkl`、`traindata.csv` 必须一起更新。**
> - `app.py` 定义了 8 个输入项与阈值 0.8604；
> - `rf_model.pkl` 是 V5 模型（8 特征、400 棵树，约 281,215 字节）；
> - `traindata.csv` 既作训练数据备份，也作 SHAP 背景（139 条，缺了会导致瀑布图失败）。
>
> 用文件大小快速判断模型版本：
> - **V5 版（正确）**：`rf_model.pkl` 约 **275 KB**（281,215 字节），8 特征；
> - **旧 7 特征版**：约 **414 KB**（414,426 字节）。
>
> 本 `app.py` 会读取模型的 `feature_names_in_` 自动决定输入项；模型未同步时页面会显示提示而不报错，
> 但论文对应的正确版本仍需上传 V5 的 8 特征 pkl。

## 注意

- 本工具仅用于科研演示，不替代临床决策；实际决策须结合实测血药浓度、AUC 估算与患者病情综合评估。
- 若 `rf_model.pkl` 在不同 scikit-learn 版本下加载报错，请保持训练与部署环境版本一致（`scikit-learn>=1.5` 通常兼容）。
- 页面美化全部用 CSS 实现，未用裸 `<div>` 包裹 Streamlit 组件，以避免点击预测触发重绘（rerun）时出现 `Failed to execute 'removeChild'` 前端错误。如需进一步美化，请沿用 CSS 选择器方式。
- 原 7 特征版本已备份在同级目录 `网页部署_GitHub_备份V5前`，如需回退可从该目录恢复。
