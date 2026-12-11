# 多黏菌素E甲磺酸钠达标风险预测模型（Streamlit）

基于随机森林（Random Forest）+ Boruta Confirmed 9 个协变量的二分类达标预测网页。
输入 9 项患者指标，实时输出达标概率、判定结果与 SHAP 瀑布图解释。

## 文件说明

| 文件 | 作用 |
|---|---|
| `app.py` | Streamlit 主程序（入口文件） |
| `rf_model.pkl` | 训练好的随机森林模型（400 棵树，输入 9 特征） |
| `traindata.csv` | 训练数据集（备份，供核查，运行不依赖） |
| `requirements.txt` | Python 依赖 |
| `.streamlit/config.toml` | 界面主题配置（蓝灰配色、衬线字体） |

## 模型信息

- 特征顺序（**不可更改**）：`CL, BUN, Cr, TBIL, PLT, Lymphocyte, Weight, BMI, ALB`
- CL 为研究群体药代动力学最终模型估算值，非 Garonzik 文献公式。
- 类别定义：1 = 达标，0 = 不达标。默认阈值 0.50（验证集敏感度 0.865、特异度 0.600、准确度 0.772，AUC 0.794）。
- 验证集 57 条/45 例，各模型间 DeLong 检验差异均无统计学意义（P>0.05）。

## 一、本地运行

```bash
cd 网页部署_GitHub
pip install -r requirements.txt
streamlit run app.py
```

## 二、部署到 Streamlit Cloud（推荐，免费）

1. 注册 / 登录 [GitHub](https://github.com)，新建一个公开仓库（例如 `cms-predictor`，建议**空仓库、不要勾选 README**）。
2. 把本文件夹里的 **全部内容**（含隐藏的 `.streamlit` 文件夹）上传到该仓库根目录：
   - 网页上传：仓库页面 → `Add file` → `Upload files`，选中全部文件拖入；
   - 或命令行：
     ```bash
     git init
     git remote add origin https://github.com/<你的用户名>/<仓库名>.git
     git add .
     git commit -m "init"
     git branch -M main
     git push -u origin main
     ```
3. 注册 / 登录 [Streamlit Cloud](https://share.streamlit.io)（可用 GitHub 账号直接登录）。
4. 点击 **New app** → 依次选择：仓库、分支 `main`、主文件 `app.py`。
5. **关键一步：点开 Advanced settings（高级设置）→ Python version 选 `3.11`**（本项目的版本）。Streamlit Cloud 默认可能用 3.13/3.14，太新会导致 pillow 等包源码编译失败（报错 `Failed to build pillow ... zlib`）。
6. 点 **Deploy**。等待构建完成，即可得到形如 `https://<用户名>-<仓库名>-<哈希>.streamlit.app` 的公开链接。

> 已部署的应用若报错，进入应用左下角 **Manage app → Settings → Python version** 改成 3.11，保存后会自动重启重建。
>
> 依赖按 `requirements.txt` 精确固定（`streamlit==1.67.0` 会拉 pillow 12.x 现成 wheel，不再触发 zlib 编译）。若仍失败，把 Python 版本改成 3.10 再试。
>
> 注意：仓库里**不要**残留旧的 requirements（例如带 `xgboost`、`streamlit~=1.30.0` 的旧版），否则会拉回 pillow 10.4.0 导致编译失败。必须用本文件夹里的新版 `requirements.txt` 覆盖。

## 三、更新网站内容

以后在 GitHub 网页上直接编辑 `app.py` 或重新上传文件（commit），Streamlit Cloud 会自动重新部署，无需手动操作。

## 注意

- 本工具仅用于科研演示，不替代临床决策。
- 若 `rf_model.pkl` 在不同 scikit-learn 版本下加载报错，请保持训练与部署环境版本一致（`scikit-learn>=1.5` 通常兼容）。
- 页面美化全部用 CSS 实现，未用裸 `<div>` 包裹 Streamlit 组件，以避免点击预测触发重绘（rerun）时出现 `Failed to execute 'removeChild'` 前端错误。如需进一步美化，请沿用 CSS 选择器方式，不要用 `st.markdown('<div>')` + `st.markdown('</div>')` 把原生组件包起来。
