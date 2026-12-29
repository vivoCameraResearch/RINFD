# RINFD 学术项目主页（Project Page）使用与上线指南

本目录是论文 **No Critic, Real Data: Reference-Informed Few-Step Diffusion Distillation**（对应 Overleaf `RINFD_icml` 最新手稿）的纯静态学术项目主页，目标部署位置为 **`https://github.com/vivoCameraResearch/RINFD`** 的 **`gh-pages` 分支**（线上地址：**https://vivocameraresearch.github.io/RINFD/**），训练与推理代码位于同仓库的 **`main` 分支**（本地 `/Users/inf/Desktop/RINFD`）。

---

## 1. 目录结构与 Overleaf 原图映射

```text
RINFD-project-page/   (tracks vivoCameraResearch/RINFD -> gh-pages)
├── index.html                   # 主页核心文件（标题、链接、摘要、方法公式、表格、BibTeX）
├── .nojekyll                    # 保证 GitHub Pages 原样托管 static/ 静态资源
└── static/
    ├── css/index.css            # 页面样式表（颜色、字号、间距、卡片、表格高亮）
    ├── js/index.js              # 轮播图、选项卡切换、点击放大 Lightbox、复制 BibTeX 逻辑
    └── images/                  # 由 Overleaf RINFD_icml/material/*.pdf 矢量原图高清导出
        ├── favicon.svg
        ├── fig1_overview.png            <- material/FrameWork.pdf (2200×1668)
        ├── fig2_flow_qualitative.png    <- material/Main_results.pdf (2195×1538)
        ├── fig3_sdxl_ablation.png       <- material/Ablation.pdf (2179×1327)
        ├── fig6_sdxl_qualitative.png    <- material/additional_results_sdxl.pdf (1987×1918)
        └── fig7_flow_extra_qualitative.png <- material/additional_results.pdf (2192×1548)
```

---

## 2. 已关联的外部链接

- **Code**：`https://github.com/vivoCameraResearch/RINFD`
- **Models**：`https://huggingface.co/INF01/RINFD`
- **Author (`Yiwei Xie`)**：`https://yiweixie.github.io/`
- **Paper / arXiv**：暂保留 `Soon` 徽章，后续在 `index.html` 搜索 `publication-links` 替换为真实地址并删掉 `<span class="badge-soon">Soon</span>` 即可。

---

## 3. 推送更新说明（`main` 代码分支与 `gh-pages` 主页分支分离）

**首次推送空仓库时，务必先推 `main`，再推 `gh-pages`**：

```bash
# 1. 推送训练/推理代码到 main 分支（会成为默认分支）
git -C /Users/inf/Desktop/RINFD push -u origin main

# 2. 推送项目主页到 gh-pages 分支（自动触发 GitHub Pages 部署）
git -C /Users/inf/Desktop/RINFD-project-page push -u origin gh-pages
```

推送完成后，在仓库页面确认：
- 右侧 **About** 填入 `https://vivocameraresearch.github.io/RINFD/`
- **Settings → Pages → Build and deployment → Source** 选择 **Deploy from a branch** → 分支 **`gh-pages`**、目录 **`/ (root)`**

线上地址：**https://vivocameraresearch.github.io/RINFD/**
