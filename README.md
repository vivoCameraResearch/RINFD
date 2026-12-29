# RINFD 学术项目主页（Project Page）使用与上线指南

本目录是论文 **No Critic, Real Data: Reference-Informed Few-Step Diffusion Distillation**（对应 Overleaf `RINFD_icml` 最新手稿）的纯静态学术项目主页，整体视觉与交互风格对齐 `ProbeGen`（Nerfies / Academic Project Page Template 风格），并内置了大图轮播、点击全屏放大、三骨干交互数据表、消融与配置切换、协同效果卡片及一键复制 BibTeX。

---

## 1. 目录结构与 Overleaf 原图映射

```text
RINFD-project-page/
├── index.html                   # 主页核心文件（标题、链接、摘要、方法公式、表格、BibTeX）
├── .nojekyll                    # 保证 GitHub Pages 原样托管 static/ 静态资源
├── .github/workflows/deploy.yml # GitHub Pages 自动部署工作流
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

## 2. 后续修改提醒与编辑位置

1. **待更新的 `a=0` 匹配对照数据（与 `experiments.tex` 注释保持一致）**：
   - 在 `index.html` 的 **SDXL Component & Bridge Ablations (Table 2)**（`#abl-sdxl`）底部 `Bridge-sampling control (a = 0, reconstruction-only)` 两行中，待合作者跑完匹配 v2 的 `a=0` 实验后，直接替换 `Base + T2D (a = 0)` 与 `Base + T2D (a = 0) + FD-SWD` 的数值即可。
2. **添加作者个人主页链接 / 通讯作者标记**：
   - 打开 `index.html` 搜索 `publication-authors`，将 `<a href="#BibTeX">` 替换为 Google Scholar 或个人主页 URL。
3. **填入 Paper PDF / arXiv / GitHub Code / HuggingFace 模型链接**：
   - 打开 `index.html` 搜索 `publication-links`，将对应按钮的 `href` 替换为真实链接，并删除 `<span class="badge-soon">Soon</span>`。
4. **替换插图或修改正文/表格**：
   - **换图**：直接覆盖 `static/images/` 下同名 PNG 文件即可（若需增删轮播页，在 `carousel-track` 内增删 `.carousel-slide`，圆点指示器会自动适配）。
   - **改数据/公式**：直接在 `index.html` 对应 `<table class="academic-table">` 或 `$$ ... $$`（支持 KaTeX LaTeX 数学公式）处修改。
5. **更新发表会议信息与 BibTeX**：
   - 在 `index.html` 底部 `#bibtex-code` 中补充 `booktitle` 或 `journal` 字段。

---

## 3. 如何免费上线让大家公开访问？（GitHub Pages，3 分钟完成）

### 方式 A：GitHub Pages（推荐）

1. 登录 GitHub，新建一个 **Public** 仓库（例如 `RINFD`）。
2. 在终端进入本文件夹并推送代码：
   ```bash
   cd /Users/inf/Desktop/RINFD-project-page
   git init
   git branch -M main
   git add .
   git commit -m "Update RINFD project page to ICML manuscript"
   git remote add origin https://github.com/<您的GitHub用户名>/RINFD.git
   git push -u origin main
   ```
3. 打开仓库 **Settings** → **Pages** → **Build and deployment > Source** 选择 **GitHub Actions**（已内置 `.github/workflows/deploy.yml`）。
4. 等待约 30 秒 Action 变绿，即可通过 `https://<您的GitHub用户名>.github.io/RINFD/` 公开访问；后续每次 `git push` 会自动同步更新。

### 方式 B：Cloudflare Pages / Vercel
- 直接上传 `RINFD-project-page` 文件夹或关联 GitHub 仓库（Build command 留空，Output directory 填 `.`），即可获得全球 CDN 链接。
