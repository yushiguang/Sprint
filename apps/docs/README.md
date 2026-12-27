# Sprint · 分类系统工程手册

面向研发人员的中文技术文档。从一条条件退款请求出发，讨论离散搜索、梯度与解码、标签边界、规则归纳、GEPA、蒸馏、灰度与反馈。全书使用重写的教学案例和模拟数字，不包含原始会话或线上业务数据。

## 目录与维护

- [案例与阅读路线](content/docs/index.mdx)
- [模型与优化基础](content/docs/foundations)
- [语义与业务规则](content/docs/semantics)
- [GEPA 与提示词优化](content/docs/optimization)
- [评测、灰度与反馈](content/docs/operations)
- [技术方案 · 分类提示词优化引擎](content/docs/engine/architecture.mdx)
- [术语与文献](content/docs/reference.mdx)

技术方案保留了设计阶段的示例包名 `classification_engine`。实际发行包为 `sprint-engine`，业务代码使用 `from sprint.engine import OptimizationEngine`，详见[引擎接入说明](../../packages/engine/README.md)。

使用 [Fumadocs Spacious](https://www.fumadocs.dev/docs/ui/layouts/spacious)、Next.js 静态导出、Geist 本地字体和 KaTeX。根路径和 `/docs/` 共享 `content/docs/index.mdx`，直接显示导读。文章放在 `content/docs/`，在对应的 `meta.json` 指定顺序。站内链接使用 `/docs/...`，不要手工添加 `/Sprint`。

`search.json` 在编译时从文章标题与正文段落生成，浏览器本地匹配，无需搜索服务。公开内容的源文件与搜索索引都可被读取，禁止提交原始标注数据、凭据或非公开聊天链接。

## 本地运行

从仓库根目录进入 `apps/docs/`，使用 Node.js 22.14+（22.x）和 npm。

```sh
npm ci
npm run dev
```

开发服务器默认使用根路径。按 Pages 环境验证时，在同一个 shell 里运行：

```sh
export NEXT_PUBLIC_BASE_PATH=/Sprint
npm run typecheck
npm run build
npm run check
```

`check` 检查导读双入口、目录与搜索索引的文章覆盖、站内链接与资源路径、片段锚点和公式渲染。产物目录为 `out/`。可将该目录映射到静态服务器的 `/Sprint/` 预览；直接以 `/` 托管这次构建会缺少子路径。

## GitHub Pages

1. 仓库管理员首次在 **Settings → Pages → Build and deployment → Source** 选择 **GitHub Actions**，并确保仓库允许 Actions 和 `github-pages` 环境从 `master` 部署。工作流不创建站点、不请求管理权限，也不使用 `GITHUB_TOKEN` 开通 Pages。
2. [Handbook Pages](../../.github/workflows/pages.yml) 对涉及站点或其工作流的 PR 只执行构建和检查。相关改动推送到 `master` 或在 Actions 页选 `master` 手动执行时，上传 `out/`，再由独立部署任务发布；只有部署任务申请 `pages: write` 和 `id-token: write`。
3. 若主分支构建时尚未启用 Pages，先完成第 1 步，再手动运行工作流。以部署任务返回的 `page_url` 为准，核验首页、深层页面刷新和中文搜索跳转。仓库名或托管路径改变时同步修改工作流中的 `NEXT_PUBLIC_BASE_PATH`，不要带结尾斜杠。
