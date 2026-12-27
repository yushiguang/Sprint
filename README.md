# Sprint · 分类系统工程手册

面向研发人员的中文技术文档。从一条条件退款请求出发，讨论离散搜索、梯度与解码、标签边界、规则归纳、GEPA、蒸馏、灰度与反馈。全书使用重写的教学案例和模拟数字，不包含原始会话或线上业务数据。

## 分类提示词优化引擎

仓库同时提供可独立安装的 Python 包 `classification-engine`。使用 CPython 3.12、DSPy 3.5.1 和 GEPA 0.1.4，不依赖文档站或 Node.js。业务环境可在仓库根目录执行 `python -m pip install .`。开发和验证使用 [uv](https://docs.astral.sh/uv/)：

```sh
uv sync --locked
uv run python examples/offline.py
uv run pytest
uv run python tests/packaging/verify.py
```

[离线示例](examples/offline.py)用脚本回答运行官方 GEPA，比较原版与候选，重开 SQLite 后召回复核项、查看补样建议并提交模拟人工裁决。示例中的准确率由预设回答决定，不代表业务提升。

### 业务调用

1. **建档**：`OptimizationEngine(storage=storage).create_task(task_id, task)` 登记 `ClassificationTask`。数据各分区用 `dspy.Example(...).with_inputs(...)` 明确输入；`sample_id` 唯一，金标不进输入。业务实现 [TaskStorage](src/classification_engine/storage.py) 的五个操作，[SQLite](examples/sqlite_storage.py) 仅作示例。权限、保留策略、真实网关重试和费用上限由业务控制。
2. **优化或评价**：注入 `task_lm` 和 `reflection_lm`，调用 `engine.optimize(task_id, mode="search")`；用 `mode="run"` 一次完成搜索和独立测试。也可用 `evaluate_program` 评价已有程序，或用 `replay_predictions` 零推理复算历史预测。外部预测的训练来源需由导入方核查。搜索目前限单线程，独立评价可用 `RuntimeConfig(evaluation_num_threads=...)`。
3. **诊断**：把开发数据的报告 ID 交给 `SampleSetPlan`，传入 `optimize(..., sample_plan=plan)` 或 `diagnose(task_id, plan=plan)`。相同来源按 `family_id` 去重。`LOW_MARGIN` 需要完整可比的类别概率；只有置信度时用 `LOW_CONFIDENCE`。`SUSPECTED_LABEL` 是复核建议，不会自动改标。
4. **恢复**：`view = OptimizationEngine(storage=storage).load_task(task_id)` 固定一次修订，按需访问 `view.datasets`、`programs`、`runs`、`results`、`samples` 和 `diagnostics`。列表按 `next_cursor` 翻页。`apply_reviews` 和 `add_samples` 生成新快照；用 `baseline_program_id` 指定历史候选，启动新执行而非续跑搜索内部状态。详见[三进程测试](tests/workflows/test_persisted.py)。
5. **并发与故障**：写入时传 `expected_revision=view.revision`。同一逻辑请求重投要复用原 `run_id` 创建新的 `ExecutionControl`。`CommitUnconfirmed` 时先用 `resolve_commit` 核对提交，不要换 ID 重跑。已确认部分结果从 `view.runs.get(run_id).partial` 读取。

### 真实试验前

冻结授权数据、实体隔离规则、原版程序、评价指标、模型配置和预算，分别为搜索与独立评价设置网关硬限额。使用同一待验 wheel 核对实际请求、计费、取消、存储事务、对照组复核和候选退化。不要把真实样本、凭据或原始模型日志提交到仓库。自定义程序需通过可信工厂恢复，无法安全序列化的闭包不作为任务资产保存。离线测试通过不等于业务验收或上线批准。

## 目录与维护

- [案例与阅读路线](content/docs/index.mdx)
- [模型与优化基础](content/docs/foundations)
- [语义与业务规则](content/docs/semantics)
- [GEPA 与提示词优化](content/docs/optimization)
- [评测、灰度与反馈](content/docs/operations)
- [技术方案 · 分类提示词优化引擎](content/docs/engine/architecture.mdx)
- [术语与文献](content/docs/reference.mdx)

使用 [Fumadocs Spacious](https://www.fumadocs.dev/docs/ui/layouts/spacious)、Next.js 静态导出、Geist 本地字体和 KaTeX。根路径和 `/docs/` 共享 `content/docs/index.mdx`，直接显示导读。文章放在 `content/docs/`，在对应的 `meta.json` 指定顺序。站内链接使用 `/docs/...`，不要手工添加 `/Sprint`。

`search.json` 在编译时从文章标题与正文段落生成，浏览器本地匹配，无需搜索服务。公开内容的源文件与搜索索引都可被读取，禁止提交原始标注数据、凭据或非公开聊天链接。

## 本地运行

使用 Node.js 22.14+（22.x）和 npm。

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
2. [Handbook Pages](.github/workflows/pages.yml) 对目标为 `master` 的 PR 只执行构建和检查。推送到 `master` 或在 Actions 页选 `master` 手动执行时，上传 `out/`，再由独立部署任务发布；只有部署任务申请 `pages: write` 和 `id-token: write`。
3. 若主分支构建时尚未启用 Pages，先完成第 1 步，再手动运行工作流。以部署任务返回的 `page_url` 为准，核验首页、深层页面刷新和中文搜索跳转。仓库名或托管路径改变时同步修改工作流中的 `NEXT_PUBLIC_BASE_PATH`，不要带结尾斜杠。
