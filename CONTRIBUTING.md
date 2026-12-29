# 贡献指南

感谢你参与 Sprint 的建设。本指南约定仓库结构、本地开发与验证、Issue 与 PR 规范，以及多 Agent 协同流程，确保人类开发者与 Coding Agent 使用同一套权威源与验收标准。

---

## 1. 仓库结构与核心引擎域

本仓库采用分层单一权威源（Layered SSOT）组织，包含两个独立构建的项目：

| 路径 | 职责 |
| --- | --- |
| `packages/engine/` | 独立 Python 3.12 发行包 `sprint-engine`（导入名 `sprint.engine`，基于 DSPy 3.5.1 + GEPA 0.1.4） |
| `apps/docs/` | Fumadocs 静态工程手册、SSOT 驱动的新版引擎文档（`content/docs/engine/`）、LikeC4 `/architecture/` 浏览器与 `llms.txt`（旧设计稿已只读归档于 `content/docs/archive/engine-v0-design/`） |
| `architecture/` | 架构注册表（`registry/*.yaml`）、Schema、ADR 与确定性生成视图（`generated/*`） |
| `tools/harness/` | 校验器、生成器、v1 Wire ID 守卫与公共 API 快照 CLI |
| `openspec/` | OpenSpec 2.x 基线规格与进行中的变更提案 |
| `.agents/skills/` | 跨工具 Agent 工作流技能（规划、实现、审计、视图同步） |

> `src/sprint/` 是 PEP 420 共享命名空间，**禁止**放置 `src/sprint/__init__.py`。

### 7 个核心引擎域

| 域（`area:*`） | 注册模块 ID | 架构层级 | 职责 |
| --- | --- | --- | --- |
| `area:storage` | `storage` | `foundation` | 契约与持久化存储、编解码、v1 Wire 类型定义 |
| `area:runtime` | `runtime` | `runtime` | 执行运行时与网关、并发、用量、取消与异常分类 |
| `area:core` | `core` | `domain` | 程序资产与数据治理、快照、对照库、任务定义 |
| `area:evaluation` | `evaluation` | `domain` | 评分与独立评价、指标聚合、历史回放 |
| `area:diagnostics` | `diagnostics` | `domain` | 离线诊断与样本集、复核排序与补样建议 |
| `area:optimization` | `optimization` | `integration` | 优化器与搜索集成（GEPA 为当前内置优化器之一）、反思与反馈 |
| `area:engine` | `engine` | `workflow` | 引擎入口与工作流编排（`OptimizationEngine`、`workflows/*`） |

文件到模块、适用不变量（`INV-*`）、测试与导出符号的精确映射见 [`architecture/generated/agent-index.json`](architecture/generated/agent-index.json)。

---

## 2. 本地开发环境与验证命令

只修改 Python 引擎时无需安装 Node.js；只维护文档站点时无需安装 Python 包。

### 引擎验证（从仓库根目录执行）

```sh
uv run --directory packages/engine ruff check src tests examples
uv run --directory packages/engine mypy src
uv run --directory packages/engine pytest
uv run --directory packages/engine lint-imports
uv run --directory packages/engine python tests/packaging/verify.py
```

### 架构 Harness 校验

```sh
uv run --directory packages/engine python ../../tools/harness/cli.py validate
uv run --directory packages/engine python ../../tools/harness/cli.py generate
uv run --directory packages/engine python ../../tools/harness/cli.py check
uv run --directory packages/engine python ../../tools/harness/cli.py check --base-ref <git-ref>
uv run --directory packages/engine pytest ../../tools/harness/tests -v
```

> **注意**：`architecture/generated/` 为确定性生成产物，**禁止手工编辑**，请始终通过 `cli.py generate` 更新。

### 文档站点构建

```sh
cd apps/docs
npm ci
npm run build
```

---

## 3. Issue 编写规范

所有待办事项、问题反馈与路线图规划统一在 **GitHub Issues** 管理，不再在文档或代码中分散记录临时 TODO。

### 原生 Issue Type 与标签规范

本仓库已启用 **GitHub 原生 Issue Type**（`Feature` / `Bug` / `Task`），不再使用冗余的 `type:*` 标签：

- **原生 Issue Type**
  - `Feature`：新功能、能力规划与架构提案（RFC）
  - `Bug`：缺陷修复
  - `Task`：技术债、重构与文档/工程任务
- **辅助分类标签（按需附加）**
  - `tech-debt`：技术债与重构任务（通常配合 `Task`）
  - `rfc`：架构提案与重大设计讨论（通常配合 `Feature` 或 `Task`）
  - `docs`：文档与工程手册更新（通常配合 `Task`）
- **领域标签（`area:*`，至少选一个）**
  - `area:storage`、`area:runtime`、`area:core`、`area:evaluation`、`area:diagnostics`、`area:optimization`、`area:engine`、`area:docs`

### Issue 模板

提交前请选择对应表单模板（位于 [`.github/ISSUE_TEMPLATE/`](.github/ISSUE_TEMPLATE/)）：

- 缺陷报告：[`bug.yml`](.github/ISSUE_TEMPLATE/bug.yml)（自动设置 `type: Bug`）
- 功能规划：[`feature.yml`](.github/ISSUE_TEMPLATE/feature.yml)（自动设置 `type: Feature`）
- 架构提案：[`rfc.yml`](.github/ISSUE_TEMPLATE/rfc.yml)（自动设置 `type: Feature` + `rfc` 标签）
- 技术债：[`tech-debt.yml`](.github/ISSUE_TEMPLATE/tech-debt.yml)（自动设置 `type: Task` + `tech-debt` 标签）

技术债与路线图任务统一通过 GitHub Issues 管理（如 `gh issue list --label tech-debt`，参见 Issues `#11`–`#18`），注明背景、证据路径与明确的验收标准（Exit Criteria）。文档任务可使用清晰的标题前缀（如 `[Docs]`）并附加 `docs` 标签。

---

## 4. 变更与 PR 规范

### GitHub Issue ↔ OpenSpec 联动工作流

需求、缺陷与技术债均从 GitHub Issue 出发，与 OpenSpec 变更目录双向追溯：

1. **创建/认领 Issue**：明确原生 Issue Type、`area:*` 与验收标准，得到编号 `#<N>`。
2. **命名 OpenSpec 变更**：在 `openspec/changes/issue-<N>-<slug>/` 下创建变更提案（如 `issue-11-remove-cycles`），并在 `proposal.md` 中写明 `Refs #<N>`。
3. **域内实现与审计**：严格按 `tasks.md` 与模块边界实现，补齐 `INV-*` 测试，并由 `sprint-auditor` 完成独立对抗式审查。
4. **同步视图并闭环 PR**：更新注册表/生成视图并通过 `cli.py check`；在 PR 正文关联对应的 OpenSpec 变更/归档路径，并使用 `Closes #<N>` 自动关闭 Issue。

### 标准执行步骤

1. **规划（OpenSpec 变更提案）**：阅读 `architecture/generated/agent-index.json`、`openspec/specs/` 与 `architecture/registry/invariants.yaml`，在 `openspec/changes/issue-<N>-<slug>/` 下编写 `proposal.md`、增量 `spec.md`、`design.md` 和 `tasks.md`，明确影响域与 `INV-*`。
2. **域内实现**：严格在声明的模块边界内执行 `tasks.md`，为每个触及的 `INV-*` 补充或更新验证测试。
3. **独立审计**：使用 `sprint-auditor` 从干净上下文对抗式审查差异（对照 OpenSpec 增量、`INV-*`、Griffe 公共 API 差异与 `import-linter` 契约）。
4. **同步视图与验证**：若架构发生变化，更新 `architecture/registry/*.yaml` 并运行 `cli.py generate` 与 `cli.py check`；归档已完成的 OpenSpec 变更。

### PR 要求

- 使用 [`.github/pull_request_template.md`](.github/pull_request_template.md) 填写变更说明。
- **标题**：简洁中文动宾短语，必要时注明域或关联变更（例如：`修复并发搜索下反思材料隔离问题`）。
- **闭环关联**：在 PR 正文中列出关联的 OpenSpec 变更/归档路径，并使用 `Closes #<issue>` 或 `Refs #<issue>` 关联对应 Issue。
- **影响域与 `INV-*` 自检**：明确列出受影响的模块 ID 与已验证的关键不变量（尤其 `INV-001` 测试集隔离、`INV-002` 金标排除、`INV-003` v1 Wire ID 不变性）。
- **兼容红线**：
  - **禁止**在无迁移 ADR 与 `--allow-breaking-wire-change` 的情况下删除或重命名 v1 持久化 Wire 类型 ID（`classification_engine.*`）。
  - **禁止**将开发/Harness 依赖加入 `packages/engine/pyproject.toml` 的 `[project].dependencies`（仅保留 `dspy==3.5.1` 与 `gepa==0.1.4`）。
  - **禁止**引入新的循环依赖（参考 Issue `#11`）或放宽 `import-linter` 契约与 `INV-*` 测试来绕过检查。
  - **禁止**提交真实业务样本、凭据或原始模型调用日志。

---

## 5. 多 Agent 协同指引

本仓库采用跨工具统一的 Agent 规则，**不要**创建 `CLAUDE.md` 或 `.cursor/` / `.claude/` 等重复技能目录：

- 仓库级总规则：[`AGENTS.md`](AGENTS.md)
- 子包规则：[`packages/engine/AGENTS.md`](packages/engine/AGENTS.md)、[`apps/docs/AGENTS.md`](apps/docs/AGENTS.md)、[`architecture/AGENTS.md`](architecture/AGENTS.md)
- 影响路由索引（改代码前必读）：[`architecture/generated/agent-index.json`](architecture/generated/agent-index.json)
- 跨工具工作流技能：`.agents/skills/`
  - `sprint-planner`：探索影响面并编写 OpenSpec 提案
  - `sprint-implementer`：按模块边界执行实现与测试
  - `sprint-auditor`：独立只读审计（不修改生产代码）
  - `sprint-view-sync`：同步注册表、重新生成视图、运行 Harness 检查并归档变更
- 规格与变更目录：[`openspec/`](openspec/)
