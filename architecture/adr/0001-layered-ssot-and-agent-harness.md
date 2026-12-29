# ADR-0001: Layered Single Source of Truth and Agent Harness

- **Status:** Accepted
- **Date:** 2026-12-29
- **Deciders:** Sprint maintainers
- **Supersedes:** None

## Context

Sprint（`packages/engine/` 下的 `sprint-engine`，32 个 Python 模块、约 19.5k LOC、
258 个已收集 pytest 用例，以及 `apps/docs/` 下的 Fumadocs 文档站）已从早期设计手册
演进为可安装的 V0.1 引擎（当前 `master` 合并至 PR #8 / `ce6337a`），具备一系列强正确性
与兼容性约束：测试集隔离、金标禁止入输入、v1 存储线协议标识不可变、乐观并发与
`CommitUnconfirmed` 恢复、取消语义与并发中止隔离、反思诊断隔离、严格输出解析以及
多进程恢复。

缺乏机器可读的架构基线会带来四类风险：

1. **文档漂移（Issue #13）**：`apps/docs/content/docs/engine/` 中仍保留早期“尚未发布”
   的设计说明，滞后于 PR #7 / PR #8 的实际实现。
2. **Agent 改动边界模糊**：编码 Agent 缺少紧凑、确定性的“源文件 → 域边界 / `INV-*` /
   验证测试”映射，容易误引入跨层依赖或破坏 v1 线协议兼容性。
3. **存量耦合（Issue #11、#12）**：存在 10 个超千行文件和若干存量循环依赖，缺少可执行
   的静态门禁时重构极易引入新环。
4. **多工具指令碎片化**：为不同 IDE 复制规则目录（`.cursor/`、`.claude/`、`CLAUDE.md`）
   会导致跨工具指令漂移。

## Decision

采用**分层单一权威源（Layered SSOT）+ 确定性 Agent Harness** 作为 Sprint 的基础架构治理框架：

1. **分层 SSOT（权威源 vs 生成视图 vs 叙述视图）：**
   - **权威注册表**（`architecture/registry/*.yaml`，由
     `architecture/registry/schemas/*.schema.json` Draft 2020-12 强校验）：
     - `modules.yaml` — 将 `packages/engine/src/sprint/engine/` 全部 32 个 `.py` 文件
       完整划分为 7 个单词域名：
       - `storage`（`foundation`）：契约与持久化存储
       - `runtime`（`runtime`）：执行运行时与网关
       - `core`（`domain`）：程序、资产与数据治理
       - `evaluation`（`domain`）：评分与独立评价
       - `diagnostics`（`domain`）：离线诊断与样本集
       - `optimization`（`integration`）：优化器与搜索集成（GEPA 仅为当前内置优化器实现之一，
         不将优化领域与 GEPA 强绑定）
       - `engine`（`workflow`）：引擎入口与工作流编排
     - `invariants.yaml` — 维护 `INV-001`..`INV-015` 强不变量及其真实 pytest nodeid
       / 静态检查。
     - `capabilities.yaml` — 维护能力生命周期状态（`shipped` / `pilot-pending` /
       `experimental` / `proposal`）。
   - **技术债与路线图待办统一归口 GitHub Issues**：不在仓库内维护重复的技术债 YAML，
     存量循环依赖（#11）、超千行文件拆分（#12）、Phase 4 文档重建（#13）、未来 PEP 420
     多包拆分（#14）、Pilot 验收（#15）与后续阶段能力提案（#16–#18）均通过 GitHub Issues
     + 原生 Issue Type（`Task` / `Bug` / `Feature`）与标签（`tech-debt`、`rfc`、`docs`、`area:*`）协作追踪。
   - **架构决策记录**：MADR 格式 ADR 存放于 `architecture/adr/`。
   - **确定性生成视图**（`architecture/generated/`，UTF-8 无转义、禁止手工修改）：
     `api-snapshot.json`、`agent-index.json` 与 `wire-types-v1.json`。
   - **交互式双视图（后续 Phase 4）**：LikeC4 架构图与 Fumadocs 文档站从权威注册表与
     生成快照派生，不再手抄易过期事实。

2. **OpenSpec 2.x 变更增量规范：**
   - 基线领域规范位于 `openspec/specs/`（`task-management`、`evaluation-scoring`、
     `optimization`、`diagnostics`）。
   - 非平凡变更先创建 OpenSpec 提案（`proposal.md`、delta `spec.md`、`design.md`、
     `tasks.md`），显式声明影响域、`INV-*` 与验证计划。

3. **跨 Agent 统一标准（`AGENTS.md` + `.agents/skills/`）：**
   - 分层 `AGENTS.md`（根目录 + `packages/engine/`、`apps/docs/`、`architecture/`）是
     唯一跨工具指令入口，不创建重复的 `CLAUDE.md` 或 IDE 专属目录。
   - 共享角色技能统一存放于 `.agents/skills/`（`sprint-planner`、`sprint-implementer`、
     `sprint-auditor`、`sprint-view-sync`）。

4. **可执行 Harness 与 CI 门禁：**
   - `tools/harness/cli.py` 提供 `validate`、`generate`、`check` 子命令，校验 JSON Schema、
     32/32 模块覆盖率、`INV-*` pytest nodeid 存在性、v1 线协议标识不可变、`import-linter`
     分层契约（仅对 GitHub Issue #11 追踪的存量循环依赖开白名单）、生成视图新鲜度以及
     PR 阶段的 `griffe check` 破坏性变更检测。
   - `packages/engine/pyproject.toml` `[project].dependencies` 严格保持仅含 `dspy==3.5.1`
     与 `gepa==0.1.4`；所有治理工具仅放在 `[dependency-groups].dev`。

5. **GitHub 作为协作中枢：**
   - 根目录 `CONTRIBUTING.md`、结构化 Issue 表单（`feature`、`bug`、`rfc`、`tech-debt`）
     与 PR 模板统一收敛需求、缺陷、技术债与变更评审流程。
   - `.github/workflows/harness.yml` 在不改动既有 `engine.yml` / `pages.yml` 检查名的
     前提下运行 Harness 门禁。

## Consequences

### Positive
- 权威源与生成视图分离并由 Schema / Harness 强校验，显著降低代码、文档与 Agent 指令漂移。
- `optimization` 域名与具体优化器解耦，便于未来在实验证据支撑下引入替代优化器（Issue #16）。
- 技术债与待办直接对接 GitHub Issues（#11–#18），消除本地 YAML 与 Issue 之间的双份维护。
- `agent-index.json`（UTF-8 可读中文）为人和 Agent 提供低 token 成本的精准影响路由。

### Negative / Trade-offs
- 涉及文件增删、公共 API 变化或不变量变更时，需同步更新 `architecture/registry/*.yaml`
  并运行 `cli.py generate`。
- 开发依赖增加 `griffe`、`import-linter`、`jsonschema`、`pyyaml`（不进入发行 wheel）。
- 历史文档归档与重建仍需在 Phase 4（Issue #13）完成。

## Alternatives Considered

- **仅维护叙述型 MDX 文档**：易静默漂移且无法在 CI 中确定性校验。
- **在注册表中额外维护独立技术债 YAML**：与 GitHub Issues 形成双写与状态同步负担，已改为直接归口 Issues。
- **将优化域命名为单一优化器名称**：会误导后续设计将领域语义强绑定于单一实现。
- **立即执行多包拆分（Issue #14）或大规模重写（Issue #11、#12）**：在 V0.1 真实业务试点
  （Issue #15）尚未完成前风险过高，先通过门禁锁定边界更稳妥。
