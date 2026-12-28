# 分类提示词优化引擎

本目录提供可独立安装的 Python 包 `sprint-engine`。使用 CPython 3.12、DSPy 3.5.1 和 GEPA 0.1.4，不依赖文档站或 Node.js。业务环境可在 `packages/engine/` 目录执行 `python -m pip install .`。以下命令也在此目录执行。开发和验证使用 [uv](https://docs.astral.sh/uv/)：

```sh
uv sync --locked
uv run python examples/offline.py
uv run pytest
uv run python tests/packaging/verify.py
```

[离线示例](examples/offline.py)用脚本回答运行官方 GEPA，比较原版与候选，重开 SQLite 后召回复核项、查看补样建议并提交模拟人工裁决。示例中的准确率由预设回答决定，不代表业务提升。

## 在业务项目中声明依赖

从旧版迁移时，将项目依赖 `classification-engine` 替换为 `sprint-engine`，并把导入前缀 `classification_engine` 改为 `sprint.engine`。旧导入路径不再提供；已保存的 v1 任务仍可直接读取，无需重写数据。`sprint` 是 PEP 420 共享命名空间，无需另装名为 `sprint` 的包。

同仓联调时，假设业务项目的 `pyproject.toml` 位于 `apps/api/`，可在该目录执行：

```sh
uv add --editable ../../packages/engine
```

这会把 `sprint-engine` 作为本地路径依赖加入业务项目。引擎内部模块不作为业务导入路径。其他仓库或部署环境建议安装已验证的 wheel，不依赖本地目录结构：

```sh
# 在 packages/engine 中构建，将 dist 下的 wheel 交付给业务环境
uv build
# 在业务环境中，从收到的制品目录安装
python -m pip install ./sprint_engine-0.1.0-py3-none-any.whl
```

尚未发布到公共包索引。也可以用 pip 直接从包含该目录的 Git 提交安装，将 `COMMIT_SHA` 替换为完整提交号：

```sh
python -m pip install 'sprint-engine @ git+https://github.com/yushiguang/Sprint.git@COMMIT_SHA#subdirectory=packages/engine'
```

```python
from sprint.engine import OptimizationEngine


def optimize_task(storage, task_id, task_lm, reflection_lm):
    engine = OptimizationEngine(storage=storage, task_lm=task_lm, reflection_lm=reflection_lm)
    task = engine.load_task(task_id)
    return engine.optimize(task_id, expected_revision=task.revision, mode="search")
```

这里假设任务已建档，且业务已为模型请求设置限额。只读服务可以省略两个模型参数。

## 业务调用

1. **建档**：`OptimizationEngine(storage=storage).create_task(task_id, task)` 登记 `ClassificationTask`。数据各分区用 `dspy.Example(...).with_inputs(...)` 明确输入；`sample_id` 唯一，金标不进输入。业务实现 [TaskStorage](src/sprint/engine/storage.py) 的五个操作，[SQLite](examples/sqlite_storage.py) 仅作示例。权限、保留策略、真实网关重试和费用上限由业务控制。
2. **优化或评价**：注入 `task_lm` 和 `reflection_lm`，调用 `engine.optimize(task_id, mode="search")`；用 `mode="run"` 一次完成搜索和独立测试。也可用 `evaluate_program` 评价已有程序，或用 `replay_predictions` 零推理复算历史预测。外部预测的训练来源需由导入方核查。`RuntimeConfig(num_threads=4, evaluation_num_threads=8)` 分别设置搜索和独立评价并发数。搜索默认单线程；并发时请使用线程安全的模型和评分器，并为网关设置请求超时。取消不会强制中断已经发出的同步请求，迟到结果不会进入候选。
3. **诊断**：把开发数据的报告 ID 交给 `SampleSetPlan`，传入 `optimize(..., sample_plan=plan)` 或 `diagnose(task_id, plan=plan)`。相同来源按 `family_id` 去重。`LOW_MARGIN` 需要完整可比的类别概率；只有置信度时用 `LOW_CONFIDENCE`。`SUSPECTED_LABEL` 是复核建议，不会自动改标。
4. **恢复**：`view = OptimizationEngine(storage=storage).load_task(task_id)` 固定一次修订，按需访问 `view.datasets`、`programs`、`runs`、`results`、`samples` 和 `diagnostics`。列表按 `next_cursor` 翻页。`apply_reviews` 和 `add_samples` 生成新快照；用 `baseline_program_id` 指定历史候选，启动新执行而非续跑搜索内部状态。详见[三进程测试](tests/workflows/test_persisted.py)。
5. **并发与故障**：写入时传 `expected_revision=view.revision`。同一逻辑请求重投要复用原 `run_id` 创建新的 `ExecutionControl`。`CommitUnconfirmed` 时先用 `resolve_commit` 核对提交，不要换 ID 重跑。已确认部分结果从 `view.runs.get(run_id).partial` 读取。

### 数据预检和搜索验证明细

建档前从 `sprint.engine` 导入 `validate_dataset`，调用 `validate_dataset(task.dataset, task.targets, program=task.program)`；建档后用 `engine.validate_dataset(task_id, dataset_version="v1")`。两者都不推理，返回 `DataQualityReport`，可查看 `ok`、`errors`、`warnings`、`splits` 和 `unavailable_checks`。预检不替代执行门禁。需要用户级隔离时显式设置 `group_by=("user_id",)`。

用 `RuntimeConfig(capture_search_predictions=True)` 显式采集已产生的全验预测，不增加评分和模型调用。即时结果在 `search.validation_records[candidate_id]`；持久化后用 `view.results.get(run_id).records(source="search", candidate_id=candidate_id)` 分页。旧运行未采集时报不可用，不补跑。默认来源仍是独立评价，包括 `mode="run"` 的 test 报告。

如需分析，显式调用 `engine.diagnose()`，传入 `SampleSetPlan(split="validation", source_refs=(f"search:{run_id}:{candidate_id}",), policy=policy)`。它只读取匹配版本的封存明细，同一搜索的多个候选不算独立来源，不自动改标、训练或复评。完整示例见 [offline.py](examples/offline.py)。

### 真实试验前

冻结授权数据、实体隔离规则、原版程序、评价指标、模型配置和预算，分别为搜索与独立评价设置网关硬限额。使用同一待验 wheel 核对实际请求、计费、取消、存储事务、对照组复核和候选退化。不要把真实样本、凭据或原始模型日志提交到仓库。自定义程序需通过可信工厂恢复，无法安全序列化的闭包不作为任务资产保存。离线测试通过不等于业务验收或上线批准。
