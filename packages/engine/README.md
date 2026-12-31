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

本包已升级至 **v0.2**（发行包名 `sprint-engine`，导入路径 `sprint.engine`）。v0.2 采用 `SprintEngine` 入口、宿主注入的 `ModelGateway` 双方法端口（`describe` + `complete`）、模型无关的 `tasks.create(...)` 与显式 `InferenceSpec` 绑定。`sprint` 是 PEP 420 共享命名空间，无需另装名为 `sprint` 的包。

同仓联调时，假设业务项目的 `pyproject.toml` 位于 `apps/api/`，可在该目录执行：

```sh
uv add --editable ../../packages/engine
```

这会把 `sprint-engine` 作为本地路径依赖加入业务项目。引擎内部模块不作为业务导入路径。其他仓库或部署环境建议安装已验证的 wheel，不依赖本地目录结构：

```sh
# 在 packages/engine 中构建，将 dist 下的 wheel 交付给业务环境
uv build
# 在业务环境中，从收到的制品目录安装
python -m pip install ./sprint_engine-0.2.0-py3-none-any.whl
```

尚未发布到公共包索引。也可以用 pip 直接从包含该目录的 Git 提交安装，将 `COMMIT_SHA` 替换为完整提交号：

```sh
python -m pip install 'sprint-engine @ git+https://github.com/yushiguang/Sprint.git@COMMIT_SHA#subdirectory=packages/engine'
```

```python
from sprint.engine import InferenceSpec, ModelGateway, SprintEngine


def optimize_task(storage, gateway: ModelGateway, task_id: str, model_id: str, reflection_model_id: str):
    engine = SprintEngine(storage=storage, gateway=gateway)
    task = engine.tasks.get(task_id)
    program = task.programs.create(
        task.definition.seed_spec_id,
        model_id,
        inference=InferenceSpec(),
    )
    task = task.refresh()
    plan = task.optimize(
        program.program_id,
        mode="search",
        reflection_model_id=reflection_model_id,
    )
    assert plan.ok, plan.errors
    return plan.execute()
```

这里假设任务已建档，且业务已为 `gateway` 设置超时与限额。只读服务可以省略 `gateway` 参数。

## 业务调用

1. **建档（模型无关）**：`task = SprintEngine(storage=storage).tasks.create(classification)` 登记 `ClassificationTask`，由引擎生成 `task.task_id` 与 `task.definition.seed_spec_id`。数据各分区用 `dspy.Example(...).with_inputs(...)` 明确输入；`sample_id` 唯一，金标不进输入。业务实现 [TaskStorage](src/sprint/engine/storage.py)，[SQLite](examples/sqlite_storage.py) 仅作示例。权限、保留策略、真实网关重试和费用上限由业务控制。
2. **绑定模型与推理配置**：宿主注入两方法 `ModelGateway` 端口（`describe(model_id) -> ModelCapabilities` 与 `complete(request: ModelRequest) -> ModelResponse`），引擎不内置 HTTP 网关。通过 `prog = task.programs.create(task.definition.seed_spec_id, model_id, inference=InferenceSpec(...))` 显式绑定模型与推理参数，由引擎生成 `prog.program_id`。
3. **优化或评价**：调用 `task.evaluate(prog.program_id, split=...).execute()` 评价已有程序；调用 `task.optimize(prog.program_id, mode="search"|"run", reflection_model_id=..., reflection_inference=...).execute()` 运行搜索或搜索加独立测试（reflection 模型配置与被优化程序的 `InferenceSpec` 隔离）。零推理离线复算请使用无状态的 `DatasetEvaluator.evaluate_predictions(...)`（已移除持久化回放接口，见 ADR-0004）。`RuntimeConfig(num_threads=4, evaluation_num_threads=8)` 分别设置搜索和独立评价并发数。
4. **诊断**：把开发数据的报告 ID 交给 `SampleSetPlan`，传入 `task.optimize(..., sample_plan=plan)` 或 `task.diagnose(plan).execute()`，也可无状态调用 `diagnose_dataset(...)`。相同来源按 `family_id` 去重，使用 `model_fingerprint` 校验模型来源一致性。`LOW_MARGIN` 需要完整可比的类别概率；只有置信度时用 `LOW_CONFIDENCE`。`SUSPECTED_LABEL` 是复核建议，不会自动改标。
5. **恢复与并发**：`task = SprintEngine(storage=storage).tasks.get(task_id)` 固定一次修订，按需访问 `task.datasets`、`programs`、`runs`、`results`、`samples` 和 `diagnostics`；写入后用 `task = task.refresh()` 刷新句柄。列表按 `next_cursor` 翻页。`apply_reviews` 和 `add_samples` 生成新快照。同一逻辑请求重投需复用原 `run_id` 创建新的 `ExecutionControl`；遇到 `CommitUnconfirmed` 时先用 `resolve_commit` 核对提交，不要换 ID 重跑。

### 数据预检和搜索验证明细

建档前从 `sprint.engine` 导入 `validate_dataset`，调用 `validate_dataset(classification.dataset, classification.targets, program=classification.program)`；建档后通过 `task.datasets` 校验。两者都不推理，返回 `DataQualityReport`，可查看 `ok`、`errors`、`warnings`、`splits` 和 `unavailable_checks`。预检不替代执行门禁。需要用户级隔离时显式设置 `group_by=("user_id",)`。

用 `RuntimeConfig(capture_search_predictions=True)` 显式采集已产生的全验预测，不增加评分和模型调用。持久化后用 `task.results.get(run_id).records(source="search", candidate_id=candidate_id)` 分页。旧运行未采集时报不可用，不补跑。默认来源仍是独立评价，包括 `mode="run"` 的 test 报告。

如需分析，显式调用 `task.diagnose(SampleSetPlan("validation", DiagnosticPolicy(...), source_refs=(f"search:{run_id}:{candidate_id}",), reference=(run_id, baseline))).execute()`。它只读取匹配版本的封存明细，同一搜索的多个候选不算独立来源，不自动改标、训练或复评。完整示例见 [offline.py](examples/offline.py)。

### 真实试验前

冻结授权数据、实体隔离规则、原版程序、评价指标、模型配置和预算，分别为搜索与独立评价设置网关硬限额。使用同一待验 wheel 核对实际请求、计费、取消、存储事务、对照组复核和候选退化。不要把真实样本、凭据或原始模型日志提交到仓库。自定义程序需通过可信工厂恢复，无法安全序列化的闭包不作为任务资产保存。离线测试通过不等于业务验收或上线批准。
