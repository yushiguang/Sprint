# Sprint

本仓库包含两个独立构建的项目。只使用 Python 引擎时不需要安装 Node.js，维护站点也不需要安装 Python 包。

| 项目 | 从仓库根目录运行 | 持续集成 |
| --- | --- | --- |
| [分类提示词优化引擎](packages/engine/) | `cd packages/engine && uv run python examples/offline.py` | [Engine](.github/workflows/engine.yml) |
| [Fumadocs 分类系统工程手册](apps/docs/) | `cd apps/docs && npm ci && npm run dev` | [Pages](.github/workflows/pages.yml) |

## 业务程序接入

在业务项目的 **Python 3.12 虚拟环境**中安装。以下命令从 Sprint 根目录执行；在其他目录运行时换成 `packages/engine` 的实际路径。

```sh
python -m pip install ./packages/engine
```

`engine` 是仓库目录名，`sprint-engine` 是发行包名，Python 导入名为 `sprint.engine`。使用包的公共接口，无需修改 `sys.path`，也不要从 `packages.engine.src` 导入。

```python
from sprint.engine import OptimizationEngine, TaskStorage


def list_runs(storage: TaskStorage, task_id: str):
    # 已建档的任务只需注入授权存储，读取历史不绑定模型。
    return OptimizationEngine(storage=storage).load_task(task_id).runs.list()
```

完整建档、模型注入、样本诊断和复核见[离线示例](packages/engine/examples/offline.py)。同仓开发和独立部署的依赖配置见[引擎接入说明](packages/engine/README.md)。

## 仓库结构待办

当前只发行 `sprint-engine`。`src/sprint/` 是共享命名空间，不放 `__init__.py`。出现实际复用需求时再执行下列调整：

- [ ] 将通用工具、具体存储和模型适配器、可选评价指标按需拆到 `packages/{utils,storage,models,evaluation}/`。每个项目自带 `pyproject.toml`、测试和 `src/sprint/<组件>/`，只打包自己的子目录。
- [ ] 为新组件增加独立构建和多包共存测试，确认单独安装引擎不需要扩展依赖。引擎保留领域语义和协议，由业务注入适配器。
- [ ] 组件需要独立权限或发布周期时再考虑拆分 Git 仓库，保持 `sprint.<组件>` 导入路径不变。
