# LIBERO 技能装配设计

技能模块按实际连接的运行时依赖装配自己的 `Tool`。LIBERO Toolkit 用这批工具注册调用入口、生成首帧技能清单。Claude 的 Python API 参考从同一批已注册工具生成。新增技能时，代码集中在技能目录和一处装配列表。

研发范围为 LIBERO 的 Claude Code Python cell 路径。搬运和拉动分别使用固定的 `transfer` 和 `pull` 入口。技能根据会话连接的感知服务选择定位方式，并把对应参数说明随工具注册。 [Toolkit 注册](../robots/libero/toolkit.py) · [提示组装](../robots/libero/prompt_bundle.py)

## 每个技能装配自己的工具

各技能目录负责动作逻辑、依赖和适用条件。装配函数接收需要的 `EnvState`、动作原语和感知客户端，并返回已绑定的 `Tool` 和用于首帧的简短说明。工具全名从 `Tool.name` 读取，参数从现有 schema 读取。详细用法和恢复步骤放在装配好的 `Tool.description` 中。 [Tool 声明](../rpent/tools/base.py#L137)

| 技能 | 装配和调用 |
| --- | --- |
| 搬运 | 绑定 `transfer`。未连接 Molmo 时传入 `target_point`，连接后可用 `target` 描述，确认过的 `target_point` 优先。像素和语义定位由工具内部选择，`in` 和 `on` 共用同一入口。 |
| 直线拉动 | 绑定 `pull`。未连接 Molmo 时传入 `handle_point`，连接后可用 `handle` 描述把手。两者同时给出时采用确认过的像素。 |
| 新增技能 | 在自己的目录声明工具和所需依赖。只依赖动作原语的技能可独立装配。 |

装配和说明使用同一份运行时依赖。搬运可以在工具描述中说明这一局支持的定位参数，拉动可以说明当前入口如何选择把手。这样提示无需根据启动参数再推导工具。 [搬运入口](../robots/libero/skills/transfer/tools.py#L225) · [拉动工具](../robots/libero/skills/linear_pull/tools.py#L192)

## LIBERO 在一处装配技能

用 `component.toml` 的 `runtime.skills` 选择启用的工厂，用 `runtime.tools` 查看 LIBERO 原语及其可用条件。Toolkit 初始化动作原语后，用已有的 `add_tool` 注册工厂返回的工具。首帧从这份装配结果构造 `available_skills`，名称使用 `robo.<Tool.name>`。 [组件清单](../robots/libero/component.toml) · [工厂解析](../robots/libero/skills/registry.py) · [工具注册接口](../rpent/tools/toolkit.py#L213)

自定义技能的 Python 接口是 `skill_factories`。嵌入方提供技能 ID 到工厂的映射，在 `runtime.skills` 选中该 ID。工厂接收 `SkillContext`，返回 `SkillBinding`，也可在缺少依赖时返回 `None`。这层接口为未来用户配置加载提供接入点。目前 TOML 负责选用工厂，工厂由 Python 调用方提供。

现有 Toolkit 继续负责入参校验、执行调度、取消和新观测采集。技能动作仍通过该调用链运行，Python cell 的工具调用继续写入现有日志。设计中的 `SkillSpec` 可以先收敛到装配函数及其返回值，由 LIBERO 管理，也便于以后从实际出现的第二个后端提炼共享接口。 [执行入口](../rpent/tools/toolkit.py#L388) · [cell 调用记录](../rpent/code_policy/toolkit.py#L279)

## Claude 从已注册工具读取说明

`planner_policy` 已经用 `policy.robot_tools()` 生成 Python API 参考。生成器读取实际可调用工具的名称、描述和 schema，并给名称加上 `robo.`。技能的调用条件、参数示例和失败恢复说明随工具描述进入系统提示。`prompt_bundle.py` 和 LIBERO 的 Python cell 提示保留共用的技能选用原则，例如根据任务和当前观测尽早选用满足条件的技能，局部失败后按结果使用原语接续动作。 [Python API 参考](../rpent/prompt/code_policy.py#L98) · [提示注入](../rpent/cli/policy.py#L74) · [LIBERO 通用提示](../robots/libero/prompts/code_policy.py)

首帧技能清单提供简短入口提示。关闭首帧图像后，Claude 仍可从系统提示的 API 参考发现技能。当前将默认可用的技能随会话装配。按需激活会增加一次 planner 往返，等技能数量增长并测到上下文成本后再评估。

## 验收

1. 加入第三个有独立依赖的测试技能时，只新增技能模块并在装配列表接入。保持 `prompt_bundle.py` 和首帧生成逻辑现有的通用实现，验证新工具自动出现在注册表、API 参考和首帧技能清单中。
2. 沿 Claude Code 的正常启动路径分别验证有无 Molmo。两组都暴露 `robo.transfer`、`robo.pull`，各工具的说明对应当前配置的定位参数。
3. 对两种配置都验证关闭首帧图像的情况。Claude 收到的 API 参考仍包含实际可调用的技能。用现有测试核对参数契约、工具名和说明，并保留技能运行结果和失败恢复的验证。 [现有注册契约测试](../tests/unit_tests/robots/libero/test_libero_toolkit_contracts.py#L480)
