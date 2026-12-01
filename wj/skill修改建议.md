# LIBERO 技能修改建议

核对基线为 `feat/agent-async` 的 `37c4450`。本轮评审范围是标准 LIBERO、LIBERO-PRO 的搬运和直线拉动，重点是 `claude_code` + `deepseek-v4.1-flash-1017` 在 `--policy-mode code --no-am` 下的调用链。优先让 Claude 在同一帧内处理可恢复的定位问题，减少重复取图、定位和决策，同时用原生成功率约束耗时优化。

## 优先修改

### 1. 让 Claude 拿到下一步所需的失败信息

`transfer` 返回 `needs_confirmation` 时，会在原观测步保存候选图，并在工具结果里给出 `step`、`candidate_artifact` 和 `evidence`。Python cell 内可以直接读取这些字段。Claude 收到的普通 cell 回包只包含白名单内的最近工具字段和脚本输出，候选图需在同一 cell 里通过 `robo.request_image` 附上。拉动执行到一半后停止时，观测的 `log.result` 给出 `needs_continuation` 和恢复信息。两类结果的取值位置不同，单写“检查结果”容易让 Claude 再开一个 cell 取信息。 [搬运结果](../robots/libero/skills/transfer/tools.py#L313) · [拉动执行](../robots/libero/skills/linear_pull/tools.py#L318) · [观测回包](../robots/libero/toolkit.py#L278) · [cell 回包](../rpent/code_policy/toolkit.py#L180)

在搬运、拉动各自的 `prompts.py` 中给出短的检查步骤。搬运需要确认时，从返回值读取候选文件名，在当前 cell 请求标注图，并输出步骤和有歧义的角色。后续只补未确认的像素，另一角色已确认的像素可一起传回。拉动需要续做时，从 `log.result` 输出动作阶段和恢复目标，按最新观测判断继续、退回或重新选点。技能局部停止后，用 `move_to` 等原语承接可验证的剩余动作，避免从头重复抓取。若日志显示仍未夹住把手，先按开爪状态重新接近，确认到位后再闭合。 [搬运提示](../robots/libero/skills/transfer/prompts.py) · [拉动提示](../robots/libero/skills/linear_pull/prompts.py)

补清适用条件和坐标。像素输入统一用 `[row, col]`，分别是纵向 y 和横向 x。坐标对应帧引用里的相机和分辨率，图像尺寸从实际观测读取。搬运处理可定位的桌面物体及 `in`、`on` 两类关系。拉动处理有可见横杆把手、沿直线滑动的面板。铰接门、旋钮和按钮由其他原语处理。目标被遮挡时先获取能看清目标的观测。相机视野、任务关系和几何条件决定是否调用技能。 [帧引用与观测读取](../robots/libero/tools.py#L1500) · [Claude 的首条消息](../rpent/planner/claude_code.py#L333)

### 2. 保留同帧校验，区分定位失败的原因

搬运和拉动使用带 `episode`、`step`、`camera`、`resolution` 的 RGB-D 帧引用。局部确认可以继续使用同一帧，动作推进后应按最新观测定位。语义搬运还要求 Molmo 点落在同帧的 SAM3 掩码内，两者一致才计算抓放位姿。这项检查能拦截部分选错物体的情况。已有 PRO 短描述实验中，奶油奶酪盒遇到 SAM3 无可用掩码，番茄酱罐遇到 Molmo 点落到邻近烧烤酱瓶。应分别统计这两类失败，再决定改查询还是改确认流程。 [搬运帧检查](../robots/libero/skills/transfer/tools.py#L163) · [语义测量](../robots/libero/skills/transfer/tools.py#L346) · [拉动帧检查](../robots/libero/skills/linear_pull/tools.py#L285) · [实验记录](async-agent.md#验证结果)

原建议指出尺寸不匹配缺少诊断，这一点适用。仓库使用 `MolmoClient(point_mode="native")`，服务端打开输入 PNG，按原图宽高换算 `point_xy`，客户端以 `(col, row)` 返回。输入 PNG 与世界坐标图应该来自同一像素网格。遇到尺寸不一致，保留拒绝使用该点的行为，并记录帧引用、预期尺寸和返回尺寸。只有未来的适配器明确提供原图到模型图的坐标变换，才按该变换映射点。单凭两个宽高比例无法识别裁剪、填充或错帧。 [客户端装配](../robots/libero/robot_spec.py#L616) · [Molmo 服务端换算](../components/models/molmo/server.py#L155) · [客户端结果契约](../components/models/molmo/client.py#L56)

在 `_measure_target` 和语义 `pull` 的结果中增加简短的原因，例如模型无点、尺寸不符、点越界、掩码无效、点与掩码不一致或几何不足。搬运确认点应对应身份歧义。身份已确认而可见几何不足时，返回几何原因，引导换视角或用原语。把详细证据保存在技能结果及运行记录中，Claude 只需看到当前可执行的下一步。 [搬运候选处理](../robots/libero/skills/transfer/tools.py#L305) · [语义拉动](../robots/libero/skills/linear_pull/tools.py#L234)

### 3. 用录制帧验证 SAM3 查询改写

`transfer_from_image` 在目的地名称唯一匹配 `object_names` 的标签时会缩短名称。`transfer` 将同一段完整描述交给 SAM3 和 Molmo。可以试验拆开两者的查询，Molmo 保留外观和相对位置，SAM3 在原查询没有可用掩码时至多用一个短查询复试。仓库的 `object_names` 没有位姿，同类多实例场景尤其需要保留已知的区分信息并维持同帧掩码一致性检查。用相同帧比较完整描述、保留可见特征的短描述和唯一环境标签，统计目标身份正确率、错抓前拦截率和推理耗时。先从短描述失败的奶油奶酪盒和有近邻干扰的番茄酱罐做起。 [像素入口查询](../robots/libero/skills/transfer/tools.py#L84) · [语义入口查询](../robots/libero/skills/transfer/tools.py#L346) · [LIBERO 操作提示](../robots/libero/prompts/code_policy.py)

## 控制和数据精度

- **保留逐段抓持检查。** `pick_place` 在闭爪后检查开度，传入 `target_yaw` 时增加 3 厘米短抬检查。抬升、搬运和下放的路点结束后仍检查开度。开度用于发现空抓和滑脱，物体身份仍由观测与定位证据判断，任务成功由环境 `terminated` 判定。 [抓放原语](../robots/libero/tools.py#L834)
- **验证旋转增益。** `move_to`、`move_pose` 的旋转分量除以 `0.10`，`rotate_wrist`、`rotate_pitch` 使用 `rot_scale=0.5`。这是可复核的实现差异。实际命令到转角的映射由运行中的 OSC 控制器决定，服务端 `get_action_spec` 已报告输入和输出范围。对照同一初始机械臂姿态的旋转误差、饱和比例、收敛步数和最终位置残差，再决定校正哪条原语。把转腕停滞与低位下探停滞分开测。 [运动原语](../robots/libero/tools.py#L348) · [控制器规格](../components/sim/libero/env_server.py#L248) · [低位抽屉结果](async-agent.md)
- **用结果决定是否调整世界坐标图精度。** 高分辨率世界坐标图使用 `float16`，低分辨率使用 `float32`。在 0.5 米至 1 米间，`float16` 的相邻值间距约为 0.49 毫米，达到 1 米后约为 0.98 毫米。对同一原始深度和标定比较 `float16` 与 `float32` 的测量结果，记录薄沿候选数、抓取位姿、拉轴和最终动作差异。毫米量化深度也有舍入误差，按需反投影还需要保留逐帧、逐视角、逐分辨率的标定，并衡量解码和反投影耗时。 [观测工件](../robots/libero/tools.py#L1298) · [薄沿与支撑面测量](../robots/libero/tools.py#L1736)

## 复用现有注册与记录

- **按 endpoint 注册已实现。** LIBERO Toolkit 根据是否收到 `skill_grounder` 选择一组入口。有 Molmo 时注册 `transfer`、`pull`，其余配置注册 `transfer_from_image`、`pull_from_image`。`probe_depth` 默认可用。无需模型服务时，相关语义入口在 Claude 的 Python API 中不可调用。配置了服务但推理超时后，恢复动作仍可使用同一个已注册入口并传入已确认的像素。当前 `_grounder` 的断言依赖注册契约。建议用现有注册测试守住契约，并覆盖服务返回失败后同入口确认的路径。 [Toolkit 注册](../robots/libero/toolkit.py#L94) · [注册测试](../tests/unit_tests/robots/libero/test_libero_toolkit_contracts.py#L480)
- **Claude 研发沿用当前工具边界。** `planner_policy` 包装 LIBERO Toolkit，Claude 通过 MCP 调用 `python`，cell 内通过 `robo.*` 调用已注册工具。现有 `Toolkit.execute_tool` 管理参数校验、调度、取消和新观测采集，纯定位失败由 `ToolResult.capture_observation=False` 保持观测步。系统提示由 LIBERO 的 `PromptBundle` 按配置生成，首帧技能清单由实际工具表生成。保留现有 `robo.` 前缀，优先完善本地提示与结果契约。通用 Skill 注册器、动态命名空间和额外激活往返放到有第二个复用场景时再评估。本轮研发范围为 Claude planner。 [policy 包装](../rpent/cli/policy.py#L54) · [Claude 工具选项](../rpent/planner/claude_code.py#L281) · [Toolkit 调用](../rpent/tools/toolkit.py#L388) · [LIBERO 提示](../robots/libero/prompt_bundle.py#L69) · [首帧技能清单](../robots/libero/toolkit.py#L326)
- **区分运行记录和可重放 recipe。** Claude code 已将技能调用写入 `code_policy/calls.jsonl`，状态化调用在有父调用追踪时还会记录为子调用。CLI 的 recipe 导出只在直接工具模式原生成功后调用。`_is_primitive_action` 过滤出 `LiberoPrimitives` 上的动作，确实会过滤掉高层技能名。这个限制影响未来把技能轨迹交给 Flash 的工作。当前技能优化使用已有日志即可定位耗时与恢复过程。若后续要支持 replay，应先定义用新观测重新定位的技能输入、展开为原语的规则或两者的适用条件，再验证导出和重放。仅把所有 `readonly=False` 的工具写进 recipe，会丢失动作级重定位的前提。 [cell 调用记录](../rpent/code_policy/toolkit.py#L279) · [CLI 导出入口](../rpent/cli/main.py#L893) · [LIBERO recipe 导出](../robots/libero/tools.py#L1149) · [Flash 重放](../robots/libero/flash/replay.py#L359)

## 验证顺序

1. 用现有固定帧测试覆盖语义对象匹配、`in` 和 `on`、标注图按需返回，以及拉动的部分失败。扩展用例检查错帧、错尺寸和同一帧的像素确认。定位失败时应保持原观测步和零运动。 [搬运契约测试](../tests/unit_tests/robots/libero/test_libero_toolkit_contracts.py#L824) · [拉动测试](../tests/unit_tests/robots/libero/test_linear_pull.py#L97) · [cell 选图测试](../tests/unit_tests/rpent/code_policy/test_lifecycle.py#L235)
2. 用录制帧比较查询改写和几何测量，补真实 Molmo 服务检查。把选错实例、没有可用测量和动作失败分开报告，再决定哪些改动进入联机实验。可复用现有 PRO 的番茄酱罐、奶油奶酪盒和底层抽屉记录。 [既有实验数据](async-agent.md)
3. 用相同模型、权限、预算和运行配置，在标准 LIBERO 与 LIBERO-PRO 上做多任务、多 seed 配对。覆盖罐和奶油奶酪盒入篮、碗上盘、不同位置或朝向的抽屉。按有无 Molmo 分别比较，同一配对只改待验证变量。统计原生成功率、绝对 planner 等待、端到端耗时和等待占比。用 cell 日志核对技能是否早用、是否在同帧重复定位，以及恢复是否导致额外往返。目标是在保住原生成功率的前提下减少绝对等待，再看占比能否低于 40%。 [现有计时口径](async-agent.md)
