# async-agent 开发计划

## 1. 基线与目标

开发分支为 `feat/agent-async`，基点为 RPent PR #371 的 `4837d0d`。首个实验使用标准 LIBERO、`--policy-mode code --no-am`，主 planner 使用 Claude Code 和 `deepseek-v4.1-flash-1017`。Python worker 继续负责执行 cell，机器人 Toolkit 继续负责动作、调度、取消和观测。 [PR #371](https://github.com/RLinf/RPent/pull/371)

旧原型在 `libero_object` task 0、seed 0 的任务耗时为 128.20 秒。主 planner 会话扣除 cell 执行为 88.07 秒，占 68.7%。16 个 cell 中有 6 个带图，共 16 张。旧 trace 来自沙箱加入前，用于定位瓶颈。实施前在当前基点重跑。 [任务计时](/data/wj/RPent/results/libero-no-vla-code-aZNPV5/run/transcript_object_t0_s0.json) · [返图记录](/data/wj/RPent/results/libero-no-vla-code-aZNPV5/run/run.log)

验收看三个结果：主 planner 会话扣除 cell 执行后占任务墙钟 **低于 40%**，端到端任务时间和决策等待的绝对秒数同时下降，LIBERO 原生成功率维持。按旧 trace 估算，如果其他部分仍占 40.13 秒，主 planner 这部分需压到 26.76 秒以内。单靠替换一次视觉检查很难达到这个目标，主要收益应来自减少决策往返和缩小每轮输入。

## 2. 执行链路

```mermaid
flowchart TD
    P["主 planner"] -->|"提交 Python cell"| C["PyRUA cell"]
    C -->|"原生动作"| T["机器人 Toolkit"]
    T -->|"采集固定 step"| O["观测快照"]
    T -->|"动作结果和 step"| C
    C -->|"遇到抓取检查点"| S["只读 subplanner"]
    O -->|"抓取前和抬升后两帧"| S
    S -->|"held / not_held / uncertain"| C
    C -->|"cell 摘要；必要时附单张或两张图"| P
    O -->|"独立生命周期"| D["后台编码和持久化"]
```

先把旧轨迹拆成少量可连续执行的阶段。把单独取图移到前一个动作 cell 末尾。在抓取阶段，cell 已有接近、夹紧、小幅抬升、检查和后续分支，subplanner 只负责其中的视觉判断。搬运和放置继续用已有动作工具和原生成功信号。首版在检查点等待视觉结果，等待期间暂停后续动作。异步编码可与 planner 或 cell 执行重叠。真正耗时的阶段由 trace 决定是否值得继续并发。

## 3. 上下文与接口

| 接收方 | 默认输入或回包 | 需要更多信息时 |
| --- | --- | --- |
| **Python cell** | 工具结果字典、动作误差和状态、观测 step。抓取检查额外返回枚举判定。 | cell 可以读取指定 step 的状态，或将指定视角加入给主 planner 的回包。 |
| **Subplanner** | 一个判断问题、目标短描述、同一 episode 中抓取前和抬升后的两帧。运行时固定 step 和 camera，用于校验和复查。 | 优先使用同一腕部视角。只在回放验证有效后启用目标裁剪。证据不足返回 `uncertain`。 |
| **主 planner** | 完整任务指令、已知阶段、最近 cell 摘要、关键动作结果和观测 step。 | 初始识别、显式看图或升级检查时，附决定下一步所需的视角和原因。正常通过的检查只汇总判定。 |
| **运行记录和 Dashboard** | 已采集的完整观测、实际调用、异常、检查证据引用及计时。 | 用原有观测和轨迹读取接口查看细节。 |

**抓取检查。** 拟新增 `robo.check_grasp(target, before_step, after_step)`，由 RPent 主进程按 step 读取后端定义的腕部图像。最初只接标准 LIBERO。工具名和参数放进现有 PyRUA API reference。模型每次接收一个独立请求，支持时关闭 reasoning，限制输出 token，不在检查内部重试。模型输出只包含：

```json
{"verdict":"held"}
```

合法值为 `held`、`not_held`、`uncertain`。判断问题固定为目标是否随夹爪抬升。遮挡或目标身份不明时选择 `uncertain`。主进程记录步骤、耗时、失败原因和证据引用，这些字段由运行时生成。缺图、超时、格式错误或结果对应旧快照时，运行时向 cell 返回 `uncertain`。动作错误、误差超限、取消或 episode 结束由 Toolkit 和 cell 的确定性条件先处理。

**显式返图。** 拟新增 `robo.request_image(step, camera)` 作为代码模式的回包辅助工具。它指定本 cell 希望附给主 planner 的观测，原始工具结果和图像仍可通过现有接口留档。抓取检查读取的图只供该次请求使用。需要升级时，由 cell 显式指定证据，或由回包处理层附检查用图。每次回包先按 `step / camera` 去重，首轮实验以最多两张图为上限，具体字节预算在基线测量后确定。保留高分辨率原图供几何查询，模型输入可用缩放副本。像素需要拿来反投影时，回复必须注明所属观测和分辨率。

## 4. 代码结构与 review 顺序

下面的文件名和签名是拟议结构。每一阶段都可以独立对照相应的入口和测试。新功能通过实验配置启用，默认路径沿用现有工具响应。

| 阶段 | 文件与入口 | 拟改内容和 review 重点 |
| --- | --- | --- |
| **A. 计时与基线** | [rpent/code_policy/toolkit.py](../rpent/code_policy/toolkit.py)、[rpent/planner/claude_code.py](../rpent/planner/claude_code.py)、[rpent/planner/utils/agent_runtime.py](../rpent/planner/utils/agent_runtime.py) | 复用 cell 的 `elapsed_s` 与工具调用记录。在能观测的 SDK 边界补充发起、首次输出、工具返回和会话结束时间，记录主 planner 图像数、字节数和输入 token。若 SDK 只提供工具往返和会话时间，以实际可见的边界命名。 |
| **B. 主 planner 回包** | [rpent/code_policy/toolkit.py](../rpent/code_policy/toolkit.py) 的 `python`、`_dispatch`、`robot_tools`，[robots/libero/tools.py](../robots/libero/tools.py) 的 `view_env_state` | cell 内继续用原工具结果做判断。外层 `python()` 统一生成紧凑摘要，把显式选中的图放入 `ToolResult.images`。现有 CLI 拦截、操作员工具、取消和 `finish` 语义沿用原路径。用后端现有相机命名解析 `step / camera`，常规模式保持原有 `view_env_state` 行为。 |
| **C. 抓取 subplanner** | 新增 `rpent/planner/subplanner/runner.py`、`prompts.py`、`tools.py` 和包入口 | `runner.py` 负责一次视觉请求、截止时间和枚举校验，优先复用 [build_api_model](../rpent/planner/base.py) 的模型解析。`prompts.py` 保存短任务 prompt。`tools.py` 负责 `check_grasp`、对指定快照的只读取证和生成判定结果，模型本身通过运行时提供的证据作答。 |
| **C. 运行接入** | [rpent/cli/policy.py](../rpent/cli/policy.py) 的 `planner_policy`，调用方 [CLI](../rpent/cli/main.py) 与 [Dashboard](../rpent/cli/dashboard.py)，以及 [CodePolicyTools](../rpent/code_policy/toolkit.py) | 由共享策略入口配置单次任务的视觉模型、超时与工具注册。只在启用时将检查工具加入 cell API，由主进程处理，只读操作走现有工具校验、预算和调用记录。视觉模型连接随策略会话释放，迟到响应在取消后丢弃。首次实验的接入集中在 code policy，避免把后端判断写进 planner adapter。 |
| **D. 存储复用** | [RPent-store 的 EnvState](../../RPent-store/RPent/rpent/session/base.py)、[ArtifactWriter](../../RPent-store/RPent/rpent/session/artifact_writer.py)、[LIBERO 观测工具](../../RPent-store/RPent/robots/libero/tools.py) | 对照 PR #378 的快照、后台写入和按需读取。若已进入共同基线则直接复用。否则独立评估适配补丁，让 B、C 能先在同步存储上验证。所有消费方按固定 step 取证。验证后台写入、容量背压、结束 flush 以及写入失败可见性。 |

外层保持各 planner 通用的 `ToolResult`。真正发给模型的内容在该边界统一裁剪，避免给 Claude Code、Codex、Gemini CLI 和 API 分别维护返图规则。首版只跑 Claude Code 性能对照，其余 planner 通过现有工具回包测试核对兼容。

## 5. 实验与验收

| 顺序 | 对照 | 主要判据 |
| --- | --- | --- |
| 1 | 用当前代码重跑旧任务并标记抓取前后 step，离线回放 `check_grasp` | 记录 `held`、`not_held`、`uncertain`、超时率和延迟，人工核对抓稳与失败样本。重点审查误把未抓住判为抓稳的样本。 |
| 2 | **A0** 当前基线、**A1** cell 分段和精简回包、**A2** A1 加抓取 subplanner | 固定任务、seed、环境配置、主模型与原生成功条件。先重复旧案例，再用多组相同 seed 的配对运行验证。比较成功率、主 planner 轮数、实际返图数和任务耗时。 |
| 3 | **A3** A2 加后台存储，或在同一存储基线上重跑 A0–A2 | 记录 I/O 等待和后台积压，区分工具执行收益与模型输入收益。存储与返图变动的版本要写进结果，便于复核。 |

- **主指标** = （主 planner 会话墙钟时间 − Python cell 执行墙钟时间）÷ 任务墙钟时间，占比低于 40%。若未来 cell 能跨会话边界并发，按时间区间的交集计算，不叠加重叠片段。
- **决策等待**同时记录主 planner 在工具之间的等待，以及 subplanner 阻塞动作的时间。共享时间段只算一次。同步记录三项的绝对秒数，确认总任务更快。
- **回包与 prefill**记录实际发送的图像数、图像字节、已缓存和未缓存的输入 token、可观测的请求到首次输出时间、compact 事件。首个输出时间包含请求和服务端处理，只有 provider 暴露 prefill 指标时才报告单独的 prefill。
- **回归覆盖**验证无图默认回包、显式选择相机、两路读同一快照、旧结果拒绝、超时和取消后的迟到结果、格式错误、轨迹和原生成功判定。日志和实验产物写入 `/data/wj/RPent/`。

首版交付后，用实际数据决定是否增加目标消歧、放置确认或跨 cell 并行。抓取检查接口先围绕一个明确问题和三种结果收敛。

## 6. 续跑记录

A0 在标准 LIBERO 的 `libero_object` task 0、seed 0 上耗时 300.9 秒。Claude SDK 会话 282.3 秒，18 个 Python cell 合计 13.55 秒，主 planner 非 cell 时间约 268.75 秒，占任务墙钟 89.3%。SDK 单独记录的 API 时间为 270.259 秒。运行达到 30 轮上限，LIBERO 原生成功为 false。65 次底层调用全部用于读取观测、分割和反投影。任务名和干扰物名称的 SAM3 查询曾落到同一块区域。 [任务记录](/data/wj/RPent/results/agent-async-baseline.InHaT1/run/transcript_object_t0_s0.json) · [首个分割结果](/data/wj/RPent/results/agent-async-baseline.InHaT1/run/segment_00.json/00.json)

A1 通过 `--code-feedback compact` 启用。Python 仍可读取完整工具字典。外层回包包含最新观测 step、episode 标志、最近一次工具的状态和有限长度的输出。按 `robo.request_image(step, artifact)` 选择已有 PNG，图像元数据包含原始尺寸。使用观测记录中的 PNG 名称，可同时引用标定相机图像和分割 overlay。每个 cell 最多附两张图，合计限制为 2 MiB。标准 LIBERO 的 no-AM 提示把定位、抓取检查和搬运拆成有数值反馈的阶段。

| 同一初始观测的离线回放 | 旧回包 | 紧凑回包 |
| --- | ---: | ---: |
| PNG 数量 | 3 | 1 |
| PNG 体积 | 1,598,517 B | 939,516 B |
| MCP JSON 体积 | 2,132,962 B | 1,253,440 B |
| 已预热的本地处理时间中位数（30 次） | 3.53 ms | 2.48 ms |

离线回放使用固定 cell、真实观测 PNG、PyRUA worker 协议和 Claude MCP 序列化。最初的受限会话无法嵌套创建 Bubblewrap 的网络命名空间，回放直接启动 worker 来执行两段固定代码。主视图文件的字节一致。后续宿主验证使用了真实 Bubblewrap。

在原实验环境配置下运行 A/B。使用独立的结果目录，每组使用同一模型、轮数上限、任务和 seed。

```bash
for feedback in legacy compact stream; do
    run_dir=$(mktemp -d "/data/wj/RPent/results/agent-async-${feedback}.XXXXXX")
    python -m rpent.cli.main --robot libero --libero-type standard \
        --suite libero_object --task 0 --seed 0 --max-episode-steps 900 \
        --planner claude_code --model deepseek-v4.1-flash-1017 \
        --policy-mode code --no-am --code-feedback "$feedback" \
        --max-turns 30 --planner-timeout-s 300 \
        --env-cuda-device 2 --sam3-cuda-device 3 --output-dir "$run_dir"
done
```

用 transcript 的 `elapsed_s` 和 `stats.elapsed_s`，以及本次运行的 `code_policy/cell_*.json` 中 `elapsed_s` 的累计值计算主指标。配对结果同时比较原生成功率、任务墙钟和决策等待秒数。

宿主机上运行了 67 项相关单测，全部通过，包含真实 Bubblewrap worker、Claude MCP 回包和 LIBERO Toolkit。A100 上用旧成功轨迹的 11 个动作进行了纯本地回放。两组使用相同初始状态、相同动作及两个动作 cell，均在 step 11 达到原生成功。旧模式两个 cell 各附 3 张图，紧凑模式各附 1 张。两组单次本地墙钟分别为 27.992 秒和 27.694 秒。这组回放不含在线定位和模型决策。 [回放结果](/data/wj/RPent/results/agent-async-local-replay.brJDar/console.log)

## 7. 联机优化结果

联机实验均使用标准 LIBERO `libero_object` task 0、Claude Code 和 `deepseek-v4.1-flash-1017`。相机图与投影数组使用当前观测 step。紧凑回包先减少模型输入。此后将首图和任务指令随首次请求提供，关闭 Claude 的宿主文件和命令工具，再把抓取、搬运、检查和释放交给现有控制器。

`--code-feedback stream` 下的 `robo.transfer_from_image` 适用于直立圆柱物体到开放容器的桌面搬运。模型从图像选择物体顶面的像素和容器名称，运行时使用 SAM3 和标定世界坐标图估计两个末端位姿。运行时拒绝过期观测和不可信的几何测量，并在动作误差或夹爪开度异常时停下。确定性原生成功通过已有 `finish` 工具记账，省掉另一次模型请求。默认搬运高度为较高目标位姿上方 8 厘米，适用于路径无额外障碍的桌面任务。更复杂的路径可以提供高度或继续使用基础动作。

| 版本 | Seed | 原生成功 | Claude 轮数 | 任务墙钟 | 主 planner 等待 | 占比 |
| --- | ---: | :---: | ---: | ---: | ---: | ---: |
| 当前基线 | 0 | 否 | 30 | 300.9 s | 268.75 s | 89.3% |
| 紧凑回包 | 0 | 否 | 30 | 207.9 s | 176.38 s | 84.8% |
| 首图 | 0 | 是 | 18 | 201.3 s | 146.96 s | 73.0% |
| 首图和搬运程序 | 0 | 是 | 14 | 168.3 s | 127.19 s | 75.6% |
| 本地抓取和容器测量 | 0 | 是 | 4 | 42.7 s | 17.69 s | 41.4% |
| 测量、搬运合并为一次调用 | 0 | 是 | 1 | 35.6 s | 12.31 s | 34.6% |
| 当前实现 | 0 | 是 | 1 | 32.7 s | 9.97 s | 30.5% |
| 当前实现 | 1 | 是 | 4 | 38.9 s | 15.65 s | 40.2% |
| 当前实现复跑 | 1 | 是 | 1 | 30.5 s | 8.20 s | 26.9% |

结果按第 5 节的墙钟口径统计。当前实现三次原生成功，合计 planner 等待 33.81 秒，任务墙钟 102.1 秒，占比 33.1%。单次结果介于 26.9% 和 40.2%，验证范围为同一任务的两个 seed。当前实现的 seed 0 与加沙箱前的成功原型相比，任务墙钟从 128.20 秒降到 32.7 秒，planner 等待从 88.07 秒降到 9.97 秒。历史原型和当前实现的运行条件存在差异，比较用于追踪变化幅度。 [旧成功原型](/data/wj/RPent/results/libero-no-vla-code-aZNPV5/run/transcript_object_t0_s0.json) · [首图](/data/wj/RPent/results/agent-async-stream.qsFji9/run/transcript_object_t0_s0.json) · [本地测量](/data/wj/RPent/results/agent-async-measure.iBzH8I/run/transcript_object_t0_s0.json) · [当前 seed 0](/data/wj/RPent/results/agent-async-transfer-fixed-s0.TCuIlW/run/transcript_object_t0_s0.json) · [当前 seed 1](/data/wj/RPent/results/agent-async-transfer-fixed-s1.RTfIoe/run/transcript_object_t0_s1.json) · [当前 seed 1 复跑](/data/wj/RPent/results/agent-async-transfer-fixed-repeat-s1.H57b3f/run/transcript_object_t0_s1.json)

在容器名称规范化之前，一次 seed 0 复跑因长 SAM3 查询截掉了容器远端边缘，几何检查拦截后由主 planner 恢复，最终成功，总耗时 65.0 秒、占比 54.7%。另一次试验用整条搬运走廊的高分位深度自动估计净空，结果把机械臂本身算进了障碍，已替换该计算。 [容器分割回退](/data/wj/RPent/results/agent-async-transfer-repeat-s0.8FEd3i/run/transcript_object_t0_s0.json) · [净空诊断](/data/wj/RPent/results/agent-async-transfer-depth-s0.wYeyDt/run/states.json)

## 8. 审查修复与迁移

像素搬运接收显式 `observation`，包含 `episode`、`step`、`camera` 和 `resolution`。首图从存在完整配对的 RGB-D 数据中选择，并带上实际尺寸。恢复时可通过 `view_env_state` 获取引用。任务内 reset 会生成新的 episode 标识，分割使用固定分辨率，坐标图缺失时返回错误。188 项定向测试通过，覆盖首图回退和固定引用拒绝回退。

搬运工具在动作前拒绝过期引用、缺失坐标或不可信测量时保留当前 step，工具调用记录仍包含错误。已进入动作执行的故障继续采集现场。自动结束由 Toolkit 的 `native_completion` 为新观测给出成功摘要，标准 LIBERO 以吸收式终止认证成功。113 项相关测试通过。

迁移范围限于 RPent 已有的 benchmark。LIBERO-PRO 共用当前的 LIBERO Toolkit、控制原语和原生终止判定，开放无动作模型配置后可以使用同一条 PyRUA 路径。

### LIBERO-PRO 验证

标准 LIBERO 和 PRO 都使用 Claude Code `deepseek-v4.1-flash-1017`、`--policy-mode code --no-am --code-feedback stream`。任务和 seed 均为 0，原生步数上限为 900，planner 轮数上限为 30，超时为 300 秒。PRO 环境使用宿主已有的 LIBERO-PRO 包和 `LIBERO_CONFIG_PATH=/data/wj/RPent/cosmos/liberopro-config`，启动日志确认实际启用了相应语言和任务扰动。

| Suite | 任务变体 | 原生成功 | Planner 轮数 | 端到端 | Planner 等待 | 占比 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `libero_object` | 标准回归 | 是 | 1 | 33.3 s | 10.05 s | 30.2% |
| `libero_object_lan` | 语言扰动 | 是 | 3 | 51.6 s | 27.71 s | 53.7% |
| `libero_object_task` | 搬运奶油奶酪 | 是 | 15 | 146.2 s | 111.59 s | 76.3% |

语言扰动运行确认了带引用的搬运工具可以直接完成动作。奶油奶酪运行在首次下探未收敛后通过基础工具恢复。两个 PRO 变体验证了功能迁移，planner 占比均超过 40%。单次运行未构成 PRO 性能 A/B。 [标准回归](/data/wj/RPent/results/agent-async-rgbd-regression.vQFOVE/run/transcript_object_t0_s0.json) · [语言扰动](/data/wj/RPent/results/agent-async-pro-lan.ckEgKt/run/transcript_object_lan_t0_s0.json) · [任务扰动](/data/wj/RPent/results/agent-async-pro.w1EPLM/run/transcript_object_task_t0_s0.json)

191 项定向测试通过，覆盖标准 LIBERO 和 PRO 的无动作模型服务选择、工具契约和 PyRUA 执行。最终全量单测 2648 项通过、8 项跳过。复跑 PRO 时，沿用第 6 节的命令，把类型改为 `pro`，suite 设为 `libero_object_lan` 或 `libero_object_task`。

## 9. 泛化实验边界

第 7、8 节的联机结果启用了圆柱到开放容器的 LIBERO 专用抓取。任务目标由模型从公开观测选择，抓取高度和容器几何使用了物体类别的假设。这些数字描述整条实现的收益，无法单独估计通用执行与反馈的收益。奶油奶酪的失败下探也说明该技能的适用范围有限。

当前 `--code-feedback stream` 启用首图、紧凑反馈、显式返图和后端认证的自动结束，并在 Claude 路径关闭宿主工具。复跑既有技能实验时追加 `--libero-transfer-skill`，实验记录会保存该配置。对照组和实验组可使用相同的机器人动作工具集合。

下一组消融在固定模型、任务、初始状态、原生判定和动作工具集合的条件下成对比较反馈模式。首图、图像预算、会话压缩和上下文用量是待测因素。技能组单独统计，主要实验覆盖圆柱、扁盒和不同动作结构，并保留恢复与失败。报告原生成功率、端到端秒数、planner 等待秒数及轮数，等待占比作为辅助指标。

## 10. 只读抓取判断

`--code-grasp-review` 在 Claude Code 和 PyRUA 模式下显式启用实验工具。任务启动时预热一个独立 Claude SDK 进程。每次判断只提交目标短描述、夹紧前和抬升后的同名相机 PNG。第二次及后续判断先发本地 `/clear`，验证会话 ID 改变且清空未调用模型。检查进程没有宿主工具或 MCP 服务，关闭会话持久化，使用单独的临时目录。主 planner 的上下文以及内层判断图像不会经这个工具转发给另一方。

每个 cell 最多发一次视觉判断，等待上限为 8 秒。输入需来自同一已记录 episode，抬升后的 step 必须是当前观测。缺图、旧观测、隔离失败、非法输出和超时返回 `uncertain`。模型给出的 `held` 与 `not_held` 是辅助证据。工具只读取录制帧，cell 继续负责分支和恢复。已发出的检查在 `code_policy/calls.jsonl` 保留 `subplanner_elapsed_s`，汇报总决策等待时把它加回主 planner 非 cell 等待。

用 `deepseek-v4.1-flash-1017` 验证，同一进程连接约 0.36 秒，`/clear` 约 0.05 秒、API 时间为 0。清空后会话 ID 改变，模型无法复述清空前人工植入的随机值。使用历史仿真录制帧，低分辨率主视图两次成功抓取判断分别为 `not_held` 和 8 秒超时，一次空抓返回 `not_held`，耗时约 3.9 秒。腕部原图的成功抓取判断正确，耗时约 5.8 秒，空抓被判为 `held`，耗时约 4.0 秒。样本包括空抓后的回放端点，尚未构成系统的判定标注集。185 项定向测试通过，视觉判断默认关闭。 [抓稳样本](/data/wj/RPent/results/agent-async-local-replay.brJDar/compact/states.json) · [空抓样本](/data/wj/RPent/results/agent-async-pick-place-replay.ox3wHk/console.log)

## 11. 关闭专用技能的配对验证

测试覆盖 `libero_object` task 5 seed 0（番茄酱罐入筐）、`libero_spatial` task 1 seed 1（相对位置定位及碗放置）和 `libero_goal` task 0 seed 0（打开中层抽屉）。所有运行使用 Claude Code `deepseek-v4.1-flash-1017`、`--policy-mode code --no-am`、30 轮和 300 秒 planner 上限，以及 900 步原生环境上限。关闭专用搬运和视觉复核。每对使用同一 GPU，套件之间可并行，推理服务负载没有单独控制。碗任务先跑 stream，其余先跑 legacy。

首批测量比较两套现有模式。发现 legacy 可以调用 Bash 和 Read 后，新增 `--code-isolate-planner`，让两组都限制为 RPent 的 MCP 工具，且都通过独立系统提示发送执行指令。等权限复测沿用碗任务及 seed。该开关可与任意 code 回包模式独立组合。184 项相关单测通过。

| 任务 | 模式 | 原生成功 | 任务墙钟 | 总 planner 等待 | Claude 轮数 | 图像数 |
| --- | --- | :---: | ---: | ---: | ---: | ---: |
| 番茄酱罐 | legacy | 否，超时 | 315.1 s | 290.4 s | 29 | 18 |
| 番茄酱罐 | stream | 是 | 169.4 s | 124.9 s | 24 | 7 |
| 碗 | legacy | 否，超时 | 314.5 s | 274.9 s | 27 | 19 |
| 碗 | stream | 是 | 278.5 s | 216.7 s | 28 | 12 |
| 抽屉 | legacy | 否，超时 | 313.9 s | 302.1 s | 26 | 8 |
| 抽屉 | stream | 否，超时 | 314.0 s | 284.2 s | 20 | 7 |
| 碗，等权限 | legacy | 是 | 159.8 s | 121.3 s | 21 | 23 |
| 碗，等权限 | stream | 是 | 252.8 s | 209.5 s | 23 | 12 |

图像数包含首图。总 planner 等待使用第 5 节的墙钟口径，这组实验关闭视觉复核。把超时与成功同时记入表格，成功耗时对照使用两边都达到原生成功的配对。

等权限下，碗任务的 stream 图像数减少 11 张，反投影调用由 15 次增至 31 次，分割由 3 次增至 6 次，planner 等待增加 88.2 秒。该配对还包含首图和原生自动结束的差异。抽屉任务在相近的视角与位置反复测量把手，stream 执行了动作但未完成任务。当前测试覆盖三种任务结构和一个等权限配对，尚无泛化条件下总 planner 等待下降的证据。

首批日志：[罐体 legacy](/data/wj/RPent/results/agent-async-general-object-legacy.SRL911/run/transcript_object_t5_s0.json) · [罐体 stream](/data/wj/RPent/results/agent-async-general-object-stream.kkF1bw/run/transcript_object_t5_s0.json) · [碗 legacy](/data/wj/RPent/results/agent-async-general-spatial-legacy.zwSUH0/run/transcript_spatial_t1_s1.json) · [碗 stream](/data/wj/RPent/results/agent-async-general-spatial-stream.Pe4Bn7/run/transcript_spatial_t1_s1.json) · [抽屉 legacy](/data/wj/RPent/results/agent-async-general-goal-legacy.DCvs8L/run/transcript_goal_t0_s0.json) · [抽屉 stream](/data/wj/RPent/results/agent-async-general-goal-stream.q84OWX/run/transcript_goal_t0_s0.json)

等权限日志：[碗 legacy](/data/wj/RPent/results/agent-async-isolated-spatial-legacy.EKenzu/run/transcript_spatial_t1_s1.json) · [碗 stream](/data/wj/RPent/results/agent-async-isolated-spatial-stream.OHi0Yr/run/transcript_spatial_t1_s1.json)

## 12. 同帧批量定位的等权限复测

按工具名和完整参数统计历史 stream 日志，碗任务的 37 次 `segment`、`back_project` 调用里没有完全重复项，抽屉任务的 342 次调用里有 5 次重复。常见模式是在同一图像上测量多个相邻像素或区域。 [碗调用记录](/data/wj/RPent/results/agent-async-isolated-spatial-stream.OHi0Yr/run/code_policy/calls.jsonl) · [抽屉调用记录](/data/wj/RPent/results/agent-async-general-goal-stream.q84OWX/run/code_policy/calls.jsonl)

`robo.probe_depth` 接受观测的 episode、step、camera 和 resolution，以及最多 32 个命名像素或区域。批内共用同一份世界坐标图。区域返回中心、中位数、10% 和 90% 分位的 XYZ 边界及有效像素数。用实际录制的 1024 × 1024 坐标图回放 25 个像素，逐点读取和批量读取的 XYZ 一致，8 次计时中位数分别为 532.67 ms 和 22.14 ms。这是本地工具耗时。

联机基线为 `caede94`，两组均使用 Claude Code `deepseek-v4.1-flash-1017`、`--policy-mode code --no-am --code-feedback stream --code-isolate-planner`。关闭专用搬运技能和视觉复核，保持原生成功判定、30 轮、300 秒 planner 期限及 900 步环境上限。候选同时加入查询工具和批量查询的提示。每对使用同一张 NVIDIA A100 40 GB，四对分别用 GPU 2–5。每对各跑一次，均先基线后候选。不同配对有时间重叠，服务端负载和推理随机性没有控制。

| Suite / Task | Seed | 原生成功，基线 → 候选 | 总 planner 等待，基线 → 候选 | 端到端，基线 → 候选 | Claude 轮数，基线 → 候选 | 候选批次 / 查询数 |
| --- | ---: | :---: | ---: | ---: | ---: | ---: |
| `libero_object` / 5 | 2 | 是 → 是 | 65.08 → 119.46 s | 100.4 → 150.6 s | 15 → 17 | 3 / 11 |
| `libero_object` / 5 | 3 | 是 → 否 | 75.35 → 217.37 s | 119.9 → 294.7 s | 17 → 30 | 7 / 34 |
| `libero_spatial` / 1 | 2 | 否 → 否 | 247.07 → 279.03 s | 297.1 → 315.3 s | 30 → 20 | 8 / 228 |
| `libero_spatial` / 1 | 3 | 是 → 否 | 122.15 → 208.06 s | 183.0 → 267.7 s | 23 → 30 | 2 / 10 |

表中 planner 等待按第 5 节计算。`libero_spatial` seed 2 的候选达到 300 秒 planner 期限，其余失败达到 30 轮上限。四组候选等待均增加，成功数从 3/4 降到 1/4。唯一双成功配对的 planner 等待增加 54.38 秒，端到端增加 50.2 秒。所有运行的 planner 占比均超过 40%。

`libero_object` 两个 seed 首次移动分别从第 8、6 个 Python cell 提前到第 5、4 个。到首次移动的 cell 为止，两组分割和投影工具调用分别从 28、16 次降到 3、4 次，每个批量查询计一次调用。全程的分割和投影只耗费约 2.7–8.8 秒。日志显示，候选仍在抓取失败、夹持确认和放置阶段消耗后续轮次。两次碗任务的候选也表现不同，seed 2 发出了 228 个批量查询样本，seed 3 则在 Python 中额外调用了 67 次逐点反投影。当前试验同时改变了工具和提示，无法单独归因于其中一项。

从 Claude 原始事件流取首次移动所在 cell 的发出时间，扣除之前的 cell 耗时。`libero_object` seed 2、3 的这段等待分别从 33.66、18.65 秒变为 48.16、14.51 秒，`libero_spatial` seed 2、3 则从 66.00、18.18 秒变为 31.08、35.60 秒。用总 planner 等待扣除该段等待后，四组候选的剩余等待均增加，增量介于 39.88 和 146.16 秒之间。

`--libero-depth-probe` 默认关闭。复现候选时在本节的共用参数后追加该选项。工具的可迁移契约是同一份固定 RGB-D 像素网格上的批量测量，当前只接入 LIBERO，尚未验证第二个 benchmark。后续计时可按首次动作、抓取/动作恢复和完成检查拆分，用同等可见观测上的结构化动作结果在 cell 内判断是否继续，再用交替顺序复测。

全量单测有 2655 项通过、8 项跳过。配置检查确认，任务描述只记录已启用的实验选项，默认评测沿用原有字段。仓库的代码和机器人检查无发现。

| 配对 | 基线记录 | 候选记录 |
| --- | --- | --- |
| `libero_object` seed 2 | [transcript](/data/wj/RPent/results/agent-async-batch-baseline-object-s2.qEFsHP/run/transcript_object_t5_s2.json) | [transcript](/data/wj/RPent/results/agent-async-batch-candidate-object-s2.bayoDi/run/transcript_object_t5_s2.json) |
| `libero_object` seed 3 | [transcript](/data/wj/RPent/results/agent-async-batch-baseline-object-s3.gwz6fY/run/transcript_object_t5_s3.json) | [transcript](/data/wj/RPent/results/agent-async-batch-candidate-object-s3.axwYYj/run/transcript_object_t5_s3.json) |
| `libero_spatial` seed 2 | [transcript](/data/wj/RPent/results/agent-async-batch-baseline-spatial-s2.3mm3eO/run/transcript_spatial_t1_s2.json) | [transcript](/data/wj/RPent/results/agent-async-batch-candidate-spatial-s2.3KYNmT/run/transcript_spatial_t1_s2.json) |
| `libero_spatial` seed 3 | [transcript](/data/wj/RPent/results/agent-async-batch-baseline-spatial-s3.s7oyTp/run/transcript_spatial_t1_s3.json) | [transcript](/data/wj/RPent/results/agent-async-batch-candidate-spatial-s3.7hA1B7/run/transcript_spatial_t1_s3.json) |

## 13. 适配扁平物体的抓取高度

奶油奶酪盒的录制帧中，盒顶约为 19 mm，周边支撑面约为 1 mm。旧计算从盒顶固定向下偏移 25 mm，得到 −5.7 mm 的不可达目标。那次下探实际停在 9.3 mm，planner 从该位置闭合夹爪后成功抬起物体。 [旧分割测量](/data/wj/RPent/results/agent-async-pro.w1EPLM/run/segment_00.json/00.json) · [旧动作记录](/data/wj/RPent/results/agent-async-pro.w1EPLM/run/code_policy/calls.jsonl)

现在从目标掩码周边的 RGB-D 点估计局部水平支撑面。识别到低于顶面的稳定平面时，抓取目标取原高度与物体半高处两者中的较高值。估计不出来时沿用原高度。计算只用同一帧的目标掩码和坐标图。离线重算把奶油奶酪盒的抓取高度从 −5.7 mm 调至 10.0 mm，标准 LIBERO 与 PRO 语言扰动的两份字母汤罐坐标保持一致。

联机运行沿用第 12 节的 Claude 模型、权限、轮数与时间上限，增加 `--libero-transfer-skill`。GPU 2、3 分别跑 LIBERO-PRO 的两个 seed，GPU 4 跑标准 LIBERO，均为 A100 40 GB。三次都在第一次 `transfer_from_image` 调用内达到原生成功。

| 任务 | Seed | Claude 轮数 | 端到端 | Planner 等待 | 占比 | 记录 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `libero_object_task` / 0，奶油奶酪盒 | 0 | 4 | 46.1 s | 23.86 s | 51.8% | [transcript](/data/wj/RPent/results/agent-async-grasp-plane-pro-s0.HBodwk/run/transcript_object_task_t0_s0.json) |
| `libero_object_task` / 0，奶油奶酪盒 | 1 | 6 | 57.0 s | 32.54 s | 57.1% | [transcript](/data/wj/RPent/results/agent-async-grasp-plane-pro-s1.WSKhdf/run/transcript_object_task_t0_s1.json) |
| `libero_object` / 0，字母汤罐 | 0 | 8 | 122.0 s | 94.64 s | 77.6% | [transcript](/data/wj/RPent/results/agent-async-grasp-plane-can.aEo6lV/run/transcript_object_t0_s0.json) |

旧奶油奶酪盒 seed 0 运行在 planner 调用基础工具恢复后成功，耗时 146.2 秒、planner 等待 111.59 秒。新旧运行的提示、GPU 分配和 planner 选择的像素点有差异，耗时只作历史参考。字母汤罐的 8 轮主要花在首次动作前的目标消歧和几何复核。适用范围为可从上方夹取且周边支撑面可见的桌面物体。本轮通过 180 项定向单测与代码、机器人检查。

## 14. 合并上游与语义搬运

`feat/agent-async` 合入上游 `main` 的 `7c9e26f`。合并保留新组件路径、安装流程、ACP 共用会话与任务工具预算，并保留 PyRUA 的 Python 执行、首图、隔离配置和原生成功处理。第 10 节保留为历史实验记录。视觉抓取复核进程、`--code-grasp-review` 和 `robo.check_grasp` 已移除。

模型无关的 LIBERO code policy 可组合 `--libero-transfer-skill --molmo-endpoint "$MOLMO_ENDPOINT"` 启用 `robo.transfer(observation, target, destination)`。两个描述使用任务中的自然语言。Molmo 像素与 SAM3 掩码一致时，工具从同一帧测量抓放位姿，沿用顶抓和容器开口的执行能力。目的地关系由 planner 根据任务决定。出现分歧时，两路候选点和标注 PNG 绑定当前观测，机器人保持原位。紧凑回包模式下可在同一 cell 用 `robo.request_image` 附图。planner 可回传所选的 `target_point` 和 `destination_point`，过期观测会被拒绝。

全量单测通过 2810 项、跳过 8 项。最后补充的配置暴露与定位超时处理通过 218 项定向测试，代码、机器人和双语文档检查通过。合并后的 LIBERO-PRO 奶油奶酪任务用 Claude Code `deepseek-v4.1-flash-1017`、seed 0、隔离 stream 和基础工具达到原生成功，16 个 cell，端到端 203.4 秒，planner 等待 153.89 秒。这是合并回归。当前宿主缺少可用 Molmo 服务，语义搬运只验证了离线合同，字母汤罐与番茄酱罐的联机配对数据待测。 [合并回归](/data/wj/RPent/results/agent-async-upstream-smoke.v6r4Dn/run/transcript_object_task_t0_s0.json)

## 15. 搬运 skill 目录与 LIBERO-PRO 复测

`robots/libero/skills/transfer/` 集中维护调用提示和组合工具。Toolkit 负责注册、动作调度和观测记录，底层坐标测量与运动原语供其他技能继续复用。原来的两套工具签名保持兼容。语义搬运执行日志增加候选点与定位耗时，定位精度可以对照动作前的录制帧检查。202 项定向单测通过。

像素组用 `--libero-type pro --policy-mode code --no-am --code-feedback stream --code-isolate-planner --libero-transfer-skill`。模型为 Claude Code `deepseek-v4.1-flash-1017`，限制 30 个 planner 工具调用、300 秒 planner 期限和 900 步仿真步数。GPU 2–5 分别运行奶油奶酪和番茄酱各两个 seed。环境日志确认分别启用任务扰动和语言扰动。

| 任务 | Seed | 原生成功 | 像素 skill 执行 | 端到端 | Planner 等待 |
| --- | ---: | :---: | --- | ---: | ---: |
| `libero_object_task` / 0 奶油奶酪 | 0 | 是 | 首次成功 | 40.6 s | 17.54 s |
| `libero_object_task` / 0 奶油奶酪 | 1 | 是 | 抬升后滑落，基础工具恢复 | 200.4 s | 144.04 s |
| `libero_object_lan` / 5 番茄酱 | 0 | 是 | 首次定位拒绝，第二次成功 | 54.9 s | 28.31 s |
| `libero_object_lan` / 5 番茄酱 | 1 | 是 | 首次成功 | 60.5 s | 33.61 s |

像素组和语义组使用同一任务、seed、GPU 与权限。像素组先运行，语义组追加独立的 `--molmo-endpoint`，共享 GPU 1 上的服务。真实模型使用 `allenai/Molmo2-4B` 的 `042abfa` 权重，四个分片均按上游 SHA-256 校验。 [运行目录](/data/wj/RPent/results/agent-async-pro-transfer.sCz5dc) · [语义组启动脚本](/data/wj/RPent/results/agent-async-pro-transfer.sCz5dc/run-semantic.sh)

| 任务 | Seed | 原生成功 | planner 实际执行路径 | 端到端 | Planner 等待 |
| --- | ---: | :---: | --- | ---: | ---: |
| 奶油奶酪 | 0 | 是 | 像素搬运 | 130.0 s | 97.80 s |
| 奶油奶酪 | 1 | 是 | 基础动作 | 87.3 s | 56.63 s |
| 番茄酱 | 0 | 是 | 首次语义搬运成功 | 40.9 s | 15.47 s |
| 番茄酱 | 1 | 是 | 首次语义搬运成功 | 47.6 s | 22.93 s |

首帧检查对四张图分别查询目标和篮筐，真实 Molmo 单次耗时 0.81–1.43 秒。按标注原图核对，篮筐 4/4、奶油奶酪 2/2 定位正确。两个番茄酱样本只用短名称时都指向烧烤酱瓶。联机的两次成功调用都包含来自图像的外观或相对位置描述，语义定位共耗时 3.65 和 4.53 秒。两组端到端及绝对 planner 等待均下降，但单次配对无法控制运行顺序、模型随机性和服务负载。奶油奶酪联机结果反映了语义工具可用时的实际使用率。 [首帧定位日志](/data/wj/RPent/results/agent-async-pro-transfer.sCz5dc/molmo-frame-probes.jsonl) · [定位标注图](/data/wj/RPent/results/agent-async-pro-transfer.sCz5dc/molmo-first-frame-points.jpg)

另外用真实 Molmo、SAM3 和 LIBERO-PRO 直接执行组合工具，短描述的四组都返回候选图，保持 step 0。奶油奶酪的 SAM3 文本分割未给出可用掩码，番茄酱的两路候选不一致。按图人工核对候选后，给同一帧传入确认像素，奶油奶酪 seed 0 和两组番茄酱原生成功，奶油奶酪 seed 1 抬升时滑落。该 seed 的薄盒抓取目标为 18.9 mm，成功 seed 为 10.0 mm。此次样本覆盖两种物体和两个扰动套件，定位失败与抓取稳定性应分别衡量。 [奶油奶酪滑落](/data/wj/RPent/results/agent-async-pro-transfer.sCz5dc/confirmed-cream-s1/console.log) · [番茄酱候选确认](/data/wj/RPent/results/agent-async-pro-transfer.sCz5dc/confirmed-tomato-s0/console.log)
