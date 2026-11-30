# RPent 异步执行与 LIBERO 技能

`RPent-agent-async` 的 `feat/agent-async` 分支通过 PyRUA 把一连串机器人操作放进同一个 Python cell。Planner 可以在 cell 内根据动作和感知结果继续执行。性能验收以原生任务成功、端到端耗时和 planner 等待秒数为主，planner 等待占比低于 40% 是优化目标。联机实验使用 Claude Code 和 `deepseek-v4.1-flash-1017`，覆盖标准 LIBERO 与 LIBERO-PRO。

## 执行链

```mermaid
flowchart LR
    Planner["Claude Code planner"] -->|"Python cell"| Policy["CodePolicyTools"]
    Policy --> Worker["Bubblewrap 中的 Python worker"]
    Worker -->|"robo 工具调用"| Policy
    Policy --> Toolkit["LIBERO Toolkit"]
    Toolkit --> Env["仿真与运动原语"]
    Toolkit --> Skills["搬运、直线拉动与感知工具"]
    Skills --> Env
    Skills --> Perception["SAM3 · 可选 Molmo"]
    Env -->|"动作结果与观测"| Toolkit
    Toolkit --> State["EnvState 观测与轨迹"]
    State --> Skills
    State --> Policy
    Policy -->|"状态摘要与所选图像"| Planner
```

CLI 和 Dashboard 共用 `planner_policy`。启用 `--policy-mode code` 后，planner 提交 Python cell，通过 `robo` 调用已注册的机器人工具。Python 变量在同一 worker 的多个 cell 间保留。worker 在 Bubblewrap 内运行，RPent 主进程负责工具校验、调度和记录。动作沿用 Toolkit 的独占执行与取消机制。worker 超时或退出后，运行时先停止并等待机器人调用退出，再恢复后续 cell。 [策略接入](../rpent/cli/policy.py) · [cell 工具](../rpent/code_policy/toolkit.py) · [worker](../rpent/code_policy/runtime.py) · [机器人调度](../rpent/tools/toolkit.py)

`--max-turns` 控制任务级 planner 工具调用预算，`--code-max-calls` 和 `--code-timeout-s` 分别控制每个 cell 的底层调用数和墙钟时间。实验中的 `--no-am` 关闭动作模型服务，LIBERO 仍可通过控制原语、SAM3 和可选的 Molmo 执行任务。 [CLI 参数](../rpent/cli/main.py) · [LIBERO 服务配置](../robots/libero/robot_spec.py)

## 观测与回包

LIBERO 在步记录中保存机械臂位姿、夹爪开度、动作结果和环境的 `terminated`、`truncated`。RGB、深度和世界坐标图按 step 保存。校准像素引用由 `episode`、`step`、`camera` 和 `resolution` 组成，用于对齐相机图与坐标图。当前 LIBERO 在状态采集路径上同步生成和写入观测文件。 [观测采集](../robots/libero/tools.py) · [帧引用](../components/tools/rgbd/observation.py) · [状态存储](../rpent/session/base.py)

| 消费方 | 数据 |
| --- | --- |
| Python cell | 结构化的工具结果。通过 `view_env_state` 读取记录和图像工件名，通过感知工具读固定帧。 |
| Claude planner | `stream` 模式在首轮附带任务与校准概览。后续回包给出 cell 输出、观测 step、终止状态和最近工具摘要。 |
| 评测与回放 | 观测、工具调用、轨迹和分阶段计时保存在本次运行目录。 |

| `--code-feedback` | 行为 |
| --- | --- |
| `legacy`（默认） | 返回 cell 执行结果，工具产生的图像会按回包预算自动附上。 |
| `compact` | 返回精简输出、观测 step、终止状态和最近工具摘要。Planner 用 `robo.request_image(step, artifact)` 显式选图。 |
| `stream` | 沿用紧凑回包，在首轮附带校准概览。环境报告原生成功后，运行时调用 `finish`。 |

显式选图每个 cell 最多两张 PNG，合计上限 2 MiB。三种回包模式都关闭 Claude 的宿主命令和文件工具。LIBERO 无动作模型评测以环境的 `terminated` 判定成功。 [反馈策略](../rpent/code_policy/toolkit.py) · [原生成功判定](../robots/libero/toolkit.py) · [Claude 接入](../rpent/planner/claude_code.py)

在需要对同一帧检查多个像素时，可用 `--libero-depth-probe` 启用只读的 `robo.probe_depth(observation, points, windows)`。单批最多 32 个命名点或区域，共用一次坐标图加载。录制帧上的 25 点回放中，耗时中位数从 532.67 ms 降至 22.14 ms，XYZ 一致。四组联机配对的 planner 等待均增加，因此这个工具仍按需开启。 [批量测量实现](../robots/libero/tools.py)

## 搬运技能

搬运提示和组合工具集中在 `robots/libero/skills/transfer/`。LIBERO Toolkit 管理工具注册、调度和动作观测，技能复用分割、坐标测量和 `pick_place`。Planner 根据任务选择目标、目的地和放置关系。 [技能提示](../robots/libero/skills/transfer/prompts.py) · [组合工具](../robots/libero/skills/transfer/tools.py) · [底层运动](../robots/libero/tools.py)

| 入口 | 用户配置与 planner 输入 | 定位方式 |
| --- | --- | --- |
| `robo.transfer_from_image` | 开启 `--libero-transfer-skill`。传入当前观测、目标点、目的地名称和关系 `in` 或 `on`。可用 `destination_point` 指定接收物。 | SAM3 和 RGB-D 估计抓取位姿，以及容器开口或支撑面。 |
| `robo.transfer` | 再提供 `--molmo-endpoint`。传入当前观测、目标描述和目的地描述，可继续使用像素入口。 | 本地 Molmo 返回描述对应的图像坐标，SAM3 返回目标掩码。两者一致后用同一份 RGB-D 数据计算位姿。 |

两种入口都检查当前 episode 和 step。像素入口使用 `on` 时，会根据同一份掩码检查可见薄沿与内部深度，测量出可夹取的边缘后计算夹爪偏航。夹持后先短抬检查，再按夹持点相对物体中心的偏移补偿释放位置。支撑面或抓取几何不明确时返回定位原因。语义入口用于容器开口，定位有分歧时返回 `needs_confirmation` 和标注图。Planner 可为同一帧确认 `target_point` 或 `destination_point`。 [搬运实现](../robots/libero/skills/transfer/tools.py) · [抓取几何与运动原语](../robots/libero/tools.py)

## 直线拉动技能

在 `--policy-mode code --no-am` 下用 `--libero-pull-skill` 开启 `robo.pull_from_image`。`stream` 首帧列出当前注册技能及其适用条件。Planner 根据任务目标和所见场景决定哪一步可交给技能，并在输入齐备时调用。Pull 适用于可见的横杆把手和近似竖直、沿法向滑动的面板。Planner 在校准的 `agentview` 中选择横杆中心 `[row, col]`。技能拟合附近的深度数据，根据把手与面板关系确定拉轴。面板有歧义时，可在同一帧补选同一滑动面板的 `face_point`。 [技能提示](../robots/libero/skills/linear_pull/prompts.py) · [几何与控制实现](../robots/libero/skills/linear_pull/tools.py)

技能根据深度图估计横杆范围和把手下方净空。净空较小时，从横杆侧端接近，沿横杆方向闭合两指。侧夹准备位转腕停滞时，可抬高准备位再尝试一次。常规接近使用 `move_to` 分开下降、前移和接触，下降出现大残差时尝试退回并斜向接近。夹持后检查开度和面板随动。任务仍活跃且技能停止时，`log.result` 提供 `needs_continuation`、停点、目标位姿、夹爪命令和已确认行程。任务成功由环境原生 `terminated` 判定。 [位姿控制](../robots/libero/tools.py)

## 运行 LIBERO-PRO

在已配置 LIBERO-PRO、EGL、SAM3 权重、Bubblewrap 和 Claude 模型访问的环境中，运行下面的像素入口示例。输出目录位于 `/data/wj/RPent/results/`。

```bash
run_dir=$(mktemp -d /data/wj/RPent/results/agent-async-pro.XXXXXX)
python -m rpent.cli.main --robot libero --libero-type pro \
    --suite libero_object_lan --task 5 --seed 0 --max-episode-steps 900 \
    --planner claude_code --model deepseek-v4.1-flash-1017 \
    --policy-mode code --no-am --code-feedback stream \
    --libero-transfer-skill --max-turns 30 --planner-timeout-s 300 \
    --output-dir "$run_dir"
```

如需语义入口，在已启动 Molmo 服务的情况下追加 `--molmo-endpoint "$MOLMO_ENDPOINT"`。 [Molmo 服务启动指南](../docs/source-zh/rst_source/guides/flash.rst)

## 验证结果

LIBERO-PRO 配对覆盖任务扰动下的奶油奶酪盒（`libero_object_task` task 0）和语言扰动下的番茄酱罐（`libero_object_lan` task 5），每种各两个 seed。每对使用同一张 A100、相同的 planner 权限和运行上限，先跑仅开放像素入口的配置，再跑追加 Molmo 的配置。Molmo2-4B 运行在独立 GPU 上。表中同时记录追加 Molmo 后实际走的执行路径。八次联机运行均原生成功。 [原始运行目录](/data/wj/RPent/results/agent-async-pro-transfer.sCz5dc)

| 任务 | Seed | 端到端秒数<br>仅像素 → 加 Molmo | Planner 等待秒数<br>仅像素 → 加 Molmo | 加 Molmo 后的实际执行 |
| --- | ---: | ---: | ---: | --- |
| 奶油奶酪盒 | 0 | 40.6 → 130.0 | 17.54 → 97.80 | 像素搬运 |
| 奶油奶酪盒 | 1 | 200.4 → 87.3 | 144.04 → 56.63 | 基础动作 |
| 番茄酱罐 | 0 | 54.9 → 40.9 | 28.31 → 15.47 | 首次语义搬运 |
| 番茄酱罐 | 1 | 60.5 → 47.6 | 33.61 → 22.93 | 首次语义搬运 |

番茄酱罐两次都实际走了语义入口，planner 等待占比分别为 37.8% 和 48.2%。奶油奶酪盒两次由 planner 选择其他入口，单独用于观察工具采用情况。单次配对的运行顺序固定，模型采样与服务负载会影响耗时。 [番茄酱语义 seed 0](/data/wj/RPent/results/agent-async-pro-transfer.sCz5dc/semantic-tomato-s0/run/transcript_object_lan_t5_s0.json) · [番茄酱语义 seed 1](/data/wj/RPent/results/agent-async-pro-transfer.sCz5dc/semantic-tomato-s1/run/transcript_object_lan_t5_s1.json)

用真实感知服务直调语义技能时，四组短描述都返回候选并停在 step 0。两个奶油奶酪盒缺少可用的 SAM3 文本分割掩码，两个番茄酱罐的 Molmo 点落在旁边的烧烤酱瓶上。按图确认后，两个番茄酱样本和一个奶油奶酪样本原生成功，另一个奶油奶酪样本在抬升时滑落。目标描述中加入能从图像核对的外观和位置有助于区分相似物体。夹持稳定性仍需独立衡量。 [首帧定位图](/data/wj/RPent/results/agent-async-pro-transfer.sCz5dc/molmo-first-frame-points.jpg) · [滑落记录](/data/wj/RPent/results/agent-async-pro-transfer.sCz5dc/confirmed-cream-s1/console.log)

评测读取 transcript 的 `environment_success` 和 `elapsed_s`。Planner 等待用 `stats.elapsed_s` 减去该次会话中 `code_policy/cell_*.json` 的 `elapsed_s` 总和，占比再除以任务端到端时间。Molmo 和 SAM3 在 cell 内的耗时计入端到端时间，可在 `code_policy/calls.jsonl` 的搬运证据中查看。

### 标准 LIBERO 回包模式对照

用 `e6ebc63` 在标准 LIBERO 跑了 18 次联机实验。每个任务选 seed 0、1，各跑 `legacy`、`compact`、`stream` 一次。三个模式均使用 Claude Code `deepseek-v4.1-flash-1017`、`--reasoning-effort none`、`--policy-mode code --no-am` 和相同的宿主工具隔离。搬运技能、Molmo 和批量深度探测关闭。每轮限 30 次 planner 工具调用、300 秒 planner 墙钟和 900 个仿真步。每个任务和 seed 固定用一张 A100，六组覆盖三种模式的六种运行顺序。 [配置与顺序](/data/wj/RPent/results/agent-async-feedback-matrix.0p8O7o/matrix.json) · [启动脚本](/data/wj/RPent/results/agent-async-feedback-matrix.0p8O7o/run_matrix.py)

表中每个单元格依次为原生结果、端到端秒数和 planner 等待秒数。

| 任务 | Seed | `legacy` | `compact` | `stream` |
| --- | ---: | --- | --- | --- |
| `libero_object` task 5，罐入篮 | 0 | 成功 237.1 / 189.11 | 成功 258.8 / 203.60 | 失败 308.1 / 255.41 |
| `libero_object` task 5，罐入篮 | 1 | 成功 134.2 / 98.94 | 成功 212.3 / 163.02 | 成功 120.7 / 87.47 |
| `libero_spatial` task 1，碗放上盘 | 0 | 失败 268.9 / 215.55 | 失败 308.8 / 266.75 | 失败 314.1 / 251.16 |
| `libero_spatial` task 1，碗放上盘 | 1 | 失败 314.9 / 260.21 | 失败 314.6 / 264.63 | 成功 224.0 / 180.30 |
| `libero_goal` task 0，打开中层抽屉 | 0 | 失败 313.9 / 281.50 | 成功 281.9 / 236.64 | 失败 314.5 / 289.48 |
| `libero_goal` task 0，打开中层抽屉 | 1 | 失败 325.1 / 285.13 | 失败 314.0 / 287.45 | 失败 317.0 / 290.35 |

`legacy`、`compact`、`stream` 的原生成功分别为 2/6、3/6、2/6，图像数中位数分别为 18、7.5、7.5 张（含首图）。11 次失败中，10 次触及 300 秒 planner 上限，另一次耗尽 30 次调用预算。18 次运行的最低 planner 等待占比为 72.5%。番茄酱 seed 1 是唯一三个模式都原生成功的配对，`stream` 同时用时最短。成功样本覆盖的任务不同，汇总耗时无法单独用于选定默认模式。 [逐次结果](/data/wj/RPent/results/agent-async-feedback-matrix.0p8O7o/summary.csv)

番茄酱配对的三份初始概览逐像素一致。碗和抽屉配对的初始机械臂状态相同，初始概览有 13.5%–22.1% 的像素发生变化。每组只跑一次，且同一任务的两个 seed 以相同模式开跑。结果保留这两项限制，以及模型采样与并行请求负载带来的波动。

### 标准 LIBERO 的 Stream 与搬运技能

在 `5a48d52` 上重跑上述六组 `stream` 命令，仅增加 `--libero-transfer-skill` 并更换输出目录。两轮的运行时代码、任务、seed、GPU、Claude 模型、工具权限和预算一致。本轮使用像素入口，Molmo 和批量深度探测均关闭。 [配置](/data/wj/RPent/results/agent-async-stream-skill.I3HtZQ/config.json) · [启动脚本](/data/wj/RPent/results/agent-async-stream-skill.I3HtZQ/run_skill.py)

| 任务 | Seed | `stream`<br>原生结果、端到端秒数 / Planner 等待秒数 | `stream + skill`<br>原生结果、端到端秒数 / Planner 等待秒数 | Planner 等待占比<br>开启技能后 | 开启技能后的执行路径 |
| --- | ---: | --- | --- | ---: | --- |
| `libero_object` task 5，罐入篮 | 0 | 失败 308.1 / 255.41 | 成功 31.8 / 9.95 | 31.3% | 第 1 个 cell 调用像素搬运并成功 |
| `libero_object` task 5，罐入篮 | 1 | 成功 120.7 / 87.47 | 成功 50.4 / 26.47 | 52.5% | 第 5 个 cell 调用像素搬运并成功 |
| `libero_spatial` task 1，碗放上盘 | 0 | 失败 314.1 / 251.16 | 成功 171.8 / 131.58 | 76.6% | 顶抓定位拒绝，基础动作完成 |
| `libero_spatial` task 1，碗放上盘 | 1 | 成功 224.0 / 180.30 | 成功 264.1 / 216.05 | 81.8% | 顶抓定位拒绝，基础动作完成 |
| `libero_goal` task 0，打开中层抽屉 | 0 | 失败 314.5 / 289.48 | 失败 325.4 / 285.52 | 87.7% | 未调用搬运技能，Planner 超时 |
| `libero_goal` task 0，打开中层抽屉 | 1 | 失败 317.0 / 290.35 | 失败 314.1 / 290.50 | 92.5% | 未调用搬运技能，Planner 超时 |

原生成功从 2/6 变为 4/6。两轮均成功的两个配对中，番茄酱罐 seed 1 的端到端耗时减少 70.3 秒，planner 等待减少 61.0 秒。碗 seed 1 的端到端耗时增加 40.1 秒，planner 等待增加 35.7 秒。两个碗样本的 SAM3 分割均找到了候选，候选的顶面尺寸超出顶抓检查范围，技能在机械臂移动前退出。番茄酱罐 seed 0 是唯一达到 40% 目标的样本。 [六组原始记录](/data/wj/RPent/results/agent-async-stream-skill.I3HtZQ)

每对的初始机械臂状态一致。两组番茄酱罐的初始 RGB 图像逐像素一致，碗和抽屉的初始 RGB 图像有 11.3%–18.2% 的像素变化。两轮按固定顺序运行，且并发请求分布不同，每个配置与 seed 组合只执行一次。当前加速证据集中在技能直接完成的罐入篮任务。

### LIBERO 直线拉动配对

用 `c305843` 在八张 A100 上对比 `stream` 与 `stream + pull`。每对的模型、工具权限、任务、seed、GPU 和预算一致。两种配置均使用 Claude Code `deepseek-v4.1-flash-1017`、`--reasoning-effort none`，上限为 30 次工具调用、300 秒 planner 墙钟和 900 个仿真步。Seed 0 先跑基线，seed 1 先跑技能。 [配对配置](/data/wj/RPent/results/agent-async-linear-pull.Ocm18Q/cases.json) · [启动脚本](/data/wj/RPent/results/agent-async-linear-pull.Ocm18Q/run_pairs.py)

| 官方任务 | Seed | `stream`<br>结果、端到端秒数 / Planner 等待秒数 | `stream + pull`<br>结果、端到端秒数 / Planner 等待秒数 | 技能执行结果 |
| --- | ---: | --- | --- | --- |
| 标准 `libero_goal` task 0，中层 | 0 | 失败 287.0 / 228.89 | 失败 313.3 / 277.68 | 面板定位拒绝 |
| 标准 `libero_goal` task 0，中层 | 1 | 失败 313.5 / 300.15 | 失败 317.6 / 280.62 | 抽屉随动 0.135 米，未达原生成功 |
| 标准 `libero_90` task 6，底层 | 0 | 失败 314.6 / 273.17 | 失败 315.0 / 278.49 | 接近位姿未收敛 |
| 标准 `libero_90` task 6，底层 | 1 | 失败 325.6 / 297.13 | 失败 316.2 / 292.76 | 未调用技能 |
| PRO `libero_goal_task` task 0，底层 | 0 | 失败 314.5 / 274.42 | 失败 313.6 / 290.61 | 观测引用和面板定位分别被拒绝 |
| PRO `libero_goal_task` task 0，底层 | 1 | 失败 314.1 / 285.79 | 失败 316.8 / 281.04 | 接近位姿未收敛 |
| PRO `libero_goal_swap` task 0，中层 | 0 | 失败 314.6 / 296.29 | 成功 280.0 / 247.65 | 第 20 个 cell 调用技能并成功 |
| PRO `libero_goal_swap` task 0，中层 | 1 | 失败 313.6 / 287.40 | 成功 279.9 / 248.51 | 第 14 个 cell 调用技能并成功 |

官方任务的原生成功从 0/8 变为 2/8。两次成功的 planner 等待占比分别为 88.5% 和 88.8%，两轮没有共同成功的配对。两组底层任务的控制失败发生在接近阶段。每个配置与 seed 组合只跑一次。首帧 RGB 有 8.1%–21.9% 的像素变化，配对仍受初始场景与模型采样波动影响。 [逐次结果](/data/wj/RPent/results/agent-async-linear-pull.Ocm18Q/summary.csv)

#### 柜体旋转验证

官方任务的柜体偏航配置一致。用独立 BDDL 副本把标准中层任务和 PRO 底层任务的柜体分别旋转 +20° 和 −20°，沿用两者的原始任务判定，并在每个角度跑 seed 0、1 配对。离线用人工标注的像素回放两张原配置首帧和四张 −20° 首帧。原配置的估计方向分别为 4.07° 和 −0.10°，−20° 四张首帧的估计方向为 −20.10° 至 −20.08°。 [场景配置生成](/data/wj/RPent/results/agent-async-linear-pull.Ocm18Q/prepare_yaw.py) · [离线几何回放](/data/wj/RPent/results/agent-async-linear-pull.Ocm18Q/replay_geometry.jsonl)

| 相对旋转 | 任务 | Seed | `stream`<br>端到端秒数 / Planner 等待秒数 | `stream + pull`<br>端到端秒数 / Planner 等待秒数 |
| --- | --- | ---: | ---: | ---: |
| +20° | 标准中层 | 0 | 314.3 / 257.44 | 313.9 / 289.98 |
| +20° | 标准中层 | 1 | 313.9 / 292.87 | 314.4 / 292.57 |
| +20° | PRO 底层 | 0 | 313.9 / 285.88 | 314.4 / 291.93 |
| +20° | PRO 底层 | 1 | 313.7 / 290.31 | 314.1 / 296.27 |
| −20° | 标准中层 | 0 | 313.7 / 282.17 | 313.8 / 272.52 |
| −20° | 标准中层 | 1 | 314.2 / 285.89 | 314.4 / 296.99 |
| −20° | PRO 底层 | 0 | 313.8 / 278.44 | 314.0 / 267.19 |
| −20° | PRO 底层 | 1 | 313.4 / 291.11 | 314.2 / 271.39 |

旋转场景的两种模式均为 0/8。+20° 的固定视角中柜体侧面遮挡了大部分面板，四个开启技能的样本均未调用。−20° 中有两组调用了技能，测出约 −20° 的拉动方向，接近位姿均未收敛。另用实时画面人工指定两组点，标准中层和 PRO 底层也均在接近阶段停止，目标位置残差分别为 31.0 和 64.7 毫米。实测泛化止于可见面板的拉轴估计，机器人接近路径和 planner 的技能采用率仍限制端到端效果。 [旋转配对脚本](/data/wj/RPent/results/agent-async-linear-pull.Ocm18Q/run_yaw.py) · [标准直调](/data/wj/RPent/results/agent-async-linear-pull.Ocm18Q/direct-yaw-minus-standard.log) · [PRO 直调](/data/wj/RPent/results/agent-async-linear-pull.Ocm18Q/direct-yaw-minus-pro.log)

#### 首帧引导与单点拉动

在 `39ab619` 上沿用八组官方任务的命令、模型、宿主工具隔离和 GPU，和上一轮开启 Pull 的结果比较。本轮只使用像素与深度。六张有可见面板的录像首帧仅给把手点，测得的方向与场景设定相差至多约 0.1°。另一个面板遮挡样本返回定位歧义。 [复测命令](/data/wj/RPent/results/agent-async-linear-pull-first.RjiRQ4/run_first.py)

| 任务 | Seed | 首次调用 cell<br>原版 → 本轮 | 原生结果与端到端秒数 / Planner 等待秒数<br>原版 → 本轮 |
| --- | ---: | --- | --- |
| 标准中层 | 0 | 13 → 3 | 失败 313.3 / 277.68 → 成功 48.1 / 24.33 |
| 标准中层 | 1 | 17 → 19 | 失败 317.6 / 280.62 → 失败 324.1 / 278.84 |
| 标准底层 | 0 | 13 → 6 | 失败 315.0 / 278.49 → 失败 318.2 / 279.01 |
| 标准底层 | 1 | 未调用 → 10 | 失败 316.2 / 292.76 → 失败 317.9 / 283.42 |
| PRO 底层 | 0 | 17 → 1 | 失败 313.6 / 290.61 → 失败 317.6 / 269.49 |
| PRO 底层 | 1 | 14 → 1 | 失败 316.8 / 281.04 → 失败 289.7 / 234.25 |
| PRO 位置扰动中层 | 0 | 20 → 3 | 成功 280.0 / 247.65 → 成功 46.5 / 26.14 |
| PRO 位置扰动中层 | 1 | 14 → 3 | 成功 279.9 / 248.51 → 成功 89.0 / 65.66 |

原生成功从 2/8 增至 3/8。三次成功均在第 3 个 cell 用单点 Pull 完成。本轮成功样本的最低 planner 等待占比为 50.6%。四个底层样本到达了准备位姿，下降时的最终位置残差为 53–65 毫米。每对首帧 RGB 有 7.2%–21.5% 的像素变化。两轮运行时间和并发请求分布不同，因此耗时变化同时包含场景和模型采样波动。 [逐次结果](/data/wj/RPent/results/agent-async-linear-pull-first.RjiRQ4/summary.csv)

#### 任务选择与原语接力

同时开放 Pull 和 Transfer，用相同 Claude 模型和预算重跑八组标准 LIBERO 与 LIBERO-PRO 任务。该轮包含技能选择和分段接近，跑完后补了 `needs_continuation` 状态，在单测中验证了停滞交接。 [逐次结果](/data/wj/RPent/results/agent-async-skill-selection.uyfOaV/summary.csv)

| 场景 | 原生成功 | 端到端 / Planner 等待（秒） | 观察 |
| --- | ---: | --- | --- |
| 标准中层，seed 0、1 | 2/2 | 252.6 / 207.10、243.7 / 196.46 | seed 0 由 Pull 完成。seed 1 拉动 0.111 米并松爪，planner 从新观测重新夹持，用 `move_to` 完成剩余行程 |
| PRO 位置扰动中层，seed 1 | 1/1 | 92.1 / 58.72 | 在第 7 个 cell 调用 Pull 并成功 |
| 标准底层，seed 0、1 | 0/2 | 317.1 / 276.91、328.7 / 262.38 | 首次面板拟合被拒绝。重选后在独立下降阶段停住，位置残差约 63 毫米 |
| PRO 底层，seed 0 | 0/1 | 317.1 / 269.46 | 首次面板拟合被拒绝。重选后下降残差为 50 毫米 |
| 番茄酱罐入篮，seed 0 | 1/1 | 48.1 / 10.20 | 第 1 个 cell 调用 Transfer，等待占比为 21.2% |
| 碗放上盘，seed 1 | 0/1 | 317.6 / 267.14 | Planner 试用了入容器技能，顶抓测量被拒绝。随后 `pick_place` 下探残差约 21 毫米 |

两项中层成功在调用前仍做了超过 200 次反投影。底层的复测说明，仅用平移原语拆分下降无法跨过当前位姿瓶颈。碗放上盘需要独立验证顶抓几何和支撑面放置。 [标准中层接力轨迹](/data/wj/RPent/results/agent-async-skill-selection.uyfOaV/libero_goal_t0_s1/run/code_policy/calls.jsonl)

#### 支撑面搬运与低位接近

同一 MuJoCo 初态下，原水平腕姿态下降残差为 62.7 毫米。接触对包括末端连杆、夹爪外壳和前方的碗。诊断场景移开碗后，同一姿态仍有夹爪外壳与桌面的接触，残差为 42.8 毫米。改变俯仰后下降残差可降至约 4–6 毫米，抓取前仍需通过柜面和夹爪外壳的间隙。一次斜向诊断轨迹拉动约 0.140 米，未触发原生成功。诊断使用固定初态和仿真接触数据，下面的联机任务沿用基准场景与环境判定。 [接触诊断](/data/wj/RPent/results/agent-async-skill-compose.SHiPjr/diagnose_low.log) · [移开遮挡物诊断](/data/wj/RPent/results/agent-async-skill-compose.SHiPjr/diagnose_clear.log) · [接近路径扫描](/data/wj/RPent/results/agent-async-skill-compose.SHiPjr/approach_sweep.log)

最终搬运版本的官方任务中，两个罐入篮样本由技能完成，端到端耗时为 64.6、58.8 秒，planner 等待分别为 25.15、15.80 秒。碗放上盘 seed 0 由技能在第 2 个 cell 完成，用时 57.6 秒，planner 等待 12.75 秒，占 22.1%。Seed 1 在本轮选中了跨度约 0.70 米的区域，技能在移动前拒绝，后续基础动作也未完成。在前一轮的有效选点中，seed 1 由支撑面技能原生完成，用时 66.0 秒，planner 等待 23.0 秒。两个 seed 的成功来自不同轮次。 [逐次结果](/data/wj/RPent/results/agent-async-skill-compose.SHiPjr/summary.csv)

| 最终 Pull 复测 | Seed | 原生成功 | 端到端 / Planner 等待（秒） | 停点 |
| --- | ---: | --- | ---: | --- |
| 标准底层 | 0 | 失败 | 317.3 / 261.27 | 中间翻腕位置残差 14.6 毫米 |
| 标准底层 | 1 | 失败 | 327.6 / 281.61 | 选点重试后，中间翻腕位置残差 14.0 毫米 |
| PRO 底层 | 0 | 失败 | 308.9 / 236.66 | 通过分段翻腕，斜向接触仍差 29.3 毫米 |
| PRO 位置扰动中层 | 1 | 成功 | 160.5 / 119.41 | 两次有效 Pull 完成 |

各轮用了同一模型、工具权限和运行上限。独立重跑会改变初始物体摆放和模型采样，表里的耗时用于观察实际执行路径。底层仍需要能绕过障碍并形成稳定夹持的候选路径。 [评测入口](/data/wj/RPent/results/agent-async-skill-compose.SHiPjr/run_compose.py) · [逐次结果](/data/wj/RPent/results/agent-async-skill-compose.SHiPjr/summary.csv)

#### 低位横向夹持

诊断中，斜向拉动接近 140 毫米的轨迹已经夹住横杆。联机样本的 29 毫米残差发生在夹持之前。横向夹持改变了夹爪和腕部的接近姿态，两个标准初态的接触诊断均触发原生成功。正式工具只读取 RGB-D：根据横杆可见宽度选侧端夹持点，根据附近支撑面判断是否使用低净空路径。人工指定把手像素时，三个底层样本均由正式工具原生完成，夹持前接触残差为 6.0–6.4 毫米。 [诊断脚本](/data/wj/RPent/results/agent-async-low-drawer.Rq6Yx6/probe.py) · [人工选点直调](/data/wj/RPent/results/agent-async-low-drawer.Rq6Yx6/direct)

| 在线任务 | Seed | 原生成功 | 端到端 / Planner 等待（秒） | Pull 所在 cell |
| --- | ---: | --- | ---: | ---: |
| 标准底层 | 0 | 成功 | 144.3 / 96.78 | 7 |
| 标准底层 | 1 | 成功 | 274.6 / 223.74 | 14 |
| PRO 底层 | 0 | 失败 | 326.0 / 278.34 | 8 |
| PRO 底层重跑 | 0 | 成功 | 65.1 / 18.91 | 4 |
| PRO 中层回归 | 1 | 成功 | 86.2 / 50.06 | 9 |

PRO 底层首次在侧夹准备位转腕停滞，重跑直接走通侧夹，接触残差为 8 毫米。此后加入的抬高重试分支在成功轨迹中未触发，其收益仍待实测。PRO 底层重跑的 planner 等待占比为 29.0%，两个标准底层样本仍为 67.1% 和 81.5%。独立重跑会受初始摆放与模型采样影响。 [首轮在线记录](/data/wj/RPent/results/agent-async-low-drawer.Rq6Yx6/online) · [PRO 重跑记录](/data/wj/RPent/results/agent-async-low-drawer.Rq6Yx6/online-retry)
