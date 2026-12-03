# FunCAD-Harness 评分与归因

在运行目录之外生成成绩单。评分单位是一个项目、一个修订、一次正式尝试。输入来自自由创建模式的 Harness 产物。独立命令可以用于已有项目、批次归档或正在收尾的项目。以下命令适用于 Zenith，当前安装基线为 `06042c3`。

```bash
source /project_a02012413/public/guoxinrui/cadkg/funcad/env.sh
cd "$FUNCAD_REPO"
"$SIMREADY_CAD_PYTHON" -B -m funcad_scoring /path/to/projects/my_project --output /path/to/reports/my_project
"$SIMREADY_CAD_PYTHON" -B -m funcad_scoring /path/to/batch --output /path/to/reports/run_b --baseline /path/to/reports/run_a
```

`--baseline` 可省略。输出包含单题的 `scorecard.json` 和三份 `batch_scoreboard.md/.csv/.json`。多题输入按相对目录输出 `projects/<项目相对路径>/scorecard.json`。MD 给人阅读，CSV 可排序与筛选，JSON 保存完整的比较与统计。运行时使用当前 Harness 的 CAD Python。为历史证书核验使用对应代码版本和原始路径，或使用 Harness 支持的已映射归档。程序不需要模型账户。

## 怎样定位一个问题

1. 打开批次 Markdown 的“逐题定位”，看修订得分曲线、首次失败的工况与检查。“最佳正式轮的工况明细”逐项列出实际与计划时长、通过和失败的检查数、物证缺口及运动审计结果。
2. 打开该题成绩单。`latest` 是最新修订当前交付，`best_verified` 是来自单次正式尝试的历史最高记录。没有正式回执的题目输出 `best_verified=null`、历史正式得分 0。总分相同时优先最近一次。
3. 在 `revision_curve[].attempts[]` 按修订和尝试号找到详情。无正式尝试的交付在该轮 `delivery`。`requirements` 按模板里的任务 ID 汇总检查状态。计划声明但没有对应断言的要求标为 `no_planned_check`。展开 `trials[].checks[]` 可读原判据、实际操作数、数值判定、物证缺口和来源路径。相对证据路径以 `project_dir` 为起点。
4. `blocked_stage` 标记最早未完成的必经环节。`findings` 的每条归因带有阶段、观测、证据路径、归属方和下一步。`owner_bucket=null` 表示证据不足以认定责任方。阶段分描述流程进度，`publication_valid` 表示原生整机证书重验结果。

## S0–S5 量表

| 阶段 | 满分 | 算式与证据 |
|---|---:|---|
| S0 交付 | 10 | 原场景通过 Harness 场景合同，全部引用几何存在且含 STEP，得 5 分。具名清单就绪、容量及静态交付已放行、正式目录中的任务模板与源文件一致且可解析，再得 5 分。模板快照是上游跨过静态闸门后生成的程序回执。 |
| S1 几何 | 15 | 成功准备模型 6 分，初始几何审计通过 6 分。有效悬空报告得 `3 × max(0, 1 − findings/刚体数)`。缺报告或报告含 error 时，这 3 分待证。仅悬空提示扣分仍可进入 S2。 |
| S2 绑定 | 10 | 审查 ready、非空有效计划、独立 binding、使用的参数均有来源，得 5 分。正式预检覆盖全部计划工况及端口信号，再得 5 分。 |
| S3 仿真 | 15 | 按全部计划工况等权。完整完成得 1。中断有可核验轨迹时取 `min(0.4, 已确认物理时长/计划时长)`。时间取原生 CSV/姿态时钟，已有报告时与报告时间交叉核对。未运行得 0。将平均值乘 15。 |
| S4 功能 | 30 | 按每个工况计划中的检查等权，再按工况等权。通过得 1，正式值为空且有数值通过证据得 0.5，缺失或失败得 0。工况内有明确失败时该工况的断言比例上限为 0.75。总断言分上限 20。另按整项物理通过比例分配 10 分。 |
| S5 审计与证书 | 20 | 15 分按已通过运动几何审计的工况占全部计划工况的比例分配。5 分只在对应尝试通过 Harness 的 `publication_valid()` 并满足前序证据条件时获得。 |

S0–S2 是同一尝试的公共闸门，S3–S5 按工况分别推进。已通过的工况保留自己的分，未运行的工况保留在分母里。每一版和每一次尝试独立评分。末轮选择部分交付且没有本轮正式测试时，只计本轮具备的交付证据，旧回合的 `completed_tests` 仅属于历史。

`numerical_only_score` 是所有计划工况等权的纯数值断言百分比（0–100）。同量纲的缺口损失见 `evidence_gap_loss_points`，计算时仅把有数值通过证据的断言由 0.5 改为 1，保留同样分母及硬失败封顶。`score_if_numerical_evidence_accepted` 等于主分加这项损失。物理全通奖和未执行的几何审计奖均要求各自的正式证据。

`static_vs_dynamic_split` 给出阶段分和初始几何、完整仿真、物理通过、运动审计的实际数量。`dev_diagnostic_hint` 报告开发自测数和时间，标出是否晚于最近的正式结果。`budget_efficiency` 分别报告账本已计活动秒数、排除时间、最长连续拒答、重复拒答调用占比、超时仿真耗时占比。缺少工况耗时会得到 null。读取账本直接使用已落盘数值。

## 归因与比较约定

六类归属为 `author_model`、`mechanical_design`、`physics_solver`、`reviewer_binding`、`harness_infra`、`task_input_spec`。每项归因带有结构化观测。只有同一修订的正式报告才能支持该版仿真得分。Author 的回复用于判断拒答或 Provider 状态，开发自测单列。静态或动态穿透保留具体零件对、审计时间等上游字段。物证缺口依据原因文字区分 BOM、姿态或刚体范围，单凭 T01 等编号无法确定归属。

连续至少 3 次 unsupported 且随后仍有作者调用时标记重试问题。在没有连续修订归属的日志中，重试统计仍可在项目级查看。浮动提示数达到刚体数三分之一时附加 `FLOATING_PARTS_SEVERE`，这是本量表用于筛选的提示阈值，对原始运行闸门无影响。

版本对比优先匹配项目相对路径及原题。目录改名时用唯一的原题文本摘要配对。任务变更、配对有歧义、新增和移除均单列。JSON 提供逐阶段差分、主责任方及多标签归属矩阵，CSV 提供逐阶段差值和第一个失败检查。在新的输出目录生成另一批成绩单，便可保留两次运行供对照。

## 复现测试

从仓库根目录加载 Zenith 环境后执行。原生回归使用实际 STEP 几何和 PyChrono，独立测试绑定读取刚体位置，结果由 Harness 计算。

```bash
export SIMREADY_TEST_CHRONO_PYTHON="$SIMREADY_PYCHRONO_EXECUTABLE"
"$SIMREADY_CAD_PYTHON" -B -m unittest simulation_ready_cad_workflow.validation_pipeline.tests.test_funcad_scoring simulation_ready_cad_workflow.validation_pipeline.tests.test_funcad_score_native
```
