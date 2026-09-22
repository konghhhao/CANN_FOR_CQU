# CANNLab 自动化调测流程

本项目的云端调测入口是 `scripts/cannlab_autotest.sh`。它只操作当前项目下的构建目录和 `.cannlab-runs` 日志目录，适合在 CANNLab 的 WebIDE 终端或通过 CANNLab 建立的 VSCode Remote SSH 终端运行。

## 1. 一次性准备

1. 在 CANNLab 中将代码放到持久目录，例如 `/mnt/workspace/addrmsnormbias_problem_1742_template`。CANNLab 关机后，非 `/mnt/workspace` 目录中的内容可能不会保留。
2. 使用 Git 同步代码，而不是尝试寻找平台未公开的 SSH 主机地址：

   ```bash
   cd /mnt/workspace
   git clone <你的 GitCode 仓库地址> addrmsnormbias_problem_1742_template
   cd addrmsnormbias_problem_1742_template
   chmod +x scripts/cannlab_autotest.sh scripts/cannlab_matrix.sh
   ```

3. 每次本地修改后提交并推送；在 CANNLab 内更新到相同提交：

   ```bash
   git pull --ff-only
   git rev-parse --short HEAD
   ```

如果在 CANNLab WebIDE 里直接修改，也应在测试通过后提交，以便本地与云端始终指向同一个提交。

## 2. 自动化命令

```bash
# 快速检查：数学等价、UB 容量、DMA 对齐、双缓冲事件生命周期
scripts/cannlab_autotest.sh --check

# 独立目录编译，不运行算子
scripts/cannlab_autotest.sh --build

# 默认推荐：静态检查 + 项目已有的 case-0 构建、运行、校验流程
scripts/cannlab_autotest.sh --smoke

# 在 smoke 通过后，额外用 msprof 采集 case-0 性能数据
scripts/cannlab_autotest.sh --profile

# 覆盖候选的多行、大 D 分支；最后两个参数为重复次数和数据类型
scripts/cannlab_autotest.sh --bench 128 4096 50
scripts/cannlab_autotest.sh --bench 128 4096 50 bf16
scripts/cannlab_autotest.sh --bench 128 4096 50 fp32

# 同时导出该 shape 的 msprof 平均核时延和时间线
scripts/cannlab_autotest.sh --bench-profile 128 4096 50

# 一次构建后连续验证 18 个分支边界案例
scripts/cannlab_matrix.sh --quick

# 完整验证 47 个案例：三种 dtype、39/40/41 核边界、大 rows 和大 D
scripts/cannlab_matrix.sh --full
```

脚本会自动加载 `ASCEND_HOME_PATH`。在当前 CANNLab 环境中，它会优先识别 `/home/developer/Ascend/cann-9.0.0`；也可以显式指定：

```bash
ASCEND_HOME_PATH=/home/developer/Ascend/cann-9.0.0 scripts/cannlab_autotest.sh --smoke
```

## 3. 日志与性能对比

每次执行会生成一个独立目录。矩阵测试的目录名带 `-matrix` 后缀：

```text
.cannlab-runs/YYYYMMDD-HHMMSS/
  console.log       # 全部构建、运行、验证输出
  environment.txt   # 提交 SHA、工作区改动、CANN/编译器/NPU 信息
  msprof/           # 仅 --profile 时生成
```

建议一次只改变一个策略（例如仅改变测试 12 的 dispatch 阈值或流水方案），并保留对应日志目录。性能对比应以同一个 CANNLab 实例、同一提交基线和多次重复的趋势为准；单次微秒级波动不应作为决策依据。

当前候选的输入双缓冲分支只会在低精度、多行且 `2048 <= D <= 8192` 时触发；默认 Case-0 的 `(rows=1, D=64)` 不会进入该路径。先运行 `cannlab_matrix.sh --quick` 排除 40 核分界和 dtype 问题，再运行 `--full` 覆盖大规模形状。性能对比优先使用 `--bench-profile` 测量 `128x2048`、`128x4096`、`128x8192`，每项建议至少重复 50 次。`op_statistic_*.csv` 中的 `Avg Time(us)` 是本轮最适合横向比较的数值。

`--bench` 与 `--bench-profile` 的 `DTYPE` 可为 `fp16`、`bf16` 或 `fp32`，省略时保持原来的 FP16 行为。矩阵测试以正确性和边界覆盖为主，不替代 `msprof`；确定所有案例通过后，再对代表性形状做独立性能采集。

## 4. 推荐的迭代节奏

```text
本地修改 -> git commit/push -> CANNLab git pull --ff-only
        -> --check -> --smoke -> --profile
        -> 记录提交 SHA 和 msprof 结果 -> CANNJudge 提交隐藏集验证
```

CANNLab 可验证编译、NPU 执行、Case-0 正确性及性能轨迹；CANNJudge 的 15 个隐藏测试和最终排名只能通过官方提交页验证，不能也不应由脚本绕过。

## 5. 常见问题

- **找不到 CANN 环境**：先执行 `echo $ASCEND_HOME_PATH`，或在命令前显式设置该变量。
- **`msprof` 不存在**：先运行 `source "$ASCEND_HOME_PATH/set_env.sh"`，然后执行 `command -v msprof`。若镜像没有提供性能工具，`--smoke` 仍可用于功能验证。
- **日志在重启后丢失**：确认仓库和 `.cannlab-runs` 均位于 `/mnt/workspace` 下，或通过 `CANNLAB_RUNS_ROOT` 指向该目录。
- **要分析测试 12**：公开工程仅能产生 Case-0 数据；隐藏测试的 shape/数据不能在云端复现。应先在云端用此流程排除编译、运行、事件和 UB 风险，再用 CANNJudge 进行最终回归。

## 参考

- [CANNLab 用户手册](https://gitcode.com/cann/infrastructure/blob/main/docs/CANNLab/CANNLab%E7%94%A8%E6%88%B7%E6%89%8B%E5%86%8C.md)
- [msprof 性能采集说明](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/900beta1/devaids/Profiling/atlasprofiling_16_0010.html)
