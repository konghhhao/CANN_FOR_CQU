# AddRmsNormBias 优化交接文档

更新时间：2026-09-21

## 1. 项目与稳定基线

- 项目：CANNJudge `addrmsnormbias`
- 当前 Git 基线提交：`58555d4`（`【feat】update 20260918`）
- Kernel 入口：`add_rms_norm_bias_custom`
- 当前设计约束：每次迭代只能启动 1 个 Kernel；`kernel.asc` 中应保持恰好 1 个 `<<< >>>`。
- 稳定基线已确认 15/15 通过。最近一次稳定结果中，测试 11、12、13 约为 `202.49µs / 113.33µs / 650.58µs`，具体耗时会随评测设备和负载波动。

稳定基线包含三类主要路径：

1. `KernelTinyRms`：一核一行的小尺寸场景。
2. `KernelBatchedRms`：中等尺寸的主要路径，当前最可靠。
3. `KernelResidentRms`：大维度场景，按 dtype、tile 和参数驻留策略分支。

## 2. 当前工作区状态

当前工作区不是稳定基线，而是一个尚未在 CANNLab 上验证的测试 12 候选版本：

- `kernel.asc` 新增 `KernelBatchedInputPipeline<T, FloatParams>`，约在第 281 行。
- `RunTypedRms` 约第 1492 行增加调度分支。
- `scripts/check_architecture.py` 增加了该路径的 UB 和事件生命周期检查。
- 当前 Git 状态此前显示两个文件已暂存修改；提交前应再次确认 `git status` 和 `git diff --cached`。

### 候选路径的设计

只在以下条件下启用：

```text
dtype 为 FP16/BF16
totalRows > coreCount
totalRows <= 4096
D 在 2048～8192 之间
D % 64 == 0
```

该路径的目标是测试 12，具体做法是：

- 保留原 `KernelBatchedRms` 的批大小 `8192 / D`。
- 保留原 `BlockReduceSum`、`WholeReduceSum`、向量 `Div` 和输出 cast 顺序。
- 只对 `x/residual` 做双缓冲，提前搬运下一批输入。
- `gamma/bias` 按单个 D 维驻留，不重复扩展到整批。
- 输出保持同步搬运，不使用上一版导致问题的异步输出事件。

## 3. 已尝试且失败的方案

### 3.1 单行流水 `KernelPipelinedRows`

该方案把每个 row 独立计算，并同时做输入、输出 DMA 流水。

观察到的问题：

- 首次提交出现 `Time Limit Exceeded`，原因是输入槽 release event 没有完整 drain。
- 补充 drain 后，测试 12 仍出现错误答案，错误比例先后约为 `8.70%` 和 `39.23%`。
- 虽然测试 12 用时曾降到约 `78µs`，但数值路径已经偏离稳定实现，不能继续使用。

失败原因包括：

- 单行归约颗粒度改变了原批处理路径的舍入顺序。
- 标量 `1.0f / rms` 与原向量 `Div` 的结果不同。
- 异步输出和输入事件增加了隐藏竞态风险。

该方案已从稳定版本中移除，不要恢复 `KernelPipelinedRows`。

## 4. 静态验证结果

对当前候选版本执行 `python scripts/check_architecture.py` 的结果：

```text
Numerical contracts: 1784 PASS
DMA/UB layouts: 65410 PASS
double-buffer token lifecycles: 104 PASS
Maximum allocated UB: 193280 / 196608 bytes
```

另外确认：

- Kernel launch 数量为 1。
- `kernel.asc` 花括号平衡。
- 该脚本不包含真实 Bisheng 编译和 NPU 运行，因此上述结果不能替代 CANNLab 实测。

## 5. CANNLab 远程环境

已确认的环境信息：


```text
Linux aarch64
Ascend 910
npu-smi 25.5.5
ASCEND_HOME_PATH=/home/developer/Ascend/cann-9.0.0
Bisheng clang 15.0.5
CMake 3.20.5
```

CANNLab 通过网页登录，当前没有可直接提供的公开 SSH 地址。推荐使用 Git 同步代码，然后在网页终端执行：

```bash
cd <project>
source /home/developer/Ascend/cann-9.0.0/set_env.sh
./run.sh
```

仅本地 `run.sh` 的 case0 通过不能代表 15 个隐藏测试；最终仍需提交 CANNJudge 评测。不要使用反向 SSH、Cloudflare Tunnel 等方式绕过平台访问控制。

## 6. 下一轮操作顺序

1. 先检查当前候选差异和暂存状态：

   ```bash
   git status
   git diff --cached --stat
   ```

2. 在 CANNLab 上真实编译：

   ```bash
   source /home/developer/Ascend/cann-9.0.0/set_env.sh
   rm -rf build
   cmake -S . -B build -DNPU_ARCH=dav-2201
   cmake --build build -j4
   ```

3. 编译成功后再提交隐藏测试，重点记录测试 12 的：

   - 结果是否 `Pass`。
   - 输出错误比例。
   - 用时和最优用时。

4. 如果测试 12 仍然错误，立即移除 `RunTypedRms` 中 `KernelBatchedInputPipeline` 调度分支，恢复稳定路径；不要继续修改归约、倒数或输出事件。

5. 如果测试 12 通过，再根据实际 Profiling 数据调整输入双缓冲，不要凭隐藏 shape 猜测扩大激活范围。

## 7. 回滚方式

若候选版本出现错误答案、TLE 或编译失败，可以只恢复本轮涉及的两个文件：

```bash
git restore --source=HEAD --staged --worktree -- kernel.asc scripts/check_architecture.py
```

该命令会回到 `58555d4` 稳定基线；执行前应确认没有需要保留的用户改动。
