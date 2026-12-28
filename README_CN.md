# RadixPulse v4.2

面向 **魔搭 AI 公开赛 2027（方向三 · 推理经济性 · 课题 3.2：SGLang 社区）** 的 Agentic Trace 集工具链、全局时间序闭环回放器、纯 CPU 离线 KV 缓存仿真器与真机 A100 实证平台（`Apache-2.0`，支持独立 `pip install -e .`）。

- **GitHub 开源主仓（双向互链）**：[https://github.com/biubiumoli/radixpulse](https://github.com/biubiumoli/radixpulse)（Release `v4.2.0`）
- **魔搭社区公开仓（本仓）**：[https://modelscope.cn/models/biubiumoli/radixpulse](https://modelscope.cn/models/biubiumoli/radixpulse)
- **在线 60fps 实时竞速与交互式物理推演台**：[https://radixpulse-sim.pages.dev/](https://radixpulse-sim.pages.dev/)
- **完整中文提案与 Phase 1 实证报告**：见本仓 [`PROPOSAL_CN.md`](./PROPOSAL_CN.md)

## 一、课题 3.2 核心组件对齐（SGLang 社区）

1. **Agentic Trace 集与原生格式适配器（`radixpulse/sglang_trace.py`）**：原生兼容上游 SGLang `bench_serving` 的 `AgenticTraceDataset`（`python/sglang/benchmark/datasets/agentic_trace.py`）`.json` 格式（`{"metadata": ..., "conversations": [[turn, ...]]}`，每轮仅含新增非 assistant 增量消息），同时向下兼容 `.jsonl` 与公开 **AgentX Weka** 轨迹，自动补齐到达时间戳（`arrival_ts`）、工具等待时长（`tool_wait_ms`）与 `session_id`。
2. **全局时间序闭环回放器（`ClosedLoopReplayer`）**：基于最小堆离散事件调度器跨并发会话按单调非降 `simulated_ts_ms` 推进 `TURN_START / LLM_STEP_END / TOOL_CALL_EMIT / TOOL_RETURN / SESSION_END`（零未来钩子泄漏，对齐课题 3.1 口径），支持 `use_recorded_assistant_history=True` 历史锁定、SSE 流式首块 TTFT 测量与缺失 `cached_tokens` 严格报错，并提供 `Decimal` 精度 `reconcile_hit_rates()` 误差评级（`<= 1.0 pp` 优秀 / `<= 2.0 pp` 及格 / 单组合 `<= 5.0 pp`）。
3. **纯 CPU 离线 KV 缓存仿真器（`radixpulse/policies.py`）**：纯 Python 3.11+ 标准库零第三方依赖实现叶优先、16-token page 对齐的四类基础驱逐策略（`lru`、`slru`、`tlru`、`priority`）与自适应对照策略 `PhaseGuard-KV`；立项后将优先基于 **SGLang HiSim** 扩展对齐 `python/sglang/srt/mem_cache/` 的引用计数与逐出时机。
4. **真机 NVIDIA A100-40GB 硬件校准与实卡 `vLLM` 驱逐实证**：
   - 在真实 Vertex AI Spot **NVIDIA A100-SXM4-40GB** 上以 `num_gpu_blocks_override=2048`（`1.750 GiB` 受限 KV 池）实装纯 Python 插件 `PhaseGuardEvictor`（`radixpulse/vllm_evictor.py`），四轮平衡对照 `Stock -> PhaseGuard -> Stock -> PhaseGuard` 中，原版 `LRUEvictor` 误逐 `1,200 / 1,200` 块暂停 Agent 热前缀（命中 `0.00%`，恢复 P95 `188.3 ms`），`PhaseGuardEvictor` 误逐 **`0 / 1,200`**（精确命中 **`22.66%`**），恢复步 TTFT P50 降 **`-76.78%`（`40.5 ms`）**、P95 降 **`-72.52%`（`51.7 ms`）**，背景请求 P95 零惩罚（`-2.68%`），吞吐 `+3.11%`，零死锁。
   - 离线校准测得精确全 2-Hop L3 倒挂临界带宽 **`2.188 GB/s`**（A100 7B 实测重算 `0.8387 ms` vs L2 PCIe `0.0918 ms` [快 `9.1×`] vs `0.331 GB/s` 慢盘 `3.1886 ms` [慢 `3.8×`]），相对恢复提速误差仅 **`0.04 pp`**（`67.55%` vs `67.51%`），并透明披露单卡高并发连续批处理队列的绝对 TTFT MAPE 边界（`43.3–63.1%`）。

## 二、课题 3.2 纯 CPU 闭环四策略实测（`results/sglang_agentic_trace_native.json`）

| L1 容量（16-tok page） | `lru` 命中率 / P95 | `slru` 命中率 / P95 | `tlru` 命中率 / P95 | `priority` 命中率 / P95 | `PhaseGuard-KV` 命中率 / P95 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| **4 GiB**（`1,024` 块） | `20.09%` / `515.35 ms` | **`21.02%`** / **`498.33 ms`** | `20.09%` / `515.35 ms` | **`21.85%`** / `571.56 ms` | `20.85%` / `609.27 ms` |
| **8 GiB**（`2,048` 块） | `33.56%` / `428.25 ms` | `35.64%` / `428.25 ms` | `33.56%` / `428.25 ms` | `35.34%` / `428.25 ms` | **`36.51%`** / `428.25 ms` |
| **16 GiB**（`4,096` 块） | `51.09%` / `391.67 ms` | `52.96%` / `334.00 ms` | `51.09%` / `391.67 ms` | **`57.42%`** / `331.31 ms` | **`62.70%`** / **`254.00 ms`** |

## 三、本仓文件与一键安装复现

本仓包含完整提案、元数据与洁净可安装源码包：

- `PROPOSAL_CN.md`：课题 3.2 完整报名提案、公式推导与 Phase 1 实证报告
- `pyproject.toml`：PEP 621 标准包配置（纯 Python 3.11+ 标准库，`Apache-2.0`）
- `radixpulse-v4.2.0-source.tar.gz`：与 GitHub `biubiumoli/radixpulse` `v4.2.0` 同步的完整源码、测试集（`131` 项测试）、Web 交互式控制台与归档 A100 原始校准数据

```bash
# 方式 1：直接从本仓源码包解压安装
mkdir -p radixpulse-v4.2.0 && tar -xzf radixpulse-v4.2.0-source.tar.gz -C radixpulse-v4.2.0
cd radixpulse-v4.2.0 && pip install -e .

# 方式 2：从 GitHub 同步仓克隆安装
git clone https://github.com/biubiumoli/radixpulse.git && cd radixpulse && pip install -e .

# 1. 运行课题 3.2 纯 CPU 闭环四策略多容量矩阵（每步守恒不变量校验）
radixpulse replay-closed-loop \
  --trace results/sglang_agentic_trace_native.json \
  --policies lru,slru,tlru,priority,PhaseGuard-KV \
  --capacities-gib 4,8,16 \
  --verify-invariants

# 2. 零 GPU 成本复现 A100 精确 2-Hop 2.188 GB/s 硬件校准
python3 scripts/calibrate_real_gpu.py --input results/raw/real_gpu_calibration_v4_raw.json

# 3. 运行 130 项快速自动化测试（全量含慢速端到端 CLI 共 131 项）
pytest -ra -m "not slow" tests/test_radixpulse.py
```

## 四、在线 60fps 实时竞速台与交互式推演台

访问 [https://radixpulse-sim.pages.dev/](https://radixpulse-sim.pages.dev/) 可直接体验：

- **双引擎实时竞速舱**：支持 5 类 Agentic 负载场景切换（多轮工具循环、子 Agent 扇出树、RAG 共享语料、投机分支剪枝、生产混合潮汐）、5 策略自由对照、右上角 **`▶ 10 秒看懂完整事故`** 自动导览与 **`? 读图指南`** 速读浮层。
- **交互式物理推演台（Tab 02）**：自由拖动 L3 带宽（含 `2.188 GB/s` 临界红线）、切换自动旁路开关与模型/显存预算，实时观察延迟倒挂与解析插值边界（中英文双语，全 `1,296` 态 `0.0 px` 零跳动）。
- **真机实证、时序示波器与诚实代价账本（Tab 01 / 03 / 04）**：完整呈现 A100 实卡驱逐对比、帕累托前沿、SGLang T3.2 四策略矩阵与分层纯背景请求账本。
