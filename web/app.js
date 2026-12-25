/* RadixPulse v3.0.1 — 60fps Live Dual-Engine Radix-Tree & 3-Tier KV-Cache Telemetry Console
 * Driven 100% by real deterministic benchmark_summary.json, replay_snapshots.json & real_gpu_calibration.json.
 * Implements RSI-012 deep-cloned immutable snapshots, strict finite-number guards,
 * unclipped physical readouts vs visual gauge scales, and modal Escape/Tab/Space isolation.
 */

(() => {
  "use strict";

  const I18N = {
    zh: {
      kicker: "MODELSCOPE AI OPEN 2027 · T3.2 推理经济性",
      subtitle: "60fps 实时 Radix 前缀树拓扑与三级 KV 缓存双引擎竞速控制台 · Qwen2.5-32B BF16（4 MiB / Block）",
      meta_tests: "守恒校验",
      meta_runs: "实测矩阵",
      meta_sanity: "零共享校验",
      btn_formulas: "物理公式与守恒律",
      lbl_regime: "负载场景",
      lbl_baseline: "左舱对照基线",
      lbl_primary: "右舱挑战策略",
      band1_title: "实时双引擎 Radix-Tree 与 L1 / L2 / L3 流体竞速舱",
      sig_l1: "L1 HBM 热块",
      sig_pin: "TOOL_WAIT 软锁 / 剪枝直收",
      sig_l2: "L2 DRAM / PCIe 预取流",
      sig_l3: "L3 NVMe 阻塞读放大",
      btn_play: "竞速",
      btn_pause: "暂停",
      btn_reset: "重置",
      band2_scope_title: "同步多级内存示波器与因果物理诊断",
      band2_scope_note: "点击示波曲线任意时刻可立即跳转上方 60fps 竞速舱 · 实线为挑战策略，虚线为对照基线",
      leg_l1: "L1 HBM 占用 (8G)",
      leg_pin: "TOOL_WAIT 动态软锁",
      leg_l2: "L2 DRAM (16G)",
      leg_l3: "L3 累计读出 (实线 vs 虚线基线)",
      leg_shed: "剪枝直收点",
      lbl_live_readout: "当前步读数",
      lbl_step_blocks: "当前步块命中分布",
      kpi_p95: "首字延迟 TTFT P95",
      kpi_l1: "L1 GPU HBM 命中率",
      kpi_l3: "L3 NVMe 读出与读放大",
      kpi_mech: "因果编排代价与回收账本",
      lbl_shed: "剪枝直接回收 (Shed)",
      lbl_pf: "异步预取 DMA (Prefetch)",
      lbl_pf_waste: "未消费预取浪费率",
      lbl_mean: "平均 TTFT (Mean)",
      lbl_diag: "物理机理诊断",
      band3_title: "帕累托前沿与 L1 HBM 容量敏感度扫描",
      band3_note: "左下角为帕累托最优（更低 TTFT P95 · 更低 L3 读放大）· 右侧展示 4 / 8 / 16 / 32 GiB 全容量边界曲线（收益集中在 4–8 GiB 容量墙区间，16–32 GiB 自然收敛）",
      pareto_hint: "悬停或点击散点查看单策略完整延迟与跨层字节账本。",
      sweep_title: "L1 容量梯度扫描（mixed_production_diurnal）",
      sweep_sub: "固定 L2 = 16 GiB / L3 = 256 GiB，全容量边界 L1 ∈ {4, 8, 16, 32} GiB（16–32G 自然收敛）",
      lbl_l1_budget: "检视 L1 容量点",
      band4_title: "开放 Trace 生态兼容（Mooncake / vLLM）、30 组消融、3P 去钩子 + 10N 噪声、真卡校准与代价权衡",
      lbl_filter: "筛选场景",
      opt_all_regimes: "全部 5 类生产负载 (30 组)",
      lbl_sort: "排序",
      sort_default: "默认顺序",
      sort_p95: "TTFT P95 升序",
      sort_l1: "L1 命中率降序",
      sort_l3: "L3 读出量升序",
      mc_title: "Mooncake FAST'25 JSONL Schema 兼容回放（自回环验证；真实集群校准规划于 Phase 2）",
      mc_desc: "通过 CLI 双向导入导出 Mooncake FAST'25 JSONL Schema（当前基于内部轨迹完成 512-token Hash Chunk 自回环验证，真实集群语料校准规划于 Phase 2），并支持保守默认（零伪造共享）的 vLLM / BurstGPT CSV 导入与每步守恒校验。",
      mobile_scroll_hint: "← 左右滑动表格查看完整 12 列实测指标 →",
      th_regime: "负载场景",
      th_policy: "策略",
      th_verdict: "物理校验",
      th_hooks: "生命周期钩子",
      th_delta_p95: "P95 对比去钩子",
      th_scenario: "劣化场景",
      th_degrad: "信号劣化配置",
      th_vs_radix: "P95 vs RadixLRU",
      th_retention: "收益保持率",
      paired_title: "3P · 配对去钩子因果归因对照（mixed_production_diurnal · 纯 LLM_STEP 3 组 + 开钩子参照）",
      paired_desc: "完全相同的 286 条请求流移除全部生命周期钩子后，PhaseGuard-KV 与 S3FIFO-Prefix 严格逐位重合，独立证实收益源自因果生命周期信号。",
      noise_title: "10N · 非理想生命周期信号鲁棒性消融（延迟 / 过期 / 20%–70% 丢包 · 10 组）",
      noise_desc: "模拟真实编排层到推理引擎的 RPC 延迟、过期丢弃与概率丢包，量化 PhaseGuard-KV 在非理想信号下的真实 P95 收益保持率与平滑退化曲线。",
      gpu_cal_title: "真机 NVIDIA A100-40GB 硬件实测与 vLLM 误差校准闭环",
      gpu_cal_desc: "在 Vertex AI Spot NVIDIA A100-SXM4-40GB（a2-highgpu-1g + 150 GB pd-ssd）实测 PCIe 锁页带宽、本地 SSD、DMA-Decode 干扰，并运行真实 vLLM（Qwen2.5-7B-Instruct BF16）多轮 Agent 轨迹直接校准仿真器误差带。",
      th_gpu_run: "真机实验组",
      th_kv_pool: "真实 GPU KV 池",
      th_real_ttft: "真机 Mean / P95",
      th_sim_ttft: "仿真 Mean / P95",
      th_resume_ttft: "恢复步 Mean / P95",
      th_hit_cmp: "真机 / 仿真命中率",
      v3_cm_title: "跨模型与跨 Agent 等待分布泛化矩阵（10 组 · 消除静态容量/时长魔法数）",
      v3_cm_desc: "同一套解析价值密度 + 在线阴影价格 λ_L1 + 残差分位数 Q_ρ + 预取三道门框架（仅保留常规在线控制超参），不改任何阈值直接横跨 Qwen2.5-32B、Qwen2.5-7B 与 MLA 轻 KV 高重算模型及快/中/慢三档 Agent 等待分布。",
      th_model: "模型几何",
      th_agent_env: "Agent / 存储环境",
      th_l3_delta: "L3 读出 Δ",
      th_npl1: "无锁短请求 L1 (RL→PG)",
      v3_cost_title: "诚实代价权衡账本（Solved X → Caused Y）· 81 组离线帕累托网格差距与 Chunked Overlap",
      v3_cost_desc: "量化软锁是否挤压同机无工具短请求（Non-Pinned L1 Hit）、预取引起的真实 PCIe 阻塞（Demand Stall）、未消费预取浪费、剪枝误杀重算（0.000 GiB）、以及零调参自适应策略相对 27 点静态帕累托网格最优解的毫秒差距。",
      th_npl1_delta: "无锁 L1 变化",
      th_live_evict: "活跃逐出 (RL→PG)",
      th_pf_stall: "预取引致阻塞",
      th_pf_waste_col: "预取浪费 (GiB / %)",
      th_shed_recomp: "剪枝误杀重算",
      th_pareto_gap: "距静态帕累托最优",
      th_overlap: "Chunked Overlap Δ",
      sanity_title: "病态零共享反例校验（zero_sharing_random · RSI-010 防虚假加速门禁）",
      footer_repro: "纯 Python 3 标准库内核 · 一键复现：<code>python3 -m radixpulse.cli benchmark --seed 2027 --verify-invariants</code>",
      modal_title: "物理参数、时延方程与四项刚性守恒律",
      mod_h1: "1. Qwen2.5-32B BF16 精确 KV 字节量纲与校准基线假设参数",
      mod_p1: "校准基线假设参数（非真机实测）：L1 GPU HBM 扫描 4 / 8 / 16 / 32 GiB（默认容量墙观测点 8 GiB = 2,048 块），L2 锁页 Host DRAM = 16 GiB（全双工 PCIe Gen5 H2D/D2H 各 32 GB/s，固定开销 0.35 ms），L3 NVMe SSD = 256 GiB（共享读写总线 6 GB/s，固定开销 1.80 ms），Prefill = 12,000 tok/s，基础解码步 = 12.0 ms。基线 <code>RadixLRU</code> 为叶优先 Radix Attention 近似模型（Leaf-Priority Radix Attention approx.）。",
      mod_h2: "2. 不可变 L3 零重写、2-Hop L3 回读与串行总线 TTFT 方程",
      mod_p2: "严格遵循 Transformer 因果注意力：沿 L1 ∪ L2 ∪ L3 匹配最长连续前缀，首个全层缺失块即终止匹配并重算。不可变 KV 块通过 <code>resident_in_l3</code> 标记避免从 L2 淘汰至 L3 时重复写回 NVMe（零写放大、零总线排队）；L3 命中走真实 2-hop 路径（NVMe 6 GB/s → Host DRAM → PCIe H2D 32 GB/s → HBM）；三条物理总线采用严格非重叠区间调度，每个 KV 块携带统一就绪屏障 <code>ready_ms</code>（含逐块 12 ms/tok 解码就绪）。",
      mod_h3: "3. 解析型自适应框架（PhaseGuard-KV v3）与四项刚性不变量",
      inv_1: "<strong>字节守恒</strong>：任意事件步 t，三级均严格满足 <code>0 ≤ used_bytes == len(blocks) × block_bytes ≤ capacity_bytes</code>。",
      inv_2: "<strong>层级互斥</strong>：任意 <code>prefix_key</code> 同一时刻至多驻留于 L1 / L2 / L3 之一，零重复占位。",
      inv_3: "<strong>引用计数零泄漏</strong>：活跃请求执行期间对完整前缀加锁，步末归零；Radix 策略每步验证父节点层级不低于子节点。",
      inv_4: "<strong>零未来偷看与动态软锁预算</strong>：修改任意 <code>t &gt; t_cut</code> 未来事件后，<code>t ≤ t_cut</code> 全部状态比特级一致；以在线阴影价格 <code>λ_L1</code>、动态预算（<code>L1 − decode − prefetch</code>）、工具残差分位数 <code>Q_ρ</code> 与预取三道门全面替代静态魔法常数。",
    },
    en: {
      kicker: "MODELSCOPE AI OPEN 2027 · T3.2 INFERENCE ECONOMICS",
      subtitle: "Live 60fps Radix Prefix-Tree & 3-Tier KV-Cache Dual-Engine Race Console · Qwen2.5-32B BF16 (4 MiB / Block)",
      meta_tests: "Invariants",
      meta_runs: "Benchmark Matrix",
      meta_sanity: "Zero-Sharing",
      btn_formulas: "Physics & Invariants",
      lbl_regime: "Workload Regime",
      lbl_baseline: "Left Baseline Engine",
      lbl_primary: "Right Challenger Engine",
      band1_title: "Live Dual-Engine Radix-Tree & L1 / L2 / L3 Fluid Race Chamber",
      sig_l1: "L1 HBM Hot Blocks",
      sig_pin: "TOOL_WAIT Pin / Dead-Branch Shed",
      sig_l2: "L2 DRAM / PCIe Prefetch DMA",
      sig_l3: "L3 NVMe Stall & Read Amp",
      btn_play: "Race",
      btn_pause: "Pause",
      btn_reset: "Reset",
      band2_scope_title: "Synchronized Multi-Tier Oscilloscope & Causal Physics Diagnosis",
      band2_scope_note: "Click anywhere on the waveform to scrub the 60fps race chamber · Solid = Challenger, Dashed = Baseline",
      leg_l1: "L1 HBM Used (8G)",
      leg_pin: "TOOL_WAIT Dynamic Pin",
      leg_l2: "L2 DRAM (16G)",
      leg_l3: "Cumulative L3 Read (Solid vs Baseline Dashed)",
      leg_shed: "Pruned Shed",
      lbl_live_readout: "Current Frame",
      lbl_step_blocks: "Per-Step Block Hits",
      kpi_p95: "TTFT P95 Latency",
      kpi_l1: "L1 GPU HBM Hit Rate",
      kpi_l3: "L3 NVMe Read & Amplification",
      kpi_mech: "Causal Orchestration Ledger",
      lbl_shed: "Pruned Branch Shed",
      lbl_pf: "Async DMA Prefetch",
      lbl_pf_waste: "Unused Prefetch Waste",
      lbl_mean: "TTFT Mean",
      lbl_diag: "Physical Regime Diagnosis",
      band3_title: "Pareto Frontier & L1 HBM Capacity Scaling",
      band3_note: "Lower-left is Pareto optimal (lower TTFT P95, lower L3 Read Amp) · Right: full 4 / 8 / 16 / 32 GiB capacity boundary curve (largest gains near 4–8 GiB wall; natural convergence at 16–32 GiB)",
      pareto_hint: "Hover or click any policy point to inspect exact latency and cross-tier byte counters.",
      sweep_title: "L1 Capacity Scaling (mixed_production_diurnal)",
      sweep_sub: "Fixed L2 = 16 GiB / L3 = 256 GiB across full boundary L1 ∈ {4, 8, 16, 32} GiB (converges at 16–32 GiB)",
      lbl_l1_budget: "Inspect L1 Budget",
      band4_title: "Open-Trace Interop (Mooncake / vLLM), 30-Run Ablation, 3P + 10N, Real-GPU Calibration & Cost Ledger",
      lbl_filter: "Regime Filter",
      opt_all_regimes: "All 5 Production Regimes (30 Runs)",
      lbl_sort: "Sort By",
      sort_default: "Default Order",
      sort_p95: "TTFT P95 Ascending",
      sort_l1: "L1 Hit Descending",
      sort_l3: "L3 Read Ascending",
      mc_title: "Mooncake FAST'25 JSONL Schema Compatible Replay (Self-Roundtrip Verified; Phase 2 Real Cluster Calibration)",
      mc_desc: "Bidirectionally ingest/export Mooncake FAST'25 JSONL schema (self-roundtrip verified on 512-token hash chunks; real cluster corpus calibration planned for Phase 2) and ingest vLLM / BurstGPT CSV traces (conservative zero-fabricated-sharing default) with per-step conservation checks.",
      mobile_scroll_hint: "← Swipe horizontally to inspect all 12 benchmark columns →",
      th_regime: "Regime",
      th_policy: "Policy",
      th_verdict: "Verdict",
      th_hooks: "Lifecycle Hooks",
      th_delta_p95: "P95 vs Hooks-Off",
      th_scenario: "Scenario",
      th_degrad: "Signal Degradation",
      th_vs_radix: "P95 vs RadixLRU",
      th_retention: "Gain Retention",
      paired_title: "3P · Paired Hooks-Off Causal Attribution (mixed_production_diurnal · 3 Pure LLM_STEP Runs + Hooks-On Ref)",
      paired_desc: "Stripping all lifecycle hooks on the exact same 286 requests makes PhaseGuard-KV match S3FIFO-Prefix bit-for-bit, isolating the marginal value of causal signals.",
      noise_title: "10N · Imperfect Lifecycle-Signal Robustness Ablation (Delay / Stale / 20%–70% Drop · 10 Runs)",
      noise_desc: "Models orchestrator-to-engine RPC delay, stale arrival filtering, and packet loss to quantify PhaseGuard-KV P95 gain retention and graceful degradation.",
      gpu_cal_title: "Real NVIDIA A100-40GB Hardware Benchmarks & Live vLLM Error Calibration",
      gpu_cal_desc: "Measured pinned PCIe H2D/D2H, local pd-ssd I/O, and DMA-vs-decode interference on Vertex AI Spot NVIDIA A100-SXM4-40GB, plus live vLLM (Qwen2.5-7B-Instruct BF16) multi-turn Agent replay calibrating RadixPulse predictions.",
      th_gpu_run: "Live GPU Run",
      th_kv_pool: "Real GPU KV Pool",
      th_real_ttft: "Real Mean / P95",
      th_sim_ttft: "Sim Mean / P95",
      th_resume_ttft: "Resume Mean / P95",
      th_hit_cmp: "Real / Sim Hit Rate",
      v3_cm_title: "Cross-Model & Cross-Agent Generalization Matrix (10 Cells · No Static Capacity/Duration Magic Constants)",
      v3_cm_desc: "One analytical framework (marginal value density + online shadow price λ_L1 + per-tool residual quantile Q_ρ + 3-gate prefetch, retaining only standard online control hyperparameters) evaluated unchanged across Qwen2.5-32B, Qwen2.5-7B, MLA light-KV models, and fast/medium/slow Agent waits.",
      th_model: "Model Geometry",
      th_agent_env: "Agent / Storage",
      th_l3_delta: "L3 Read Δ",
      th_npl1: "Non-Pinned L1 (RL→PG)",
      v3_cost_title: "Honest Cost Trade-Off Ledger (Solved X → Caused Y) · 81-Run Pareto Grid Gap & Chunked Overlap",
      v3_cost_desc: "Tracks whether pinning hurts co-located non-tool requests (Non-Pinned L1 Hit), PCIe demand stalls caused by prefetch, wasted prefetch DMA, shed-reuse recompute (0.000 GiB), and adaptive gap to the best of 27 static grid configs.",
      th_npl1_delta: "Non-Pinned L1 Δ",
      th_live_evict: "Live Evicts (RL→PG)",
      th_pf_stall: "Demand Stall (PF)",
      th_pf_waste_col: "PF Waste (GiB / %)",
      th_shed_recomp: "Shed Recompute",
      th_pareto_gap: "Gap to Best Grid",
      th_overlap: "Chunked Overlap Δ",
      sanity_title: "Pathological Zero-Sharing Counterexample (zero_sharing_random · RSI-010)",
      footer_repro: "Pure Python 3 stdlib runtime · Reproduce: <code>python3 -m radixpulse.cli benchmark --seed 2027 --verify-invariants</code>",
      modal_title: "Physical Constants, Latency Equations & Four Hard Invariants",
      mod_h1: "1. Qwen2.5-32B BF16 Exact KV Units & Assumed Calibration Profile",
      mod_p1: "Assumed baseline calibration parameters (uncalibrated to physical GPU hardware): L1 GPU HBM sweep 4 / 8 / 16 / 32 GiB (default capacity-wall slice 8 GiB = 2,048 blocks), L2 pinned Host DRAM = 16 GiB (full-duplex PCIe Gen5 H2D/D2H at 32 GB/s each, 0.35 ms overhead), L3 NVMe SSD = 256 GiB (shared R/W bus at 6 GB/s, 1.80 ms overhead), Prefill = 12,000 tok/s, base decode step = 12.0 ms. Baseline <code>RadixLRU</code> models Leaf-Priority Radix Attention approx.",
      mod_h2: "2. Immutable L3 Zero-Rewrite, 2-Hop L3 Reload & Serialized Bus TTFT",
      mod_p2: "Enforces Transformer causal attention: longest contiguous match across L1 ∪ L2 ∪ L3 stops at the first total miss and recomputes the suffix. Immutable KV blocks tracked via <code>resident_in_l3</code> skip redundant NVMe writebacks on L2->L3 re-eviction; L3 hits traverse a realistic 2-hop path (NVMe 6 GB/s -> Host DRAM -> PCIe H2D 32 GB/s -> HBM); all 3 buses use strict non-overlapping interval scheduling with unified per-block <code>ready_ms</code> barriers (incl. incremental 12 ms/tok decode).",
      mod_h3: "3. Analytical Adaptive Framework (PhaseGuard-KV v3) & Four Hard Invariants",
      inv_1: "<strong>Byte Conservation</strong>: At every event t, all 3 tiers satisfy <code>0 ≤ used_bytes == len(blocks) × block_bytes ≤ capacity_bytes</code>.",
      inv_2: "<strong>Tier Exclusivity</strong>: Every <code>prefix_key</code> resides in at most one of L1, L2, or L3.",
      inv_3: "<strong>Zero Refcount Leak</strong>: Active requests hold prefix-closed refcounts during execution and release to 0 on exit; Radix policies verify parent tier >= child tier.",
      inv_4: "<strong>Zero Future Peeking & Dynamic Pin Budget</strong>: Mutating events at <code>t &gt; t_cut</code> leaves all states at <code>t ≤ t_cut</code> bit-identical; online shadow price <code>λ_L1</code>, dynamic budget (<code>L1 - decode - prefetch</code>), per-tool residual quantile <code>Q_ρ</code>, and 3-gate prefetch replace all static magic constants.",
    },
  };

  const REGIME_LABELS = {
    multi_turn_tool_loop: { zh: "多轮工具循环", en: "Multi-Turn Tool Loop" },
    fanout_subagent_tree: { zh: "子 Agent 扇出树", en: "Fanout Subagent Tree" },
    rag_shared_corpus: { zh: "RAG 共享语料", en: "RAG Shared Corpus" },
    speculative_branch_prune: { zh: "投机分支剪枝", en: "Speculative Branch Prune" },
    mixed_production_diurnal: { zh: "生产混合潮汐", en: "Mixed Production Diurnal" },
  };

  const POLICY_STYLE = {
    "PhaseGuard-KV": { color: "#FF5A36", radius: 7.5, dash: "", subtitle: "PIN + SHED + ASYNC DMA" },
    "S3FIFO-Prefix": { color: "#10B981", radius: 6, dash: "4 3", subtitle: "SMALL + MAIN + GHOST" },
    "RadixLRU": { color: "#38BDF8", radius: 6.5, dash: "6 4", subtitle: "LEAF-PRIORITY RADIX APPROX." },
    "LFU": { color: "#F59E0B", radius: 5.5, dash: "2 3", subtitle: "AGED FREQUENCY" },
    "LRU": { color: "#94A3B8", radius: 5.5, dash: "6 3", subtitle: "FLAT PER-TIER LRU" },
    "FIFO": { color: "#64748B", radius: 5, dash: "2 2", subtitle: "FLAT FIFO QUEUE" },
  };

  const RACE_POLICIES = ["FIFO", "LRU", "RadixLRU", "S3FIFO-Prefix", "PhaseGuard-KV"];

  const state = {
    lang: "zh",
    regime: "mixed_production_diurnal",
    primaryPolicy: "PhaseGuard-KV",
    baselinePolicy: "RadixLRU",
    frameIndex: 0,
    frameFloat: 0,
    playing: true,
    speed: 1,
    sweepMetric: "ttft_p95_ms",
    sweepL1Gib: 8,
    tableRegimeFilter: "ALL",
    tableSort: "default",
    modalOpen: false,
    selectedParetoPolicy: null,
  };

  let benchmarkData = null;
  let replayData = null;
  let realGpuCalData = null;
  let lastFocusedTrigger = null;
  let rafId = null;
  let lastRafTs = 0;
  let visualClockMs = 0;
  let externalClockMode = false;

  // Live physics particle & callout engine for Left (baseline) & Right (primary) chambers
  const fx = {
    left: { particles: [], callouts: [], stallFlash: 0, l1Smooth: 0, l2Smooth: 0, l3Smooth: 0, pinSmooth: 0, lastFrame: -1, needsSnap: true },
    right: { particles: [], callouts: [], stallFlash: 0, l1Smooth: 0, l2Smooth: 0, l3Smooth: 0, pinSmooth: 0, lastFrame: -1, needsSnap: true },
  };

  // Read-only last rendered telemetry diagnostics (for deterministic E2E Canvas assertions)
  const lastRenderStats = {
    leftBranchCount: 0,
    rightBranchCount: 0,
    leftIdle: false,
    rightIdle: false,
    leftP95Text: "--",
    rightP95Text: "--",
    spineP95DeltaText: "--",
    leftL3DisplayText: "--",
    rightL3DisplayText: "--",
    leftL3ActualGib: null,
    rightL3ActualGib: null,
    leftL3VisualScaleGib: 36.0,
    rightL3VisualScaleGib: 36.0,
    leftL3Overflow: false,
    rightL3Overflow: false,
  };

  const $ = (id) => document.getElementById(id);

  function isNum(v) {
    return typeof v === "number" && Number.isFinite(v);
  }

  function numOr(v, fallback = 0) {
    return isNum(v) ? v : fallback;
  }

  function fmtNum(v, decimals = 2) {
    return isNum(v) ? v.toFixed(decimals) : "--";
  }

  function fmtMs(v, decimals = 2, nbsp = false) {
    return isNum(v) ? `${v.toFixed(decimals)}${nbsp ? "\u00A0" : " "}ms` : "--";
  }

  function fmtGib(v, decimals = 2, nbsp = false, shortUnit = false) {
    if (!isNum(v)) return "--";
    if (shortUnit) return `${v.toFixed(decimals)}G`;
    return `${v.toFixed(decimals)}${nbsp ? "\u00A0" : " "}GiB`;
  }

  function fmtPct(v, decimals = 2) {
    return isNum(v) ? `${(v * 100).toFixed(decimals)}%` : "--";
  }

  function fmtSignedPct(v, decimals = 1) {
    if (!isNum(v)) return "--";
    const sign = v > 0 ? "+" : "";
    return `${sign}${v.toFixed(decimals)}%`;
  }

  function getFiniteRunningP95(frame) {
    if (!frame || !isNum(frame.running_p95_ms) || frame.running_p95_ms <= 0) return null;
    return frame.running_p95_ms;
  }

  function getAblationRow(regime, policy) {
    if (!benchmarkData || !Array.isArray(benchmarkData.ablation_30run)) return null;
    return benchmarkData.ablation_30run.find((r) => r.regime === regime && r.policy === policy) || null;
  }

  function getRegimeSnap() {
    if (!replayData || !replayData.regimes) return null;
    return replayData.regimes[state.regime] || null;
  }

  function getFrameCount() {
    const snap = getRegimeSnap();
    if (!snap || !snap.timelines || !Array.isArray(snap.timelines[state.primaryPolicy])) return 0;
    return snap.timelines[state.primaryPolicy].length;
  }

  const EXPECTED_SANITY_POLICIES = ["FIFO", "LRU", "LFU", "RadixLRU", "S3FIFO-Prefix", "PhaseGuard-KV"];

  function isValidPolicyForRegime(policyName) {
    if (typeof policyName !== "string") return false;
    const snap = getRegimeSnap();
    return Boolean(
      snap &&
      snap.timelines &&
      Object.hasOwn(snap.timelines, policyName) &&
      Array.isArray(snap.timelines[policyName]) &&
      snap.timelines[policyName].length > 0
    );
  }

  function evaluateZeroSharingSanity() {
    const rows = benchmarkData && Array.isArray(benchmarkData.zero_sharing_sanity_6run)
      ? benchmarkData.zero_sharing_sanity_6run
      : [];
    if (rows.length === 0) {
      return { status: "NA", rowStatuses: [], refP95: null, minP95: null, maxP95: null, numRequests: null };
    }
    const validObjects = rows.filter((r) => r !== null && typeof r === "object" && !Array.isArray(r));
    const validP95s = validObjects.map((r) => r.ttft_p95_ms).filter(isNum);
    const refP95 = validP95s.length > 0 ? validP95s[0] : null;
    const minP95 = validP95s.length > 0 ? Math.min(...validP95s) : null;
    const maxP95 = validP95s.length > 0 ? Math.max(...validP95s) : null;
    const numRequests = validObjects.find((r) => isNum(r.num_requests))?.num_requests ?? benchmarkData?.metadata?.zero_sharing_num_requests ?? null;

    const seenPolicies = new Set();
    let anyFail = false;
    let anyNA = false;
    let anyMalformedOrDup = false;

    const rowStatuses = rows.map((r) => {
      if (r === null || typeof r !== "object" || Array.isArray(r)) {
        anyNA = true;
        anyMalformedOrDup = true;
        return "NA";
      }
      const pol = typeof r.policy === "string" ? r.policy : "";
      const isKnownPolicy = EXPECTED_SANITY_POLICIES.includes(pol);
      if (!isKnownPolicy || seenPolicies.has(pol)) {
        anyMalformedOrDup = true;
      } else {
        seenPolicies.add(pol);
      }

      const prefixHit = isNum(r.total_prefix_hit_rate)
        ? r.total_prefix_hit_rate
        : (isNum(r.prefix_hit_rate) ? r.prefix_hit_rate : null);
      const allFinite =
        isNum(r.l1_hit_rate) &&
        isNum(prefixHit) &&
        isNum(r.recompute_rate) &&
        isNum(r.ttft_mean_ms) &&
        isNum(r.ttft_p95_ms) &&
        isNum(r.l3_read_gib);
      if (!allFinite || !isNum(refP95)) {
        anyNA = true;
        return "NA";
      }
      const pass =
        Math.abs(r.l1_hit_rate) < 1e-9 &&
        Math.abs(prefixHit) < 1e-9 &&
        Math.abs(r.recompute_rate - 1.0) < 1e-6 &&
        Math.abs(r.l3_read_gib) < 1e-9 &&
        Math.abs(r.ttft_p95_ms - refP95) < 1e-6;
      if (!pass) {
        anyFail = true;
        return "FAIL";
      }
      return "PASS";
    });

    const hasExactSix =
      rows.length === EXPECTED_SANITY_POLICIES.length &&
      seenPolicies.size === EXPECTED_SANITY_POLICIES.length &&
      EXPECTED_SANITY_POLICIES.every((p) => seenPolicies.has(p));

    if (benchmarkData?.metadata?.zero_sharing_sanity_passed === false) {
      anyFail = true;
    }
    const status = anyFail ? "FAIL" : (!hasExactSix || anyNA || anyMalformedOrDup) ? "NA" : "PASS";
    return { status, rowStatuses, refP95, minP95, maxP95, numRequests };
  }

  function renderHeaderVerificationPills() {
    const testsEl = $("meta-tests-val");
    const runsEl = $("meta-runs-val");
    const sanityEl = $("meta-sanity-val");
    if (!benchmarkData) return;

    const meta = benchmarkData.metadata || {};
    const totalRuns = isNum(meta.total_runs) ? meta.total_runs : null;
    const mooncakeList = Array.isArray(benchmarkData.mooncake_open_compat_5run)
      ? benchmarkData.mooncake_open_compat_5run
      : [];
    const pairedList = Array.isArray(benchmarkData.paired_hooks_off_ablation)
      ? benchmarkData.paired_hooks_off_ablation
      : [];
    const imperfectList = Array.isArray(benchmarkData.imperfect_signal_ablation)
      ? benchmarkData.imperfect_signal_ablation
      : [];
    const mooncakeRuns = mooncakeList.length;
    const pairedRuns = pairedList.length;
    const imperfectRuns = imperfectList.length;
    const extraVerified =
      mooncakeList.every((r) => r && r.invariants_verified === true) &&
      pairedList.every((r) => r && r.invariants_verified === true) &&
      imperfectList.every((r) => r && r.invariants_verified === true);

    if (totalRuns !== null) {
      const parts = [`${totalRuns}`];
      if (mooncakeRuns > 0) parts.push(`${mooncakeRuns}MC`);
      if (pairedRuns > 0) parts.push(`${pairedRuns}P`);
      if (imperfectRuns > 0) parts.push(`${imperfectRuns}N`);
      runsEl.textContent = parts.length > 1 ? parts.join(" + ") : `${totalRuns} Runs`;
      runsEl.className = "";
    } else {
      runsEl.textContent = "N/A";
      runsEl.className = "na-val";
    }

    if (meta.invariants_verified_all_runs === true && extraVerified && totalRuns !== null) {
      const grandTotal = totalRuns + mooncakeRuns + pairedRuns + imperfectRuns;
      testsEl.textContent = `${grandTotal}/${grandTotal} VERIFIED`;
      testsEl.className = "ok-val";
    } else if (meta.invariants_verified_all_runs === false || !extraVerified) {
      testsEl.textContent = "UNVERIFIED";
      testsEl.className = "fail-val";
    } else {
      testsEl.textContent = "N/A";
      testsEl.className = "na-val";
    }

    const sanity = evaluateZeroSharingSanity();
    if (sanity.status === "PASS") {
      sanityEl.textContent = "PASS · 0.00% Bias";
      sanityEl.className = "ok-val";
    } else if (sanity.status === "FAIL") {
      sanityEl.textContent = "FAIL · LEAK";
      sanityEl.className = "fail-val";
    } else {
      sanityEl.textContent = "N/A";
      sanityEl.className = "na-val";
    }
  }

  function buildDiagnosis(regime, pg, radix, s3) {
    if (!pg || !radix || !s3) return "--";
    const p95Drop = isNum(radix.ttft_p95_ms) && radix.ttft_p95_ms > 0 && isNum(pg.ttft_p95_ms)
      ? ((radix.ttft_p95_ms - pg.ttft_p95_ms) / radix.ttft_p95_ms) * 100
      : null;
    const l1Gain = isNum(pg.l1_hit_rate) && isNum(radix.l1_hit_rate)
      ? (pg.l1_hit_rate - radix.l1_hit_rate) * 100
      : null;
    const pfWaste = isNum(pg.prefetch_waste_rate) ? (pg.prefetch_waste_rate * 100).toFixed(1) : "--";

    const l3Drop = isNum(radix.l3_read_gib) && radix.l3_read_gib > 0 && isNum(pg.l3_read_gib)
      ? (((radix.l3_read_gib - pg.l3_read_gib) / radix.l3_read_gib) * 100).toFixed(1)
      : "0.0";

    if (state.lang === "zh") {
      switch (regime) {
        case "multi_turn_tool_loop":
          return `24 路并发 SWE-Agent 在 0.7–4.2s 工具等待期易被单轮扫描冲入 L3（RadixLRU 读出 ${fmtNum(radix.l3_read_gib, 2)} GiB、写回叠加读放大触发 NVMe 队列积压）。PhaseGuard-KV v3 凭在线阴影价格 λ_L1、动态软锁预算与三道门因果预取（${fmtNum(pg.prefetch_gib, 2)} GiB DMA，浪费 ${pfWaste}%）将 L3 读出压低 ${l3Drop}%（至 ${fmtNum(pg.l3_read_gib, 2)} GiB），TTFT P95 降低 ${fmtNum(p95Drop, 1)}%。`;
        case "fanout_subagent_tree":
          return `S3FIFO-Prefix 因 10% 试用队列在子 Agent 到达前过早驱逐父主干，导致 L3 读出升至 ${fmtNum(s3.l3_read_gib, 2)} GiB；RadixLRU 同样因 L3 读写竞争产生尾部拥塞。PhaseGuard-KV 凭 SUBAGENT_FANOUT 主干热度将 L1 命中推高 +${fmtNum(l1Gain, 1)}pp 并清零 L3 读取（预取浪费 ${pfWaste}%，P95 降低 ${fmtNum(p95Drop, 1)}%）。`;
        case "rag_shared_corpus":
          return `20% 冷尾部请求决定了各策略共同的 P95 延迟（${fmtNum(pg.ttft_p95_ms, 2)} ms）；PhaseGuard-KV 通过 Ghost 感知冷驱逐与热语料保护将 L1 命中提升 +${fmtNum(l1Gain, 1)}pp，L3 读出从 ${fmtNum(radix.l3_read_gib, 2)} GiB 压低至 ${fmtNum(pg.l3_read_gib, 2)} GiB（-${l3Drop}%），平均 TTFT 降至 ${fmtNum(pg.ttft_mean_ms, 2)} ms。`;
        case "speculative_branch_prune":
          return `验证器剪枝后，RadixLRU 仍把废弃分支写回 L2/L3 引发 ${fmtNum(radix.l3_read_gib, 2)} GiB L3 读放大与写回拥塞。PhaseGuard-KV 响应 BRANCH_PRUNED 直接释放 ${fmtNum(pg.shed_gib, 2)} GiB 私有死块且零扰动兄弟主干，L3 读出降至 ${fmtNum(pg.l3_read_gib, 2)} GiB，TTFT P95 降低 ${fmtNum(p95Drop, 1)}%。`;
        default:
          return `潮汐波峰与 18% 冷扫描混合负载下，PhaseGuard-KV 协同软锁、${fmtNum(pg.shed_gib, 2)} GiB 剪枝直收与 ${fmtNum(pg.prefetch_gib, 2)} GiB 因果预取（浪费 ${pfWaste}%），相对 RadixLRU 削减 TTFT P95 ${fmtNum(p95Drop, 1)}%、压低 L3 读出 ${l3Drop}%（${fmtNum(radix.l3_read_gib, 2)} → ${fmtNum(pg.l3_read_gib, 2)} GiB）。`;
      }
    }

    switch (regime) {
      case "multi_turn_tool_loop":
        return `24 concurrent SWE agents waiting 0.7–4.2s get washed into L3 by scans under RadixLRU (${fmtNum(radix.l3_read_gib, 2)} GiB L3 read plus writeback queueing). PhaseGuard-KV v3 pairs online shadow-price λ_L1 dynamic pinning with 3-gate causal async DMA (${fmtNum(pg.prefetch_gib, 2)} GiB prefetch, ${pfWaste}% wasted) to cut L3 reads by ${l3Drop}% (to ${fmtNum(pg.l3_read_gib, 2)} GiB) and TTFT P95 by ${fmtNum(p95Drop, 1)}%.`;
      case "fanout_subagent_tree":
        return `S3FIFO-Prefix ejects parent trunks from its 10% probationary queue before children arrive (${fmtNum(s3.l3_read_gib, 2)} GiB L3 read), while RadixLRU stalls on shared NVMe read/write queuing. PhaseGuard-KV protects trunks via SUBAGENT_FANOUT heat (+${fmtNum(l1Gain, 1)}pp L1 hit, ${fmtNum(pg.l3_read_gib, 2)} GiB L3 read; ${pfWaste}% prefetch waste, P95 -${fmtNum(p95Drop, 1)}%).`;
      case "rag_shared_corpus":
        return `20% uncached cold tail scans set a shared P95 latency (${fmtNum(pg.ttft_p95_ms, 2)} ms); Ghost-aware cold eviction lifts PhaseGuard-KV L1 hit rate by +${fmtNum(l1Gain, 1)}pp, cuts L3 reads from ${fmtNum(radix.l3_read_gib, 2)} to ${fmtNum(pg.l3_read_gib, 2)} GiB (-${l3Drop}%), and trims mean TTFT to ${fmtNum(pg.ttft_mean_ms, 2)} ms.`;
      case "speculative_branch_prune":
        return `Without branch lifecycle awareness, losing branches flush into L2/L3 (${fmtNum(radix.l3_read_gib, 2)} GiB L3 read + writeback queueing). PhaseGuard-KV sheds ${fmtNum(pg.shed_gib, 2)} GiB of unshared pruned leaves directly while preserving sibling trunks, reducing L3 reads to ${fmtNum(pg.l3_read_gib, 2)} GiB and TTFT P95 by ${fmtNum(p95Drop, 1)}%.`;
      default:
        return `Under diurnal bursts plus 18% scan noise, PhaseGuard-KV combines bounded pinning, ${fmtNum(pg.shed_gib, 2)} GiB dead-branch shedding, and ${fmtNum(pg.prefetch_gib, 2)} GiB async prefetch (${pfWaste}% wasted) to cut TTFT P95 by ${fmtNum(p95Drop, 1)}% and L3 reads by ${l3Drop}% (${fmtNum(radix.l3_read_gib, 2)} -> ${fmtNum(pg.l3_read_gib, 2)} GiB).`;
    }
  }

  /* --------------------------------------------------------------------------
   * PARTICLE & REAL-EVENT FX SPAWNER (Driven 1:1 by Simulator Frame Deltas)
   * ------------------------------------------------------------------------ */
  function spawnChamberEventFx(sideKey, frame, prevFrame, isRightChamber) {
    const bag = fx[sideKey];
    if (!frame || bag.lastFrame === frame.event_index) return;
    bag.lastFrame = frame.event_index;

    const addPacket = (kind, count, color, speedMul = 1.0) => {
      const n = Math.min(18, Math.max(1, count));
      for (let i = 0; i < n; i++) {
        bag.particles.push({
          kind,
          t: -i * 0.06,
          speed: (0.95 + ((i * 37) % 10) * 0.05) * speedMul,
          jitter: (((i * 53) % 19) - 9) * 1.15,
          color,
          size: kind === "l3_read" ? 4.2 : kind === "shed" ? 3.2 : 3.0,
          angle: ((i * 137.5) % 360) * (Math.PI / 180),
          radius: 14 + (i % 5) * 14,
        });
      }
    };

    const pushCallout = (dedupKey, text, color, ttl, slot) => {
      const existing = bag.callouts.findIndex((c) => c.key === dedupKey);
      const item = { key: dedupKey, text, color, age: 0, ttl, slot };
      if (existing >= 0) bag.callouts[existing] = item;
      else bag.callouts.push(item);
    };

    if (frame.l1_hit_blocks > 0) {
      addPacket("l1_hit", Math.ceil(frame.l1_hit_blocks / 40), "#FF5A36", 1.35);
    }
    if (frame.prefetch_blocks > 0) {
      addPacket("prefetch", Math.ceil(frame.prefetch_blocks / 18), "#38BDF8", 1.25);
      pushCallout("prefetch", `⚡ DMA +${frame.prefetch_blocks} blk`, "#38BDF8", 1.55, "left");
    }
    if (frame.l2_hit_blocks > 0) {
      addPacket("l2_read", Math.ceil(frame.l2_hit_blocks / 28), "#38BDF8", 1.05);
    }
    if (frame.l3_hit_blocks > 0) {
      addPacket("l3_read", Math.ceil(frame.l3_hit_blocks / 20), "#F59E0B", 0.82);
      bag.stallFlash = 1.0;
      const stallTxt = frame.l3_stall_ms > 0
        ? `⚠ NVMe STALL +${frame.l3_stall_ms.toFixed(0)} ms`
        : `⚠ L3 READ +${frame.l3_hit_blocks} blk`;
      pushCallout("l3", stallTxt, "#F59E0B", 1.8, "l3");
    }
    if (frame.evicted_l1_to_l2 > 0) {
      addPacket("evict_12", Math.ceil(frame.evicted_l1_to_l2 / 36), "#FF7A5C", 0.9);
    }
    if (frame.evicted_l2_to_l3 > 0) {
      addPacket("evict_23", Math.ceil(frame.evicted_l2_to_l3 / 36), "#D97706", 0.85);
    }
    if (frame.shed_blocks > 0) {
      addPacket("shed", Math.min(28, Math.max(10, Math.ceil(frame.shed_blocks / 8))), "#10B981", 1.1);
      pushCallout("shed", `✂ SHED ${(frame.shed_blocks * 4 / 1024).toFixed(2)} GiB`, "#34D399", 1.9, "right");
    } else if (frame.event_type === "TOOL_CALL_EMIT" && isRightChamber && frame.l1_pinned_gib > 0.01) {
      pushCallout("pin", `⛨ DYN PIN ${frame.l1_pinned_gib.toFixed(2)}G`, "#34D399", 1.45, "right");
    }

    // Keep particle & callout queues bounded
    if (bag.particles.length > 96) bag.particles.splice(0, bag.particles.length - 96);
    if (bag.callouts.length > 3) bag.callouts.splice(0, bag.callouts.length - 3);
  }

  function stepFx(dtSec, leftFrame, rightFrame) {
    const smoothRate = Math.min(1, dtSec * 10.5);
    [
      ["left", leftFrame],
      ["right", rightFrame],
    ].forEach(([key, fr]) => {
      const bag = fx[key];
      if (fr) {
        const tL1 = numOr(fr.l1_used_gib, 0);
        const tL2 = numOr(fr.l2_used_gib, 0);
        const tL3 = numOr(fr.l3_used_gib, 0);
        const tPin = numOr(fr.l1_pinned_gib, 0);
        if (bag.needsSnap) {
          bag.l1Smooth = tL1;
          bag.l2Smooth = tL2;
          bag.l3Smooth = tL3;
          bag.pinSmooth = tPin;
          bag.needsSnap = false;
        } else {
          bag.l1Smooth += (tL1 - bag.l1Smooth) * smoothRate;
          bag.l2Smooth += (tL2 - bag.l2Smooth) * smoothRate;
          bag.l3Smooth += (tL3 - bag.l3Smooth) * smoothRate;
          bag.pinSmooth += (tPin - bag.pinSmooth) * smoothRate;
        }
      }
      bag.stallFlash = Math.max(0, bag.stallFlash - dtSec * 1.15);
      for (let i = bag.particles.length - 1; i >= 0; i--) {
        bag.particles[i].t += dtSec * bag.particles[i].speed;
        if (bag.particles[i].t >= 1.0) bag.particles.splice(i, 1);
      }
      for (let i = bag.callouts.length - 1; i >= 0; i--) {
        bag.callouts[i].age += dtSec;
        if (bag.callouts[i].age >= bag.callouts[i].ttl) bag.callouts.splice(i, 1);
      }
    });
  }

  /* --------------------------------------------------------------------------
   * 60FPS HIDPI CANVAS RENDERER: DUAL RADIX-TREE + L1/L2/L3 FLUID CONDUITS
   * ------------------------------------------------------------------------ */
  function drawChamber(ctx, x, y, w, h, policyName, frame, bag, isChallenger) {
    const st = POLICY_STYLE[policyName] || { color: "#38BDF8", subtitle: "" };
    const accent = st.color;

    // Chamber backdrop + subtle technical grid
    ctx.save();
    ctx.beginPath();
    ctx.rect(x, y, w, h);
    ctx.clip();

    const bgGrad = ctx.createLinearGradient(x, y, x, y + h);
    bgGrad.addColorStop(0, isChallenger ? "#111724" : "#0E131D");
    bgGrad.addColorStop(1, "#0B0E15");
    ctx.fillStyle = bgGrad;
    ctx.fillRect(x, y, w, h);

    // Subtle NVMe stall red-amber edge glow if stalled
    if (bag.stallFlash > 0.02) {
      const sg = ctx.createRadialGradient(x + w * 0.82, y + h * 0.78, 10, x + w * 0.82, y + h * 0.78, w * 0.55);
      sg.addColorStop(0, `rgba(245, 158, 11, ${0.22 * bag.stallFlash})`);
      sg.addColorStop(1, "rgba(245, 158, 11, 0)");
      ctx.fillStyle = sg;
      ctx.fillRect(x, y, w, h);
    }

    // Subtle polar / schematic grid lines in tree zone
    const compact = w < 440;
    const treeTop = y + 46;
    const treeH = h * (compact ? 0.44 : 0.52);
    const rootX = x + w * 0.5;
    const rootY = treeTop + (compact ? 18 : 26);

    ctx.strokeStyle = "rgba(148, 163, 184, 0.055)";
    ctx.lineWidth = 1;
    [0.34, 0.62, 0.9].forEach((rFrac) => {
      ctx.beginPath();
      ctx.arc(rootX, rootY, Math.min(w * 0.45, treeH * 0.9) * rFrac, 0.08 * Math.PI, 0.92 * Math.PI);
      ctx.stroke();
    });

    // Chamber HUD header bar
    ctx.fillStyle = isChallenger ? "rgba(255, 90, 54, 0.09)" : "rgba(56, 189, 248, 0.06)";
    ctx.fillRect(x, y, w, 40);
    ctx.strokeStyle = "#1E2738";
    ctx.beginPath();
    ctx.moveTo(x, y + 40);
    ctx.lineTo(x + w, y + 40);
    ctx.stroke();

    // Accent bar on top edge
    ctx.fillStyle = accent;
    ctx.fillRect(x, y, w, 2);

    // Policy name & subtitle
    ctx.font = "700 13px 'JetBrains Mono', 'SF Mono', Menlo, monospace";
    ctx.fillStyle = accent;
    ctx.textAlign = "left";
    ctx.fillText(policyName, x + 14, y + 18);

    ctx.font = "500 9.5px 'JetBrains Mono', 'SF Mono', Menlo, monospace";
    ctx.fillStyle = "#7D8DA6";
    ctx.fillText(st.subtitle, x + 14, y + 32);

    // Live rolling HUD metrics (right aligned) — unified missing running_p95_ms semantics (zero future/step fallback!)
    const p95Now = getFiniteRunningP95(frame);
    const p95Label = p95Now !== null ? `P95 ${fmtNum(p95Now, 1)} ms` : "P95 --";
    const l1PctText = isNum(frame?.running_l1_hit_rate) ? `${(frame.running_l1_hit_rate * 100).toFixed(1)}%` : "--";
    const l3CumText = fmtGib(frame?.cumulative_l3_read_gib, 2);

    ctx.textAlign = "right";
    ctx.font = "700 12.5px 'JetBrains Mono', 'SF Mono', Menlo, monospace";
    ctx.fillStyle = p95Now === null ? "#94A3B8" : (isChallenger ? "#34D399" : (p95Now > 220 ? "#F59E0B" : "#EDF2F7"));
    ctx.fillText(p95Label, x + w - 14, y + 17);

    ctx.font = "500 10px 'JetBrains Mono', 'SF Mono', Menlo, monospace";
    ctx.fillStyle = "#94A3B8";
    ctx.fillText(`L1 ${l1PctText}  ·  L3 ${l3CumText}`, x + w - 14, y + 32);

    if (isChallenger) lastRenderStats.rightP95Text = p95Label;
    else lastRenderStats.leftP95Text = p95Label;

    // ---------- UPPER ZONE: LIVE ANIMATED RADIX PREFIX TREE ----------
    // P1-01 FIX: Never fabricate synthetic branches when frame.radix_branches is empty!
    const branches = Array.isArray(frame?.radix_branches) ? frame.radix_branches : [];
    const maxBr = Math.min(branches.length, compact ? 6 : 10);
    if (isChallenger) {
      lastRenderStats.rightBranchCount = maxBr;
      lastRenderStats.rightIdle = maxBr === 0;
    } else {
      lastRenderStats.leftBranchCount = maxBr;
      lastRenderStats.leftIdle = maxBr === 0;
    }

    const fanSpread = Math.min(w * 0.43, 245);
    const branchLenMax = Math.max(54, treeH - (compact ? 36 : 58));

    if (maxBr === 0) {
      ctx.font = "600 10.5px 'JetBrains Mono', 'SF Mono', Menlo, monospace";
      ctx.fillStyle = "#64748B";
      ctx.textAlign = "center";
      ctx.fillText("IDLE · 0 ACTIVE BRANCHES", rootX, rootY + Math.min(68, treeH * 0.48));
    }

    // Collect leaf labels and draw AFTER all branch curves/beads so text never gets crossed by lines
    const leafLabels = [];

    // Draw each real Radix branch
    for (let i = 0; i < maxBr; i++) {
      const br = branches[i];
      const frac = maxBr === 1 ? 0.5 : i / (maxBr - 1);
      const angle = (frac - 0.5) * 1.48; // graceful canopy spread
      const totalSafe = Math.max(16, br.total || 64);
      const lenRatio = Math.min(1.0, Math.max(0.48, totalSafe / 320));
      const len = branchLenMax * lenRatio;

      const endX = rootX + Math.sin(angle) * fanSpread * (0.58 + 0.42 * lenRatio);
      const endY = rootY + Math.cos(angle * 0.65) * len + 16;
      const ctrlX = rootX + Math.sin(angle) * fanSpread * 0.32;
      const ctrlY = rootY + len * 0.42;

      const l1Frac = Math.min(1, (br.l1 || 0) / totalSafe);
      const l2Frac = Math.min(1 - l1Frac, (br.l2 || 0) / totalSafe);
      const l3Frac = Math.min(1 - l1Frac - l2Frac, (br.l3 || 0) / totalSafe);
      const isPinned = (br.pinned || 0) > 0;
      const isActive = Boolean(br.active);

      // Base structural curve
      ctx.beginPath();
      ctx.moveTo(rootX, rootY);
      ctx.quadraticCurveTo(ctrlX, ctrlY, endX, endY);
      ctx.strokeStyle = isActive ? "rgba(237, 242, 247, 0.42)" : "rgba(148, 163, 184, 0.16)";
      ctx.lineWidth = isActive ? 2.4 : 1.3;
      ctx.stroke();

      // Sample segmented KV block beads along the Bézier curve (exact L1 / L2 / L3 tier color!)
      const segCount = 9;
      for (let s = 1; s <= segCount; s++) {
        const u = s / segCount;
        const inv = 1 - u;
        const px = inv * inv * rootX + 2 * inv * u * ctrlX + u * u * endX;
        const py = inv * inv * rootY + 2 * inv * u * ctrlY + u * u * endY;

        let beadColor = "#334155";
        let glowColor = null;
        if (u <= l1Frac) {
          beadColor = isPinned ? "#10B981" : "#FF5A36";
          glowColor = isPinned ? "rgba(16,185,129,0.45)" : "rgba(255,90,54,0.42)";
        } else if (u <= l1Frac + l2Frac) {
          beadColor = "#38BDF8";
          glowColor = "rgba(56,189,248,0.38)";
        } else if (u <= l1Frac + l2Frac + l3Frac) {
          beadColor = "#F59E0B";
          glowColor = "rgba(245,158,11,0.42)";
        }

        const pulse = isActive ? 0.55 + 0.45 * Math.sin(visualClockMs * 0.012 - s * 0.65) : 0.2;
        const r = isActive ? 3.2 + pulse * 1.1 : 2.3;

        if (glowColor && (isActive || s === segCount)) {
          ctx.beginPath();
          ctx.arc(px, py, r + 3.2, 0, Math.PI * 2);
          ctx.fillStyle = glowColor;
          ctx.fill();
        }
        ctx.beginPath();
        ctx.arc(px, py, r, 0, Math.PI * 2);
        ctx.fillStyle = beadColor;
        ctx.fill();
      }

      // Pinned shield halo around leaf tip
      if (isPinned) {
        const shieldR = 8 + 1.5 * Math.sin(visualClockMs * 0.008 + i);
        ctx.save();
        ctx.setLineDash([3, 2]);
        ctx.beginPath();
        ctx.arc(endX, endY, shieldR, 0, Math.PI * 2);
        ctx.strokeStyle = "#34D399";
        ctx.lineWidth = 1.4;
        ctx.stroke();
        ctx.restore();
      }

      if (!compact && (isActive || (w >= 460 && i % 2 === 0))) {
        const shortId = br.id.length > 13 ? `${br.id.slice(0, 12)}…` : br.id;
        leafLabels.push({ endX, endY, isActive, isPinned, shortId, idx: i });
      }
    }

    // Draw staggered high-contrast leaf badges cleanly below tips with collision avoidance
    const tierZoneYPre = y + h * 0.65;
    const maxBadgeBottomY = tierZoneYPre - 4;
    const placedLeafRects = [];
    // Active label placed first so it always wins priority
    leafLabels.sort((a, b) => (b.isActive ? 1 : 0) - (a.isActive ? 1 : 0) || a.endX - b.endX);
    for (const lb of leafLabels) {
      ctx.font = `${lb.isActive ? "700" : "500"} 9px 'JetBrains Mono', 'SF Mono', Menlo, monospace`;
      const tw = ctx.measureText(lb.shortId).width;
      const bw = tw + 10;
      const bh = 15;
      const minCenterX = x + 8 + bw / 2;
      const maxCenterX = x + w - 8 - bw / 2;
      const bxCenter = Math.max(minCenterX, Math.min(maxCenterX, lb.endX));
      const baseTop = lb.endY + (lb.isPinned ? 11 : 8);
      const yOffsets = [0, 16, -24, 30];
      let chosenTop = null;
      for (const dy of yOffsets) {
        const top = Math.min(maxBadgeBottomY - bh, Math.max(rootY + 14, baseTop + dy));
        const rect = { x0: bxCenter - bw / 2, x1: bxCenter + bw / 2, y0: top, y1: top + bh };
        const hits = placedLeafRects.some((r) => !(rect.x1 < r.x0 - 3 || rect.x0 > r.x1 + 3 || rect.y1 < r.y0 - 2 || rect.y0 > r.y1 + 2));
        if (!hits) {
          chosenTop = top;
          placedLeafRects.push(rect);
          break;
        }
      }
      if (chosenTop === null) continue;
      const rx = bxCenter - bw / 2;
      ctx.fillStyle = lb.isActive ? "rgba(11, 18, 32, 0.92)" : "rgba(11, 18, 32, 0.78)";
      ctx.fillRect(rx, chosenTop, bw, bh);
      ctx.strokeStyle = lb.isActive ? "rgba(255, 90, 54, 0.75)" : "rgba(43, 54, 75, 0.85)";
      ctx.lineWidth = 0.9;
      ctx.strokeRect(rx + 0.5, chosenTop + 0.5, bw - 1, bh - 1);
      ctx.fillStyle = lb.isActive ? "#F8FAFC" : "#CBD5E1";
      ctx.textAlign = "center";
      ctx.fillText(lb.shortId, bxCenter, chosenTop + 10.5);
    }

    // Glowing SYS ROOT hub
    const rootPulse = 0.5 + 0.5 * Math.sin(visualClockMs * 0.007);
    ctx.beginPath();
    ctx.arc(rootX, rootY, 13 + rootPulse * 3.5, 0, Math.PI * 2);
    ctx.fillStyle = isChallenger ? "rgba(255, 90, 54, 0.16)" : "rgba(56, 189, 248, 0.14)";
    ctx.fill();

    ctx.beginPath();
    ctx.arc(rootX, rootY, 7.5, 0, Math.PI * 2);
    ctx.fillStyle = "#EDF2F7";
    ctx.fill();
    ctx.lineWidth = 2;
    ctx.strokeStyle = accent;
    ctx.stroke();

    ctx.font = "700 9px 'JetBrains Mono', 'SF Mono', Menlo, monospace";
    ctx.fillStyle = "#CBD5E1";
    ctx.textAlign = "center";
    ctx.fillText("RADIX ROOT · SHARED SYS PREFIX", rootX, rootY - 12);

    // ---------- LOWER ZONE: 3-TIER MEMORY FLUID TANKS & BUS CONDUITS ----------
    const tierZoneY = y + h * 0.65;
    const tierZoneH = h - (tierZoneY - y) - 14;
    const padX = 16;
    const pipeGap = Math.max(26, Math.min(44, w * 0.068));
    const tankW = (w - padX * 2 - pipeGap * 2) / 3;
    const tankH = Math.max(82, Math.min(118, tierZoneH - 22));
    const tankY = tierZoneY + 14;

    const t1X = x + padX;
    const t2X = t1X + tankW + pipeGap;
    const t3X = t2X + tankW + pipeGap;

    // Horizontal bus pipes between tanks
    const pipeTopY = tankY + tankH * 0.32;
    const pipeBotY = tankY + tankH * 0.68;

    // PCIe Gen5 pipe (L1 <-> L2)
    ctx.strokeStyle = "rgba(56, 189, 248, 0.34)";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(t1X + tankW, pipeTopY);
    ctx.lineTo(t2X, pipeTopY);
    ctx.stroke();
    ctx.strokeStyle = "rgba(255, 90, 54, 0.25)";
    ctx.beginPath();
    ctx.moveTo(t1X + tankW, pipeBotY);
    ctx.lineTo(t2X, pipeBotY);
    ctx.stroke();

    // NVMe pipe (L2 <-> L3)
    ctx.strokeStyle = "rgba(245, 158, 11, 0.34)";
    ctx.beginPath();
    ctx.moveTo(t2X + tankW, pipeTopY);
    ctx.lineTo(t3X, pipeTopY);
    ctx.stroke();
    ctx.strokeStyle = "rgba(180, 122, 34, 0.24)";
    ctx.beginPath();
    ctx.moveTo(t2X + tankW, pipeBotY);
    ctx.lineTo(t3X, pipeBotY);
    ctx.stroke();

    // Pipe bandwidth labels
    ctx.font = "600 8.5px 'JetBrains Mono', 'SF Mono', Menlo, monospace";
    ctx.textAlign = "center";
    ctx.fillStyle = "#7DD3FC";
    ctx.fillText("PCIe", t1X + tankW + pipeGap / 2, pipeTopY - 6);
    ctx.fillStyle = "#64748B";
    ctx.fillText("32G/s", t1X + tankW + pipeGap / 2, pipeBotY + 12);

    ctx.fillStyle = "#FCD34D";
    ctx.fillText("NVMe", t2X + tankW + pipeGap / 2, pipeTopY - 6);
    ctx.fillStyle = "#64748B";
    ctx.fillText("6G/s", t2X + tankW + pipeGap / 2, pipeBotY + 12);

    // Draw individual fluid hardware tank
    const drawTank = (tx, title, capLabel, usedGib, capGib, color, pinGib = 0, extraSub = "") => {
      const fillFrac = isNum(usedGib) && isNum(capGib) && capGib > 0 ? Math.min(1, Math.max(0, usedGib / capGib)) : 0;
      const fillH = tankH * fillFrac;

      // Tank recess
      ctx.fillStyle = "#0A0D13";
      ctx.fillRect(tx, tankY, tankW, tankH);
      ctx.strokeStyle = "#263248";
      ctx.lineWidth = 1;
      ctx.strokeRect(tx + 0.5, tankY + 0.5, tankW - 1, tankH - 1);

      // Animated liquid fluid fill with gentle meniscus sine ripple
      if (fillH > 1) {
        ctx.save();
        ctx.beginPath();
        ctx.rect(tx + 1, tankY + 1, tankW - 2, tankH - 2);
        ctx.clip();

        const topLiquidY = tankY + tankH - fillH;
        const grad = ctx.createLinearGradient(tx, topLiquidY, tx, tankY + tankH);
        grad.addColorStop(0, `${color}CC`);
        grad.addColorStop(1, `${color}38`);
        ctx.fillStyle = grad;

        ctx.beginPath();
        ctx.moveTo(tx, tankY + tankH);
        ctx.lineTo(tx, topLiquidY);
        const steps = 14;
        for (let i = 0; i <= steps; i++) {
          const sx = tx + (i / steps) * tankW;
          const wave = Math.sin(visualClockMs * 0.006 + i * 0.7 + tx * 0.05) * 1.8;
          ctx.lineTo(sx, topLiquidY + wave);
        }
        ctx.lineTo(tx + tankW, tankY + tankH);
        ctx.closePath();
        ctx.fill();

        // Bright liquid surface highlight line
        ctx.strokeStyle = color;
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        for (let i = 0; i <= steps; i++) {
          const sx = tx + (i / steps) * tankW;
          const wave = Math.sin(visualClockMs * 0.006 + i * 0.7 + tx * 0.05) * 1.8;
          if (i === 0) ctx.moveTo(sx, topLiquidY + wave);
          else ctx.lineTo(sx, topLiquidY + wave);
        }
        ctx.stroke();

        // Pinned emerald sub-zone inside L1 HBM (unclamped to actual dynamic budget)
        if (pinGib > 0.01) {
          const pinH = tankH * Math.min(1.0, pinGib / capGib);
          ctx.fillStyle = "rgba(16, 185, 129, 0.38)";
          ctx.fillRect(tx + 1, tankY + tankH - pinH, tankW - 2, pinH);
          ctx.strokeStyle = "#34D399";
          ctx.lineWidth = 1.2;
          ctx.beginPath();
          ctx.moveTo(tx + 1, tankY + tankH - pinH);
          ctx.lineTo(tx + tankW - 1, tankY + tankH - pinH);
          ctx.stroke();
        }
        ctx.restore();
      }

      // Dynamic Pin Budget guide line on L1 HBM (PhaseGuard-KV v3 analytical L1_cap - decode - prefetch reserve)
      if (title.startsWith("L1") && policyName === "PhaseGuard-KV") {
        const costRow = Array.isArray(benchmarkData?.cost_side_effects_summary)
          ? benchmarkData.cost_side_effects_summary.find((r) => r.regime === state.regime)
          : null;
        const dynRatio = isNum(costRow?.policy_diagnostics?.dynamic_pin_budget_ratio)
          ? Math.max(0.25, Math.min(0.92, costRow.policy_diagnostics.dynamic_pin_budget_ratio))
          : 0.84;
        const capY = tankY + tankH * (1 - dynRatio);
        ctx.save();
        ctx.setLineDash([3, 3]);
        ctx.strokeStyle = "rgba(52, 211, 153, 0.72)";
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(tx + 2, capY);
        ctx.lineTo(tx + tankW - 2, capY);
        ctx.stroke();
        ctx.restore();
        if (tankW >= 108) {
          ctx.font = "600 8.5px 'JetBrains Mono', 'SF Mono', Menlo, monospace";
          ctx.fillStyle = "#34D399";
          ctx.textAlign = "right";
          ctx.fillText(`DYN CAP ${Math.round(dynRatio * 100)}%`, tx + tankW - 5, capY - 3);
        }
      }

      // Tank title & numeric readouts
      ctx.textAlign = "left";
      ctx.font = `700 ${tankW < 105 ? "9" : "10"}px 'JetBrains Mono', 'SF Mono', Menlo, monospace`;
      ctx.fillStyle = "#EDF2F7";
      ctx.fillText(title, tx, tankY - 5);

      if (tankW >= 115) {
        ctx.textAlign = "right";
        ctx.font = "500 9.5px 'JetBrains Mono', 'SF Mono', Menlo, monospace";
        ctx.fillStyle = "#7D8DA6";
        ctx.fillText(capLabel, tx + tankW, tankY - 5);
      }

      // P1-03 FIX: Display true unclipped physical value inside a high-contrast dark capsule so bright L1/L2 fluid never washes out text!
      const displayValText = isNum(usedGib) ? `${usedGib.toFixed(2)}${tankW < 105 ? "G" : " GiB"}` : "--";
      const valFont = `700 ${tankW < 105 ? "11" : "12.5"}px 'JetBrains Mono', 'SF Mono', Menlo, monospace`;
      const subFont = `600 ${tankW < 105 ? "8.5" : "9.5"}px 'JetBrains Mono', 'SF Mono', Menlo, monospace`;
      ctx.font = valFont;
      const valW = ctx.measureText(displayValText).width;
      let subW = 0;
      if (extraSub) {
        ctx.font = subFont;
        subW = ctx.measureText(extraSub).width;
      }
      const capBoxW = Math.min(tankW - 8, Math.max(valW, subW) + 12);
      const capBoxH = extraSub ? 32 : 18;
      ctx.fillStyle = "rgba(11, 18, 32, 0.78)";
      ctx.fillRect(tx + 4, tankY + 4, capBoxW, capBoxH);
      ctx.strokeStyle = "rgba(255, 255, 255, 0.08)";
      ctx.lineWidth = 0.75;
      ctx.strokeRect(tx + 4.5, tankY + 4.5, capBoxW - 1, capBoxH - 1);

      ctx.textAlign = "left";
      ctx.font = valFont;
      ctx.fillStyle = "#F8FAFC";
      ctx.fillText(displayValText, tx + 9, tankY + 17);

      if (extraSub) {
        ctx.font = subFont;
        const isPinSub = extraSub.startsWith("Pin ");
        const isDmaSub = extraSub.startsWith("DMA ");
        const isL3Hot = title.startsWith("L3") && numOr(frame?.cumulative_l3_read_gib, 0) > 0.5;
        ctx.fillStyle = isL3Hot ? "#FCD34D" : isPinSub ? "#6EE7B7" : isDmaSub ? "#7DD3FC" : "#E2E8F0";
        ctx.fillText(extraSub, tx + 9, tankY + 31);
      }

      if (isNum(usedGib) && isNum(capGib) && usedGib > capGib) {
        ctx.textAlign = "right";
        ctx.font = "700 8px 'JetBrains Mono', 'SF Mono', Menlo, monospace";
        ctx.fillStyle = "#FCD34D";
        ctx.fillText(`>${capGib.toFixed(0)}G SCALE`, tx + tankW - 5, tankY + tankH - 5);
      }
      return displayValText;
    };

    const l3VisualScaleGib = 36.0; // Visual fill gauge scale (0..36 GiB); numeric readout is NEVER clipped!
    const l1Actual = isNum(frame?.l1_used_gib) ? bag.l1Smooth : null;
    const l2Actual = isNum(frame?.l2_used_gib) ? bag.l2Smooth : null;
    const l3Actual = isNum(frame?.l3_used_gib) ? bag.l3Smooth : null;
    const pinActual = isNum(frame?.l1_pinned_gib) ? bag.pinSmooth : 0;

    drawTank(
      t1X,
      compact ? "L1 HBM" : "L1 GPU HBM",
      "8 GiB",
      l1Actual,
      8.0,
      "#FF5A36",
      pinActual,
      pinActual > 0.01 ? `Pin ${pinActual.toFixed(2)}G` : `Hit ${numOr(frame?.l1_hit_blocks, 0)}`
    );
    drawTank(
      t2X,
      compact ? "L2 DRAM" : "L2 Host DRAM",
      "16 GiB",
      l2Actual,
      16.0,
      "#38BDF8",
      0,
      numOr(frame?.prefetch_blocks, 0) > 0 ? `DMA +${frame.prefetch_blocks}` : `Hit ${numOr(frame?.l2_hit_blocks, 0)}`
    );
    const l3DisplayText = drawTank(
      t3X,
      compact ? "L3 NVMe" : "L3 NVMe SSD",
      "256 GiB",
      l3Actual,
      l3VisualScaleGib,
      "#F59E0B",
      0,
      `Rd ${fmtGib(frame?.cumulative_l3_read_gib, 1, false, true)}`
    );
    if (isChallenger) {
      lastRenderStats.rightL3DisplayText = l3DisplayText;
      lastRenderStats.rightL3ActualGib = l3Actual;
      lastRenderStats.rightL3VisualScaleGib = l3VisualScaleGib;
      lastRenderStats.rightL3Overflow = isNum(l3Actual) && l3Actual > l3VisualScaleGib;
    } else {
      lastRenderStats.leftL3DisplayText = l3DisplayText;
      lastRenderStats.leftL3ActualGib = l3Actual;
      lastRenderStats.leftL3VisualScaleGib = l3VisualScaleGib;
      lastRenderStats.leftL3Overflow = isNum(l3Actual) && l3Actual > l3VisualScaleGib;
    }

    // Continuous ambient alive micro-flow packets along active buses (proportional to current occupancy)
    const ambientPhase = (visualClockMs * 0.00055) % 1;
    if (bag.l1Smooth > 0.2) {
      const px = t1X + tankW * 0.5;
      const py = rootY + (tankY - rootY) * ambientPhase;
      ctx.beginPath();
      ctx.arc(px, py, 2.0, 0, Math.PI * 2);
      ctx.fillStyle = "rgba(255, 90, 54, 0.35)";
      ctx.fill();
    }

    // Draw real-event kinetic particles (Prefetch DMA, L3 Stall Reads, Evictions, Pruned Shed Sparks!)
    for (const pt of bag.particles) {
      if (pt.t < 0 || pt.t > 1) continue;
      let px = rootX;
      let py = rootY;
      let alpha = Math.sin(pt.t * Math.PI);

      if (pt.kind === "prefetch" || pt.kind === "l2_read") {
        // Flow right-to-left (L2 -> L1 along top PCIe pipe!)
        px = t2X - pt.t * pipeGap;
        py = pipeTopY + pt.jitter * 0.35;
      } else if (pt.kind === "evict_12") {
        // Flow left-to-right (L1 -> L2 along bottom pipe!)
        px = t1X + tankW + pt.t * pipeGap;
        py = pipeBotY + pt.jitter * 0.35;
      } else if (pt.kind === "l3_read") {
        // Heavy amber stall packets pulling L3 -> L2 -> L1 along top NVMe/PCIe bus!
        const totalSpan = t3X - (t1X + tankW);
        px = t3X - pt.t * totalSpan;
        py = pipeTopY - Math.sin(pt.t * Math.PI) * 14 + pt.jitter * 0.3;
      } else if (pt.kind === "evict_23") {
        // Flow L2 -> L3 along bottom pipe
        px = t2X + tankW + pt.t * pipeGap;
        py = pipeBotY + pt.jitter * 0.35;
      } else if (pt.kind === "l1_hit") {
        // Hot vermilion burst rising from L1 HBM up into Radix Tree
        px = t1X + tankW * 0.5 + (rootX - (t1X + tankW * 0.5)) * pt.t + pt.jitter;
        py = tankY - pt.t * (tankY - rootY - 24);
      } else if (pt.kind === "shed") {
        // Luminous emerald burst dissolving pruned dead branch leaves in mid-tree
        const cx = rootX + Math.cos(pt.angle) * (24 + pt.radius * pt.t * 2.2);
        const cy = rootY + treeH * 0.48 + Math.sin(pt.angle) * (16 + pt.radius * pt.t * 1.6);
        px = cx;
        py = cy;
        alpha = 1 - pt.t;
      }

      ctx.beginPath();
      ctx.arc(px, py, pt.size + 2.5, 0, Math.PI * 2);
      ctx.fillStyle = `${pt.color}33`;
      ctx.fill();

      ctx.beginPath();
      ctx.arc(px, py, pt.size, 0, Math.PI * 2);
      ctx.fillStyle = pt.color;
      ctx.globalAlpha = Math.max(0.15, Math.min(1, alpha));
      ctx.fill();
      ctx.globalAlpha = 1;
    }

    // Floating crisp telemetry callouts placed strictly in clear corner margins (ZERO overlap with Radix Root or leaf labels!)
    let rightStack = 0;
    let leftStack = 0;
    for (let i = 0; i < bag.callouts.length; i++) {
      const c = bag.callouts[i];
      const frac = c.age / c.ttl;
      const alpha = frac < 0.12 ? frac / 0.12 : Math.max(0, 1 - (frac - 0.6) / 0.4);
      if (alpha <= 0.02) continue;

      ctx.save();
      ctx.globalAlpha = alpha;
      ctx.font = "700 10px 'JetBrains Mono', 'SF Mono', Menlo, monospace";
      const tw = ctx.measureText(c.text).width + 14;
      let bx;
      let cy;
      if (c.slot === "l3") {
        bx = x + w - tw - 14;
        cy = tankY - 22;
      } else if (c.slot === "left") {
        bx = x + 14;
        cy = y + 60 + leftStack * 24;
        leftStack += 1;
      } else {
        bx = x + w - tw - 14;
        cy = y + 60 + rightStack * 24;
        rightStack += 1;
      }

      ctx.fillStyle = "rgba(11, 14, 20, 0.92)";
      ctx.fillRect(bx, cy - 12, tw, 18);
      ctx.strokeStyle = c.color;
      ctx.lineWidth = 1;
      ctx.strokeRect(bx + 0.5, cy - 11.5, tw - 1, 17);
      ctx.fillStyle = c.color;
      ctx.textAlign = "left";
      ctx.fillText(c.text, bx + 7, cy + 0.5);
      ctx.restore();
    }

    ctx.restore();
  }

  function renderRaceCanvas() {
    if (!replayData) return;
    const wrap = $("race-canvas-wrap");
    const canvas = $("race-canvas");
    if (!wrap || !canvas) return;

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const cssW = Math.max(320, wrap.clientWidth);
    const cssH = Math.max(360, wrap.clientHeight);
    if (canvas.width !== Math.round(cssW * dpr) || canvas.height !== Math.round(cssH * dpr)) {
      canvas.width = Math.round(cssW * dpr);
      canvas.height = Math.round(cssH * dpr);
    }

    const ctx = canvas.getContext("2d");
    ctx.save();
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, cssW, cssH);

    const snap = getRegimeSnap();
    const baseFrames = snap.timelines[state.baselinePolicy];
    const primFrames = snap.timelines[state.primaryPolicy];
    const idx = Math.min(state.frameIndex, primFrames.length - 1);
    const leftFrame = baseFrames[idx];
    const rightFrame = primFrames[idx];

    const stacked = cssW < 700;
    if (stacked) {
      const halfH = Math.floor((cssH - 6) / 2);
      drawChamber(ctx, 0, 0, cssW, halfH, state.baselinePolicy, leftFrame, fx.left, false);
      ctx.fillStyle = "#1E2738";
      ctx.fillRect(0, halfH, cssW, 6);
      drawChamber(ctx, 0, halfH + 6, cssW, cssH - halfH - 6, state.primaryPolicy, rightFrame, fx.right, true);
    } else {
      const spineW = 84;
      const chamberW = (cssW - spineW) / 2;
      drawChamber(ctx, 0, 0, chamberW, cssH, state.baselinePolicy, leftFrame, fx.left, false);
      drawChamber(ctx, chamberW + spineW, 0, chamberW, cssH, state.primaryPolicy, rightFrame, fx.right, true);

      // Center Head-to-Head Live Delta Spine
      const sx = chamberW;
      ctx.fillStyle = "#0B0E14";
      ctx.fillRect(sx, 0, spineW, cssH);
      ctx.strokeStyle = "#222C3E";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(sx + 0.5, 0);
      ctx.lineTo(sx + 0.5, cssH);
      ctx.moveTo(sx + spineW - 0.5, 0);
      ctx.lineTo(sx + spineW - 0.5, cssH);
      ctx.stroke();

      const midX = sx + spineW / 2;
      ctx.textAlign = "center";

      // Animated VS badge
      ctx.font = "700 10px 'JetBrains Mono', 'SF Mono', Menlo, monospace";
      ctx.fillStyle = "#6E7E95";
      ctx.fillText("LIVE RACE", midX, 24);
      ctx.fillStyle = "#EDF2F7";
      ctx.font = "700 13px 'JetBrains Mono', 'SF Mono', Menlo, monospace";
      ctx.fillText("VS", midX, 42);

      // Live P95 delta (unified missing running_p95_ms -> "--", zero "-0.0%" formatting!)
      const baseP95 = getFiniteRunningP95(leftFrame);
      const primP95 = getFiniteRunningP95(rightFrame);
      const p95DiffPct = baseP95 !== null && primP95 !== null ? ((primP95 - baseP95) / baseP95) * 100 : null;
      const p95DeltaText = p95DiffPct === null
        ? "--"
        : (Math.abs(p95DiffPct) < 0.05 ? "0.0%" : `${p95DiffPct > 0 ? "+" : ""}${p95DiffPct.toFixed(1)}%`);
      lastRenderStats.spineP95DeltaText = p95DeltaText;

      const drawSpineMetric = (cy, label, valText, color) => {
        ctx.font = "600 9px 'JetBrains Mono', 'SF Mono', Menlo, monospace";
        ctx.fillStyle = "#6E7E95";
        ctx.fillText(label, midX, cy - 14);
        ctx.font = "700 13px 'JetBrains Mono', 'SF Mono', Menlo, monospace";
        ctx.fillStyle = color;
        ctx.fillText(valText, midX, cy + 4);
        ctx.strokeStyle = "#1E2738";
        ctx.beginPath();
        ctx.moveTo(sx + 12, cy + 18);
        ctx.lineTo(sx + spineW - 12, cy + 18);
        ctx.stroke();
      };

      drawSpineMetric(
        130,
        "P95 DELTA",
        p95DeltaText,
        p95DiffPct === null ? "#94A3B8" : (p95DiffPct < -1 ? "#34D399" : p95DiffPct > 1 ? "#F59E0B" : "#94A3B8")
      );

      const l1GainPp = isNum(rightFrame?.running_l1_hit_rate) && isNum(leftFrame?.running_l1_hit_rate)
        ? (rightFrame.running_l1_hit_rate - leftFrame.running_l1_hit_rate) * 100
        : null;
      const l1GainText = l1GainPp === null
        ? "--"
        : (Math.abs(l1GainPp) < 0.05 ? "0.0pp" : `${l1GainPp > 0 ? "+" : ""}${l1GainPp.toFixed(1)}pp`);
      drawSpineMetric(
        215,
        "L1 GAIN",
        l1GainText,
        l1GainPp !== null && l1GainPp > 0.5 ? "#34D399" : "#94A3B8"
      );

      const l3Saved = isNum(leftFrame?.cumulative_l3_read_gib) && isNum(rightFrame?.cumulative_l3_read_gib)
        ? leftFrame.cumulative_l3_read_gib - rightFrame.cumulative_l3_read_gib
        : null;
      const l3SavedText = l3Saved === null
        ? "--"
        : (Math.abs(l3Saved) < 0.05 ? "0.0G" : `${l3Saved > 0 ? "-" : "+"}${Math.abs(l3Saved).toFixed(1)}G`);
      drawSpineMetric(
        300,
        "L3 SAVED",
        l3SavedText,
        l3Saved !== null && l3Saved > 0.1 ? "#34D399" : "#94A3B8"
      );

      const rightShed = isNum(rightFrame?.cumulative_shed_gib) ? rightFrame.cumulative_shed_gib : null;
      drawSpineMetric(
        385,
        "SHED",
        rightShed !== null ? `${rightShed.toFixed(1)}G` : "--",
        rightShed !== null && rightShed > 0.05 ? "#34D399" : "#64748B"
      );

      // Animated progress rail at bottom of spine
      const prog = primFrames.length > 1 ? idx / (primFrames.length - 1) : 0;
      ctx.fillStyle = "#151C29";
      ctx.fillRect(midX - 3, 422, 6, cssH - 442);
      ctx.fillStyle = "#FF5A36";
      ctx.fillRect(midX - 3, 422, 6, (cssH - 442) * prog);
    }

    ctx.restore();
  }

  /* --------------------------------------------------------------------------
   * LIVE 5-POLICY LEADERBOARD, BOOKMARKS & SCRUBBER PIPS
   * ------------------------------------------------------------------------ */
  function renderRaceBookmarksAndPips() {
    const snap = getRegimeSnap();
    const frames = snap.timelines[state.primaryPolicy];
    const n = frames.length;

    // Event pips along scrubber
    const pipsWrap = $("scrubber-pips");
    let pipHtml = "";
    frames.forEach((f, i) => {
      const leftPct = n > 1 ? ((i / (n - 1)) * 100).toFixed(2) : "0";
      if (f.shed_blocks > 0) {
        pipHtml += `<span class="pip-mark pip-prune" style="left:${leftPct}%"></span>`;
      } else if (f.prefetch_blocks > 0 && i % 2 === 0) {
        pipHtml += `<span class="pip-mark pip-prefetch" style="left:${leftPct}%"></span>`;
      } else if (f.event_type === "SUBAGENT_FANOUT") {
        pipHtml += `<span class="pip-mark pip-fanout" style="left:${leftPct}%"></span>`;
      }
    });
    pipsWrap.innerHTML = pipHtml;

    // Quick-jump causal event bookmarks
    const bmWrap = $("event-bookmarks");
    const firstPin = frames.findIndex((f) => f.l1_pinned_gib > 0.4);
    const firstShed = frames.findIndex((f) => f.shed_blocks > 0);
    const firstFanout = frames.findIndex((f) => f.event_type === "SUBAGENT_FANOUT");
    const baseFrames = snap.timelines[state.baselinePolicy];
    let peakStallIdx = Math.floor(n * 0.65);
    let maxStall = 0;
    baseFrames.forEach((f, i) => {
      if (f.l3_stall_ms > maxStall) {
        maxStall = f.l3_stall_ms;
        peakStallIdx = i;
      }
    });

    const buttons = [];
    if (firstPin > 0) buttons.push({ idx: firstPin, zh: "⛨ 软锁护盾", en: "⛨ Pin Shield" });
    if (firstShed > 0) buttons.push({ idx: firstShed, zh: "✂ 剪枝直收", en: "✂ Prune Shed" });
    if (firstFanout > 0) buttons.push({ idx: firstFanout, zh: "🌿 扇出主干", en: "🌿 Fanout Trunk" });
    buttons.push({ idx: peakStallIdx, zh: "⚠ L3 阻塞波峰", en: "⚠ Peak L3 Stall" });

    bmWrap.innerHTML = "";
    buttons.forEach((b) => {
      const el = document.createElement("button");
      el.type = "button";
      el.className = "btn-bookmark";
      el.textContent = state.lang === "zh" ? b.zh : b.en;
      el.addEventListener("click", () => {
        setFrameIndex(b.idx);
      });
      bmWrap.appendChild(el);
    });
  }

  function renderLiveRaceBars() {
    const snap = getRegimeSnap();
    const wrap = $("live-race-bars");
    if (!snap || !wrap) return;
    const idx = Math.min(state.frameIndex, Math.max(0, getFrameCount() - 1));

    // P1-02 FIX: Never fall back to end-of-run summary P95 (future leakage!) when running_p95_ms is null/missing.
    const rows = RACE_POLICIES.map((pol) => {
      const f = snap.timelines[pol] ? snap.timelines[pol][idx] : null;
      const p95 = getFiniteRunningP95(f);
      return {
        pol,
        p95,
        l1Pct: isNum(f?.running_l1_hit_rate) ? f.running_l1_hit_rate * 100 : null,
        l3Gib: isNum(f?.cumulative_l3_read_gib) ? f.cumulative_l3_read_gib : null,
      };
    });
    const finiteP95s = rows.map((r) => r.p95).filter(isNum);
    const maxP95 = finiteP95s.length > 0 ? Math.max(120, ...finiteP95s) : 120;

    if (wrap.children.length !== RACE_POLICIES.length) {
      wrap.innerHTML = RACE_POLICIES.map((pol) => {
        const st = POLICY_STYLE[pol] || { color: "#94A3B8" };
        return `
          <div class="race-lane" data-race-pol="${pol}" title="Click to set as left baseline comparator">
            <div class="lane-top">
              <span class="lane-name">${pol}</span>
              <span class="lane-p95">--</span>
            </div>
            <div class="lane-track">
              <div class="lane-fill" style="width:0.0%;background:${st.color};"></div>
            </div>
            <div class="lane-meta">
              <span class="lane-l1">L1 --</span>
              <span class="lane-l3">L3 --</span>
            </div>
          </div>
        `;
      }).join("");

      wrap.querySelectorAll(".race-lane").forEach((el) => {
        el.addEventListener("click", () => {
          const pol = el.getAttribute("data-race-pol");
          if (pol && pol !== state.primaryPolicy && isValidPolicyForRegime(pol)) {
            state.baselinePolicy = pol;
            $("baseline-policy-select").value = pol;
            resetFxLastFrames();
            renderDynamicFrame();
            renderHeroReadouts();
          }
        });
      });
    }

    rows.forEach((r, idxRow) => {
      const el = wrap.children[idxRow];
      if (!el) return;
      const widthPct = r.p95 !== null ? Math.max(8, Math.min(100, (r.p95 / maxP95) * 100)).toFixed(1) : "0.0";
      const p95Text = r.p95 !== null ? `${r.p95.toFixed(1)}\u00A0ms` : "--";
      const l1Text = r.l1Pct !== null ? `${r.l1Pct.toFixed(1)}%` : "--";
      const l3Text = r.l3Gib !== null ? `${r.l3Gib.toFixed(2)}G` : "--";
      const cls = r.pol === state.primaryPolicy ? "lane-pg" : r.pol === state.baselinePolicy ? "lane-base" : "";
      el.className = cls ? `race-lane ${cls}` : "race-lane";
      const p95El = el.querySelector(".lane-p95");
      const fillEl = el.querySelector(".lane-fill");
      const l1El = el.querySelector(".lane-l1");
      const l3El = el.querySelector(".lane-l3");
      if (p95El) p95El.textContent = p95Text;
      if (fillEl) fillEl.style.width = `${widthPct}%`;
      if (l1El) l1El.textContent = `L1 ${l1Text}`;
      if (l3El) l3El.textContent = `L3 ${l3Text}`;
    });
  }

  /* --------------------------------------------------------------------------
   * BAND 02: SYNCHRONIZED OSCILLOSCOPE + OPEN TELEMETRY RAIL
   * ------------------------------------------------------------------------ */
  function renderHeroReadouts() {
    const obs = getAblationRow(state.regime, state.primaryPolicy);
    const base = getAblationRow(state.regime, state.baselinePolicy);
    const pg = getAblationRow(state.regime, "PhaseGuard-KV");
    const radix = getAblationRow(state.regime, "RadixLRU");
    const s3 = getAblationRow(state.regime, "S3FIFO-Prefix");
    if (!obs || !base) return;

    $("kpi-p95-val").textContent = fmtMs(obs.ttft_p95_ms, 2);
    const p95Pct = isNum(base.ttft_p95_ms) && base.ttft_p95_ms > 0 && isNum(obs.ttft_p95_ms)
      ? ((obs.ttft_p95_ms - base.ttft_p95_ms) / base.ttft_p95_ms) * 100
      : null;
    const p95El = $("kpi-p95-delta");
    p95El.textContent = p95Pct !== null ? `${fmtSignedPct(p95Pct)} vs ${state.baselinePolicy}` : "--";
    p95El.className = `kpi-delta ${p95Pct !== null && p95Pct < -0.5 ? "delta-good" : p95Pct !== null && p95Pct > 0.5 ? "delta-warn" : "delta-neutral"}`;
    $("kpi-p95-sub").textContent = `${state.baselinePolicy}: ${fmtMs(base.ttft_p95_ms, 2, true)} · P50 ${fmtMs(obs.ttft_p50_ms, 2, true)} · P99 ${fmtMs(obs.ttft_p99_ms, 2, true)}`;

    $("kpi-l1-val").textContent = fmtPct(obs.l1_hit_rate);
    const l1DiffPp = isNum(obs.l1_hit_rate) && isNum(base.l1_hit_rate) ? (obs.l1_hit_rate - base.l1_hit_rate) * 100 : null;
    const l1El = $("kpi-l1-delta");
    l1El.textContent = l1DiffPp !== null ? `${l1DiffPp >= 0 ? "+" : ""}${l1DiffPp.toFixed(1)} pp` : "--";
    l1El.className = `kpi-delta ${l1DiffPp !== null && l1DiffPp > 0.5 ? "delta-good" : l1DiffPp !== null && l1DiffPp < -0.5 ? "delta-warn" : "delta-neutral"}`;
    $("kpi-l1-sub").textContent = `L2 ${fmtPct(obs.l2_hit_rate)} · L3 ${fmtPct(obs.l3_hit_rate)} · Recomp ${fmtPct(obs.recompute_rate)}`;

    $("kpi-l3-val").textContent = fmtGib(obs.l3_read_gib, 2);
    const l3Delta = isNum(base.l3_read_gib) && base.l3_read_gib > 0 && isNum(obs.l3_read_gib)
      ? ((obs.l3_read_gib - base.l3_read_gib) / base.l3_read_gib) * 100
      : null;
    const l3El = $("kpi-l3-delta");
    l3El.textContent = l3Delta !== null ? `${fmtSignedPct(l3Delta)} L3` : `Amp ${fmtNum(obs.l3_read_amplification, 3)}x`;
    l3El.className = `kpi-delta ${l3Delta !== null && l3Delta < -5 ? "delta-good" : l3Delta !== null && l3Delta > 5 ? "delta-warn" : "delta-neutral"}`;
    $("kpi-l3-sub").textContent = `Amp ${fmtNum(obs.l3_read_amplification, 3)}x · ${state.baselinePolicy}: ${fmtGib(base.l3_read_gib, 2)} (${fmtNum(base.l3_read_amplification, 3)}x)`;

    $("kpi-shed-val").textContent = fmtGib(obs.shed_gib, 3);
    $("kpi-pf-val").textContent = fmtGib(obs.prefetch_gib, 3);
    $("kpi-pf-waste-val").textContent = isNum(obs.prefetch_gib) && obs.prefetch_gib > 0
      ? `${fmtPct(obs.prefetch_waste_rate, 1)} (${fmtGib(obs.wasted_prefetch_gib, 2)})`
      : "0.0%";
    $("kpi-mean-val").textContent = fmtMs(obs.ttft_mean_ms, 2);

    $("regime-diagnosis").textContent = buildDiagnosis(state.regime, pg, radix, s3);
  }

  function renderTimelineSvg() {
    const snap = getRegimeSnap();
    const obsFrames = snap.timelines[state.primaryPolicy];
    const baseFrames = snap.timelines[state.baselinePolicy];
    const n = obsFrames.length;
    if (state.frameIndex >= n) state.frameIndex = n - 1;

    const scrubber = $("timeline-scrubber");
    scrubber.max = String(n - 1);
    scrubber.value = String(state.frameIndex);

    const svg = $("timeline-svg");
    const W = 840;
    const H = 318;
    const padL = 50;
    const padR = 54;
    const padT = 24;
    const padB = 34;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;

    const maxGiB = 16.0;
    // S1B-P1-03 FIX: Filter finite values before Math.max() and skip non-finite points cleanly without emitting NaN!
    const finiteL3Vals = [
      ...obsFrames.map((f) => f?.cumulative_l3_read_gib),
      ...baseFrames.map((f) => f?.cumulative_l3_read_gib),
    ].filter(isNum);
    const maxL3 = Math.max(1.0, ...finiteL3Vals);
    const l3AxisMax = Math.ceil(maxL3 * 1.12 * 2) / 2;

    const xOf = (i) => padL + (n <= 1 ? 0 : (i / (n - 1)) * plotW);
    const yMem = (g) => padT + plotH - (Math.min(maxGiB, Math.max(0, g)) / maxGiB) * plotH;
    const yL3 = (g) => padT + plotH - (Math.min(l3AxisMax, Math.max(0, g)) / l3AxisMax) * plotH;

    const pathLine = (frames, getRaw, yScale) => {
      const cmds = [];
      let penDown = false;
      frames.forEach((f, i) => {
        const v = getRaw(f);
        if (!isNum(v)) {
          penDown = false;
          return;
        }
        cmds.push(`${penDown ? "L" : "M"}${xOf(i).toFixed(1)},${yScale(v).toFixed(1)}`);
        penDown = true;
      });
      return cmds.join(" ");
    };
    const areaPath = (frames, getRaw, yScale) => {
      const baseY = (padT + plotH).toFixed(1);
      const segments = [];
      let seg = [];
      const flushSeg = () => {
        if (seg.length === 0) return;
        const firstX = seg[0].x.toFixed(1);
        const lastX = seg[seg.length - 1].x.toFixed(1);
        const topPath = seg.map((p, k) => `${k === 0 ? "M" : "L"}${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(" ");
        segments.push(`${topPath} L${lastX},${baseY} L${firstX},${baseY} Z`);
        seg = [];
      };
      frames.forEach((f, i) => {
        const v = getRaw(f);
        if (!isNum(v)) {
          flushSeg();
          return;
        }
        seg.push({ x: xOf(i), y: yScale(v) });
      });
      flushSeg();
      return segments.join(" ");
    };

    let gridHtml = "";
    [0, 4, 8, 12, 16].forEach((g) => {
      const y = yMem(g).toFixed(1);
      gridHtml += `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="${g === 8 ? "#FF5A36" : "#1E2738"}" stroke-width="${g === 8 ? "1" : "0.75"}" ${g === 8 ? 'stroke-dasharray="3 3" opacity="0.65"' : ""}/>`;
      gridHtml += `<text x="${padL - 8}" y="${Number(y) + 3.5}" text-anchor="end" font-family="SF Mono, Menlo, monospace" font-size="10" fill="#7D8DA6">${g}G</text>`;
    });

    [0, 0.25, 0.5, 0.75, 1.0].forEach((frac) => {
      const val = l3AxisMax * frac;
      const y = yL3(val).toFixed(1);
      gridHtml += `<text x="${W - padR + 8}" y="${Number(y) + 3.5}" text-anchor="start" font-family="SF Mono, Menlo, monospace" font-size="10" fill="#F59E0B">${val.toFixed(1)}G</text>`;
    });

    const yPinCap = yMem(4.0).toFixed(1);
    gridHtml += `<line x1="${padL}" y1="${yPinCap}" x2="${W - padR}" y2="${yPinCap}" stroke="#10B981" stroke-width="0.9" stroke-dasharray="2 3" opacity="0.55"/>`;

    const maxTs = obsFrames[n - 1].timestamp_ms;
    [0, 0.25, 0.5, 0.75, 1.0].forEach((frac) => {
      const idx = Math.round(frac * (n - 1));
      const x = xOf(idx).toFixed(1);
      const tSec = (obsFrames[idx].timestamp_ms / 1000).toFixed(1);
      gridHtml += `<line x1="${x}" y1="${padT + plotH}" x2="${x}" y2="${padT + plotH + 4}" stroke="#6E7E95" stroke-width="1"/>`;
      gridHtml += `<text x="${x}" y="${padT + plotH + 16}" text-anchor="middle" font-family="SF Mono, Menlo, monospace" font-size="10" fill="#7D8DA6">${tSec}s</text>`;
    });

    let eventMarkers = "";
    obsFrames.forEach((f, i) => {
      if (f.shed_blocks > 0) {
        eventMarkers += `<circle cx="${xOf(i).toFixed(1)}" cy="${padT + 4}" r="2.7" fill="#10B981" opacity="0.92"/>`;
      } else if (f.event_type === "SUBAGENT_FANOUT") {
        eventMarkers += `<rect x="${(xOf(i) - 2).toFixed(1)}" y="${padT + 2}" width="4" height="4" fill="#F59E0B" opacity="0.9"/>`;
      }
    });

    const cur = obsFrames[state.frameIndex];
    const curBase = baseFrames[state.frameIndex];
    const cx = xOf(state.frameIndex).toFixed(1);

    svg.innerHTML = `
      <defs>
        <pattern id="pinHatchDark" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
          <line x1="0" y1="0" x2="0" y2="6" stroke="#10B981" stroke-width="2" opacity="0.45" />
        </pattern>
      </defs>
      <rect x="${padL}" y="${padT}" width="${plotW}" height="${plotH}" fill="#0C1018" />
      ${gridHtml}
      <text x="${padL + 4}" y="14" font-family="SF Mono, Menlo, monospace" font-size="9.5" fill="#7D8DA6">HBM / DRAM (GiB)</text>
      <text x="${W - padR - 4}" y="14" text-anchor="end" font-family="SF Mono, Menlo, monospace" font-size="9.5" fill="#F59E0B">CUM. L3 READ (GiB)</text>
      <path d="${areaPath(obsFrames, (f) => f?.l2_used_gib, yMem)}" fill="rgba(56, 189, 248, 0.10)" />
      <path d="${pathLine(obsFrames, (f) => f?.l2_used_gib, yMem)}" fill="none" stroke="#38BDF8" stroke-width="1.6" />
      <path d="${areaPath(obsFrames, (f) => f?.l1_used_gib, yMem)}" fill="rgba(255, 90, 54, 0.14)" />
      <path d="${areaPath(obsFrames, (f) => f?.l1_pinned_gib, yMem)}" fill="url(#pinHatchDark)" />
      <path d="${pathLine(obsFrames, (f) => f?.l1_used_gib, yMem)}" fill="none" stroke="#FF5A36" stroke-width="2.1" />
      <path d="${pathLine(baseFrames, (f) => f?.cumulative_l3_read_gib, yL3)}" fill="none" stroke="#F59E0B" stroke-width="1.8" stroke-dasharray="5 4" opacity="0.88" />
      <path d="${pathLine(obsFrames, (f) => f?.cumulative_l3_read_gib, yL3)}" fill="none" stroke="#F59E0B" stroke-width="2.4" />
      ${eventMarkers}
      <line x1="${cx}" y1="${padT}" x2="${cx}" y2="${padT + plotH}" stroke="#EDF2F7" stroke-width="1.3" opacity="0.85" />
      ${isNum(cur?.l1_used_gib) ? `<circle cx="${cx}" cy="${yMem(cur.l1_used_gib).toFixed(1)}" r="4" fill="#FF5A36" stroke="#0C1018" stroke-width="1.5" />` : ""}
      ${isNum(cur?.l2_used_gib) ? `<circle cx="${cx}" cy="${yMem(cur.l2_used_gib).toFixed(1)}" r="3.5" fill="#38BDF8" stroke="#0C1018" stroke-width="1.5" />` : ""}
      ${isNum(cur?.cumulative_l3_read_gib) ? `<circle cx="${cx}" cy="${yL3(cur.cumulative_l3_read_gib).toFixed(1)}" r="4" fill="#F59E0B" stroke="#0C1018" stroke-width="1.5" />` : ""}
      ${isNum(curBase?.cumulative_l3_read_gib) ? `<circle cx="${cx}" cy="${yL3(curBase.cumulative_l3_read_gib).toFixed(1)}" r="3" fill="#0C1018" stroke="#F59E0B" stroke-width="1.8" />` : ""}
      <line x1="${padL}" y1="${padT + plotH}" x2="${W - padR}" y2="${padT + plotH}" stroke="#2B364B" stroke-width="1.1" />
      <text x="${W / 2}" y="${H - 4}" text-anchor="middle" font-family="SF Mono, Menlo, monospace" font-size="9.5" fill="#6E7E95">EVENT-INDEXED TIMELINE (0.0s — ${(maxTs / 1000).toFixed(1)}s · ${snap.total_events} TOTAL EVENTS)</text>
    `;

    // Update top header & step inspector
    $("replay-clock").textContent = `t = ${fmtNum(cur.timestamp_ms, 1)} ms · ${state.frameIndex + 1} / ${n}`;
    const badge = $("evt-badge");
    badge.textContent = cur.event_type || "--";
    badge.className = "event-pill";
    if (cur.event_type === "BRANCH_PRUNED") badge.classList.add("tag-prune");
    else if (cur.event_type === "PREFETCH_HINT") badge.classList.add("tag-prefetch");
    else if (cur.event_type === "TOOL_CALL_EMIT") badge.classList.add("tag-tool");
    else if (cur.event_type === "SUBAGENT_FANOUT") badge.classList.add("tag-fanout");

    $("evt-session").textContent = `${cur.session_id || "--"} · ${cur.branch_id || "--"}`;

    if (cur.event_type === "LLM_STEP") {
      $("evt-ttft").textContent = `TTFT ${fmtMs(cur.ttft_ms, 2)} (${state.baselinePolicy} ${fmtMs(curBase.ttft_ms, 2)})`;
    } else if (numOr(cur.shed_blocks, 0) > 0) {
      $("evt-ttft").textContent = `SHED ${cur.shed_blocks} blk (${fmtGib((cur.shed_blocks * 4) / 1024, 2)})`;
    } else if (numOr(cur.prefetch_blocks, 0) > 0) {
      $("evt-ttft").textContent = `DMA PREFETCH ${cur.prefetch_blocks} blk L2→L1`;
    } else {
      $("evt-ttft").textContent = `L3 Cum: ${fmtNum(cur.cumulative_l3_read_gib, 2)} vs ${fmtGib(curBase.cumulative_l3_read_gib, 2)}`;
    }

    const l1b = numOr(cur.l1_hit_blocks, 0);
    const l2b = numOr(cur.l2_hit_blocks, 0);
    const l3b = numOr(cur.l3_hit_blocks, 0);
    const rb = numOr(cur.recompute_blocks, 0);
    const totBlk = l1b + l2b + l3b + rb;
    $("bar-step-text").textContent = totBlk > 0
      ? `L1:${l1b} L2:${l2b} L3:${l3b} Recomp:${rb}`
      : `Control · L3 ${fmtGib(cur.cumulative_l3_read_gib, 2, false, true)}`;
    const pct = (v) => (totBlk > 0 ? `${((v / totBlk) * 100).toFixed(1)}%` : "0%");
    $("seg-l1").style.width = pct(l1b);
    $("seg-l2").style.width = pct(l2b);
    $("seg-l3").style.width = pct(l3b);
    $("seg-recomp").style.width = pct(rb);
  }

  /* --------------------------------------------------------------------------
   * BAND 03: PARETO FRONTIER & L1 CAPACITY SCALING (Clean Nice-Number Axis Ticks)
   * ------------------------------------------------------------------------ */
  function computeNiceTicks(rawMin, rawMax, targetSteps = 4, forceZeroMin = true) {
    const lo = forceZeroMin ? 0 : Math.max(0, rawMin);
    const hi = Math.max(lo + 1, rawMax);
    const rawStep = (hi - lo) / Math.max(1, targetSteps);
    const mag = Math.pow(10, Math.floor(Math.log10(rawStep)));
    const norm = rawStep / mag;
    let niceMult = 1;
    if (norm <= 1.0) niceMult = 1;
    else if (norm <= 2.0) niceMult = 2;
    else if (norm <= 2.5) niceMult = 2.5;
    else if (norm <= 5.0) niceMult = 5;
    else niceMult = 10;
    const step = niceMult * mag;
    const niceMin = forceZeroMin ? 0 : Math.floor(lo / step) * step;
    const niceMax = Math.ceil(hi / step) * step;
    const ticks = [];
    for (let v = niceMin; v <= niceMax + step * 1e-6; v += step) {
      ticks.push(Math.round(v * 1000) / 1000);
    }
    return { min: niceMin, max: niceMax, ticks };
  }

  function renderParetoSvg() {
    const rows = (Array.isArray(benchmarkData?.ablation_30run) ? benchmarkData.ablation_30run : []).filter(
      (r) => r.regime === state.regime && isNum(r.l3_read_amplification) && isNum(r.ttft_p95_ms)
    );
    $("pareto-regime-tag").textContent = `${REGIME_LABELS[state.regime]?.[state.lang] || state.regime} · L1 = 8 GiB`;

    const svg = $("pareto-svg");
    if (!rows.length) {
      svg.innerHTML = "";
      return;
    }
    const W = 680;
    const H = 336;
    const padL = 62;
    const padR = 26;
    const padT = 24;
    const padB = 46;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;

    const maxX = Math.max(0.1, ...rows.map((r) => r.l3_read_amplification)) * 1.18;
    const rawMaxY = Math.max(...rows.map((r) => r.ttft_p95_ms)) * 1.10;
    const yScale = computeNiceTicks(0, rawMaxY, 4, true);
    const minY = yScale.min;
    const maxY = yScale.max;
    const ySpan = Math.max(20, maxY - minY);

    const xOf = (amp) => padL + (amp / maxX) * plotW;
    const yOf = (ms) => padT + plotH - ((ms - minY) / ySpan) * plotH;

    const sortedByX = [...rows].sort((a, b) => a.l3_read_amplification - b.l3_read_amplification || a.ttft_p95_ms - b.ttft_p95_ms);
    const frontier = [];
    let bestY = Infinity;
    for (const r of sortedByX) {
      if (r.ttft_p95_ms <= bestY + 1e-6) {
        frontier.push(r);
        bestY = Math.min(bestY, r.ttft_p95_ms);
      }
    }

    let grid = "";
    for (const valY of yScale.ticks) {
      const y = yOf(valY).toFixed(1);
      grid += `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="#1E2738" stroke-width="0.85"/>`;
      grid += `<text x="${padL - 9}" y="${Number(y) + 4}" text-anchor="end" font-family="SF Mono, Menlo, monospace" font-size="10.5" fill="#7D8DA6">${Math.round(valY)}</text>`;
    }
    for (let i = 0; i <= 4; i++) {
      const valX = (maxX * i) / 4;
      const x = xOf(valX).toFixed(1);
      grid += `<line x1="${x}" y1="${padT}" x2="${x}" y2="${padT + plotH}" stroke="#1E2738" stroke-width="0.85"/>`;
      grid += `<text x="${x}" y="${padT + plotH + 18}" text-anchor="middle" font-family="SF Mono, Menlo, monospace" font-size="10.5" fill="#7D8DA6">${valX.toFixed(2)}x</text>`;
    }

    const optLabel = state.lang === "zh" ? "↙ 左下为帕累托最优（更低 P95 · 更低 L3 放大）" : "↙ LOWER-LEFT IS PARETO OPTIMAL";
    grid += `<text x="${padL + 8}" y="${padT + 14}" font-family="SF Mono, Menlo, monospace" font-size="9.5" font-weight="600" fill="#34D399">${optLabel}</text>`;

    let frontierPath = "";
    if (frontier.length >= 2) {
      const d = frontier.map((r, i) => `${i === 0 ? "M" : "L"}${xOf(r.l3_read_amplification).toFixed(1)},${yOf(r.ttft_p95_ms).toFixed(1)}`).join(" ");
      frontierPath = `<path d="${d}" fill="none" stroke="#10B981" stroke-width="1.6" stroke-dasharray="4 3" opacity="0.85" />`;
    }

    const orderedRows = [...rows].sort((a, b) => yOf(a.ttft_p95_ms) - yOf(b.ttft_p95_ms) || xOf(a.l3_read_amplification) - xOf(b.l3_read_amplification));
    const dotCoords = orderedRows.map((r) => ({ policy: r.policy, cx: xOf(r.l3_read_amplification), cy: yOf(r.ttft_p95_ms) }));
    const placedBoxes = [
      // Reserve top-left Pareto-optimal banner region so labels never overlap it
      { x0: padL + 2, x1: padL + 275, y0: padT + 2, y1: padT + 22 },
    ];
    const pointsHtml = orderedRows
      .map((r, idx) => {
        const st = POLICY_STYLE[r.policy] || { color: "#EDF2F7", radius: 5 };
        const cx = dotCoords[idx].cx;
        const cy = dotCoords[idx].cy;
        const anchorEnd = cx > W - padR - 145;
        const textW = r.policy.length * 7.2 + 12;
        const s = anchorEnd ? -1 : 1;
        const candidates = [
          { dx: s * 16, dy: 4 },
          { dx: s * 16, dy: -18 },
          { dx: s * 16, dy: 22 },
          { dx: -s * 18, dy: 4 },
          { dx: -s * 18, dy: -18 },
          { dx: -s * 18, dy: 22 },
          { dx: s * 16, dy: -36 },
          { dx: s * 16, dy: 40 },
          { dx: s * 42, dy: -28 },
          { dx: s * 42, dy: 30 },
          { dx: -s * 18, dy: -36 },
          { dx: -s * 18, dy: 40 },
          { dx: s * 16, dy: -56 },
          { dx: s * 16, dy: 58 },
          { dx: s * 76, dy: -18 },
          { dx: s * 76, dy: 22 },
          { dx: s * 76, dy: -42 },
          { dx: s * 76, dy: 44 },
          { dx: s * 110, dy: -8 },
          { dx: s * 110, dy: 16 },
          { dx: s * 110, dy: -32 },
          { dx: s * 110, dy: 38 },
        ];

        let chosen = null;
        let fallbackNoBoxClash = null;
        for (const cand of candidates) {
          const end = cand.dx < 0;
          const lx = cx + cand.dx;
          const ly = Math.max(padT + 14, Math.min(padT + plotH - 6, cy + cand.dy));
          const x0 = end ? lx - textW : lx;
          const x1 = end ? lx : lx + textW;
          if (x0 < padL + 4 || x1 > W - padR - 4) continue;
          const y0 = ly - 12;
          const y1 = ly + 4;
          const clashesBox = placedBoxes.some((b) => !(x1 < b.x0 - 6 || x0 > b.x1 + 6 || y1 < b.y0 - 4 || y0 > b.y1 + 4));
          const clashesDot = dotCoords.some((d) => d.cx >= x0 - 9 && d.cx <= x1 + 9 && d.cy >= y0 - 9 && d.cy <= y1 + 9);
          if (!clashesBox && !clashesDot) {
            chosen = { lx, ly, end };
            break;
          }
          if (!clashesBox && !fallbackNoBoxClash) {
            fallbackNoBoxClash = { lx, ly, end };
          }
        }
        if (!chosen) {
          chosen = fallbackNoBoxClash || { lx: cx + candidates[0].dx, ly: Math.max(padT + 14, Math.min(padT + plotH - 6, cy + candidates[0].dy)), end: anchorEnd };
        }
        const bx0 = chosen.end ? chosen.lx - textW : chosen.lx;
        const bx1 = chosen.end ? chosen.lx : chosen.lx + textW;
        placedBoxes.push({ x0: bx0, x1: bx1, y0: chosen.ly - 12, y1: chosen.ly + 4 });

        const isPG = r.policy === "PhaseGuard-KV";
        const isSelected = state.selectedParetoPolicy === r.policy;
        const dist = Math.hypot(chosen.lx - cx, chosen.ly - 4 - cy);
        const leader = dist > 18
          ? `<line x1="${cx.toFixed(1)}" y1="${cy.toFixed(1)}" x2="${(chosen.end ? chosen.lx + 3 : chosen.lx - 3).toFixed(1)}" y2="${(chosen.ly - 3).toFixed(1)}" stroke="${st.color}" stroke-width="0.9" opacity="0.65"/>`
          : "";

        return `
          <g class="pareto-pt" data-policy="${r.policy}" tabindex="0" role="button" aria-label="${r.policy}: TTFT P95 ${r.ttft_p95_ms.toFixed(2)} ms, L3 Amp ${r.l3_read_amplification.toFixed(3)}x" style="cursor:pointer;">
            ${leader}
            ${isPG || isSelected ? `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${st.radius + 6}" fill="${st.color}" opacity="0.22" />` : ""}
            <circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${st.radius}" fill="${st.color}" stroke="#0C1018" stroke-width="1.8" />
            <text x="${chosen.lx.toFixed(1)}" y="${chosen.ly.toFixed(1)}" text-anchor="${chosen.end ? "end" : "start"}" font-family="SF Mono, Menlo, monospace" font-size="${isPG ? "11.5" : "10.5"}" font-weight="${isPG ? "700" : "500"}" fill="${isPG ? "#FF7A5C" : "#EDF2F7"}">${r.policy}</text>
          </g>
        `;
      })
      .join("");

    svg.innerHTML = `
      <rect x="${padL}" y="${padT}" width="${plotW}" height="${plotH}" fill="#0C1018" />
      ${grid}
      ${frontierPath}
      <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${padT + plotH}" stroke="#2B364B" stroke-width="1.2" />
      <line x1="${padL}" y1="${padT + plotH}" x2="${W - padR}" y2="${padT + plotH}" stroke="#2B364B" stroke-width="1.2" />
      <text x="${W / 2}" y="${H - 8}" text-anchor="middle" font-family="SF Mono, Menlo, monospace" font-size="10" font-weight="600" fill="#7D8DA6">L3 READ AMPLIFICATION (l3_read_bytes / total_unique_prompt_kv_bytes)</text>
      <text transform="translate(16, ${padT + plotH / 2}) rotate(-90)" text-anchor="middle" font-family="SF Mono, Menlo, monospace" font-size="10" font-weight="600" fill="#7D8DA6">TTFT P95 (ms)</text>
      ${pointsHtml}
    `;

    const readout = $("pareto-hover-readout");
    const showPolicy = (pol) => {
      const r = getAblationRow(state.regime, pol);
      if (!r) return;
      readout.textContent = `${r.policy} · TTFT P95 ${fmtMs(r.ttft_p95_ms, 2)} (Mean ${fmtMs(r.ttft_mean_ms, 2)}) · L1 Hit ${fmtPct(r.l1_hit_rate)} · L3 Read ${fmtGib(r.l3_read_gib, 3)} (${fmtNum(r.l3_read_amplification, 3)}x) · Shed ${fmtGib(r.shed_gib, 2)} · Prefetch ${fmtGib(r.prefetch_gib, 2)}`;
    };
    if (state.selectedParetoPolicy) showPolicy(state.selectedParetoPolicy);
    else readout.textContent = I18N[state.lang].pareto_hint;

    svg.querySelectorAll(".pareto-pt").forEach((g) => {
      const pol = g.getAttribute("data-policy");
      g.addEventListener("mouseenter", () => showPolicy(pol));
      g.addEventListener("focus", () => showPolicy(pol));
      g.addEventListener("click", () => {
        state.selectedParetoPolicy = pol;
        renderParetoSvg();
      });
    });
  }

  function renderSweepSection() {
    const rows = benchmarkData.capacity_sweep_24run;
    const capacities = benchmarkData.metadata.sweep_l1_gib;
    const keyPolicies = ["PhaseGuard-KV", "S3FIFO-Prefix", "RadixLRU", "LFU", "LRU", "FIFO"];
    const metric = state.sweepMetric;

    const svg = $("sweep-svg");
    const W = 490;
    const H = 232;
    const padL = 48;
    const padR = 114;
    const padT = 16;
    const padB = 34;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;

    const getVal = (r) => {
      if (!r) return null;
      const v = metric === "l1_hit_rate" ? (isNum(r.l1_hit_rate) ? r.l1_hit_rate * 100 : null) : r[metric];
      return isNum(v) ? v : null;
    };
    const allVals = rows.map(getVal).filter(isNum);
    if (!allVals.length || !capacities.length) {
      svg.innerHTML = "";
      return;
    }
    const yScale = computeNiceTicks(0, Math.max(...allVals) * 1.06, 5, true);
    const minV = yScale.min;
    const maxV = yScale.max;
    const span = Math.max(1, maxV - minV);

    const xOf = (idx) => padL + (idx / (capacities.length - 1)) * plotW;
    const yOf = (val) => padT + plotH - ((val - minV) / span) * plotH;

    let grid = "";
    const unit = metric === "l1_hit_rate" ? "%" : metric === "l3_read_gib" ? "G" : "";
    for (const v of yScale.ticks) {
      const y = yOf(v).toFixed(1);
      grid += `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="#1E2738" stroke-width="0.8"/>`;
      grid += `<text x="${padL - 8}" y="${Number(y) + 3.5}" text-anchor="end" font-family="SF Mono, Menlo, monospace" font-size="10" fill="#7D8DA6">${Math.round(v)}${unit}</text>`;
    }

    capacities.forEach((cap, i) => {
      const x = xOf(i).toFixed(1);
      const isSelected = cap === state.sweepL1Gib;
      grid += `<line x1="${x}" y1="${padT}" x2="${x}" y2="${padT + plotH}" stroke="${isSelected ? "#FF5A36" : "#1E2738"}" stroke-width="${isSelected ? "1.3" : "0.75"}" ${isSelected ? 'stroke-dasharray="3 2"' : ""}/>`;
      grid += `<text x="${x}" y="${padT + plotH + 17}" text-anchor="middle" font-family="SF Mono, Menlo, monospace" font-size="10.5" font-weight="${isSelected ? "700" : "500"}" fill="${isSelected ? "#FF7A5C" : "#94A3B8"}">${cap} GiB</text>`;
    });

    let seriesHtml = "";
    const labelItems = [];
    keyPolicies.forEach((pol) => {
      const st = POLICY_STYLE[pol];
      const pts = capacities.map((cap, idx) => {
        const r = rows.find((x) => x.l1_gib === cap && x.policy === pol);
        return { x: xOf(idx), y: yOf(getVal(r)), v: getVal(r) };
      });
      const d = pts.map((p, i) => `${i === 0 ? "M" : "L"}${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(" ");
      const isPG = pol === "PhaseGuard-KV";
      seriesHtml += `<path d="${d}" fill="none" stroke="${st.color}" stroke-width="${isPG ? "2.5" : "1.6"}" ${st.dash ? `stroke-dasharray="${st.dash}"` : ""}/>`;
      pts.forEach((p) => {
        seriesHtml += `<circle cx="${p.x.toFixed(1)}" cy="${p.y.toFixed(1)}" r="${isPG ? "3.8" : "2.8"}" fill="${st.color}" stroke="#0B0E14" stroke-width="1.2"/>`;
      });
      labelItems.push({ pol, st, isPG, endX: pts[pts.length - 1].x, endY: pts[pts.length - 1].y, y: pts[pts.length - 1].y });
    });

    labelItems.sort((a, b) => a.endY - b.endY);
    const minGap = 18;
    const minYBound = padT + 10;
    const maxYBound = padT + plotH - 4;
    for (let i = 1; i < labelItems.length; i++) {
      if (labelItems[i].y < labelItems[i - 1].y + minGap) labelItems[i].y = labelItems[i - 1].y + minGap;
    }
    if (labelItems.length && labelItems[labelItems.length - 1].y > maxYBound) {
      labelItems[labelItems.length - 1].y = maxYBound;
      for (let i = labelItems.length - 2; i >= 0; i--) {
        if (labelItems[i].y > labelItems[i + 1].y - minGap) labelItems[i].y = labelItems[i + 1].y - minGap;
      }
    }
    for (const item of labelItems) {
      item.y = Math.max(minYBound, Math.min(maxYBound, item.y));
      const lx = W - padR + 14;
      seriesHtml += `<line x1="${(item.endX + 4).toFixed(1)}" y1="${item.endY.toFixed(1)}" x2="${(lx - 3).toFixed(1)}" y2="${(item.y - 3).toFixed(1)}" stroke="${item.st.color}" stroke-width="0.85" opacity="0.65"/>`;
      seriesHtml += `<text x="${lx}" y="${item.y.toFixed(1)}" font-family="SF Mono, Menlo, monospace" font-size="10" font-weight="${item.isPG ? "700" : "500"}" fill="${item.st.color}">${item.pol}</text>`;
    }

    svg.innerHTML = `
      ${grid}
      <line x1="${padL}" y1="${padT + plotH}" x2="${W - padR}" y2="${padT + plotH}" stroke="#2B364B" stroke-width="1"/>
      ${seriesHtml}
    `;

    const budgetRows = rows.filter((r) => r.l1_gib === state.sweepL1Gib);
    $("sweep-readout-table").innerHTML = `
      <table>
        <thead>
          <tr>
            <th>Policy @ ${state.sweepL1Gib} GiB</th>
            <th>L1 Hit</th>
            <th>TTFT P95</th>
            <th>L3 Read</th>
          </tr>
        </thead>
        <tbody>
          ${budgetRows
            .map(
              (r) => `
            <tr class="${r.policy === "PhaseGuard-KV" ? "row-highlight" : ""}">
              <td>${r.policy}</td>
              <td>${fmtPct(r.l1_hit_rate)}</td>
              <td>${fmtMs(r.ttft_p95_ms, 2, true)}</td>
              <td>${fmtGib(r.l3_read_gib, 2, true)}</td>
            </tr>`
            )
            .join("")}
        </tbody>
      </table>
    `;
  }

  /* --------------------------------------------------------------------------
   * BAND 04: MOONCAKE OPEN COMPAT + ABLATION LEDGER + ZERO-SHARING SANITY
   * ------------------------------------------------------------------------ */
  function renderMooncakeCompat() {
    const grid = $("mooncake-compat-grid");
    const rows = Array.isArray(benchmarkData?.mooncake_open_compat_5run) ? benchmarkData.mooncake_open_compat_5run : [];
    if (!rows.length) {
      grid.innerHTML = "";
      return;
    }
    grid.innerHTML = rows
      .map(
        (r) => `
      <div class="mc-cell ${r.policy === "PhaseGuard-KV" ? "mc-pg" : ""}">
        <span class="mc-pol">${r.policy}</span>
        <span class="mc-val">${fmtMs(r.ttft_p95_ms, 1)}</span>
        <div class="mc-sub-stack">
          <span class="mc-sub">L1 ${fmtPct(r.l1_hit_rate, 1)}</span>
          <span class="mc-sub">L3 ${fmtGib(r.l3_read_gib, 1, false, true)}</span>
        </div>
      </div>`
      )
      .join("");
  }

  function renderTables() {
    const srcRows = Array.isArray(benchmarkData?.ablation_30run) ? benchmarkData.ablation_30run : [];
    let rows = [...srcRows];
    if (state.tableRegimeFilter !== "ALL") {
      rows = rows.filter((r) => r.regime === state.tableRegimeFilter);
    }
    if (state.tableSort === "ttft_p95_ms") rows.sort((a, b) => numOr(a.ttft_p95_ms, Infinity) - numOr(b.ttft_p95_ms, Infinity));
    else if (state.tableSort === "l1_hit_rate") rows.sort((a, b) => numOr(b.l1_hit_rate, -Infinity) - numOr(a.l1_hit_rate, -Infinity));
    else if (state.tableSort === "l3_read_gib") rows.sort((a, b) => numOr(a.l3_read_gib, Infinity) - numOr(b.l3_read_gib, Infinity));

    $("ablation-tbody").innerHTML = rows
      .map(
        (r) => `
      <tr class="${r.policy === "PhaseGuard-KV" ? "row-pg" : ""}">
        <td>${REGIME_LABELS[r.regime]?.[state.lang] || r.regime}</td>
        <td class="col-policy">${r.policy}</td>
        <td class="num">${fmtPct(r.l1_hit_rate)}</td>
        <td class="num">${fmtPct(r.l2_hit_rate)}</td>
        <td class="num">${fmtPct(r.l3_hit_rate)}</td>
        <td class="num">${fmtPct(r.recompute_rate)}</td>
        <td class="num">${fmtMs(r.ttft_mean_ms, 2, true)}</td>
        <td class="num">${fmtMs(r.ttft_p95_ms, 2, true)}</td>
        <td class="num">${fmtGib(r.l3_read_gib, 3, true)}</td>
        <td class="num">${isNum(r.l3_read_amplification) ? `${r.l3_read_amplification.toFixed(3)}x` : "--"}</td>
        <td class="num">${fmtGib(r.shed_gib, 3, true)}</td>
        <td class="num">${fmtGib(r.prefetch_gib, 3, true)}</td>
      </tr>`
      )
      .join("");

    // Render 3P Paired Hooks-Off Causal Attribution Table + PhaseGuard-KV Hooks-On Ref
    const pairedTbody = $("paired-tbody");
    if (pairedTbody) {
      const pairedRows = Array.isArray(benchmarkData?.paired_hooks_off_ablation)
        ? benchmarkData.paired_hooks_off_ablation
        : [];
      const pgOn = getAblationRow("mixed_production_diurnal", "PhaseGuard-KV");
      const pgOff = pairedRows.find((r) => r.policy === "PhaseGuard-KV");
      const refOffP95 = isNum(pgOff?.ttft_p95_ms) ? pgOff.ttft_p95_ms : null;

      const combinedPaired = [
        ...pairedRows.map((r) => ({ ...r, _hooksOn: false })),
        ...(pgOn ? [{ ...pgOn, _hooksOn: true }] : []),
      ];
      pairedTbody.innerHTML = combinedPaired
        .map((r) => {
          const hooksTag = r._hooksOn
            ? (state.lang === "zh" ? "开启 (Hooks-On 参照)" : "ON (Hooks-On Ref)")
            : (state.lang === "zh" ? "关闭 (Hooks-Off · 3P)" : "OFF (Hooks-Off · 3P)");
          let deltaStr = "0.00%";
          if (refOffP95 !== null && isNum(r.ttft_p95_ms) && refOffP95 > 0) {
            const pctVal = ((r.ttft_p95_ms - refOffP95) / refOffP95) * 100;
            deltaStr = Math.abs(pctVal) < 0.005 ? "0.00%" : `${pctVal > 0 ? "+" : ""}${pctVal.toFixed(2)}%`;
          } else {
            deltaStr = "--";
          }
          return `
        <tr class="${r._hooksOn ? "row-pg" : ""}">
          <td class="col-policy">${r.policy}</td>
          <td>${hooksTag}</td>
          <td class="num">${fmtPct(r.l1_hit_rate)}</td>
          <td class="num">${fmtMs(r.ttft_mean_ms, 2, true)}</td>
          <td class="num">${fmtMs(r.ttft_p95_ms, 2, true)}</td>
          <td class="num">${fmtGib(r.l3_read_gib, 3, true)}</td>
          <td class="num">${fmtGib(r.l3_write_gib, 3, true)}</td>
          <td class="num ${r._hooksOn ? "verdict-pass" : ""}">${deltaStr}</td>
        </tr>`;
        })
        .join("");
    }

    // Render 10N Imperfect Lifecycle-Signal Robustness Table
    const impTbody = $("imperfect-tbody");
    if (impTbody) {
      const impRows = Array.isArray(benchmarkData?.imperfect_signal_ablation)
        ? benchmarkData.imperfect_signal_ablation
        : [];
      impTbody.innerHTML = impRows
        .map((r) => {
          const isHighlight = r.scenario === "combined_degraded_20pct" || r.scenario === "severe_hook_drop_50pct" || r.scenario === "extreme_hook_drop_70pct";
          const retStr = isNum(r.p95_gain_retention_pct) ? `${r.p95_gain_retention_pct.toFixed(2)}%` : "--";
          const redStr = isNum(r.p95_reduction_vs_radix_lru_pct) ? `-${r.p95_reduction_vs_radix_lru_pct.toFixed(2)}%` : "--";
          return `
        <tr class="${isHighlight ? "row-pg" : ""}">
          <td class="col-policy">${r.scenario}</td>
          <td>${REGIME_LABELS[r.regime]?.[state.lang] || r.regime}</td>
          <td>${r.label || "--"}</td>
          <td class="num">${fmtPct(r.l1_hit_rate)}</td>
          <td class="num">${fmtMs(r.ttft_p95_ms, 2, true)}</td>
          <td class="num">${fmtMs(r.ttft_p99_ms, 2, true)}</td>
          <td class="num">${redStr}</td>
          <td class="num ${isNum(r.p95_gain_retention_pct) && r.p95_gain_retention_pct >= 90 ? "verdict-pass" : ""}">${retStr}</td>
          <td class="num">${fmtGib(r.l3_read_gib, 3, true)}</td>
          <td class="num">${fmtGib(r.shed_gib, 2, true)} / ${fmtGib(r.prefetch_gib, 2, true)}</td>
        </tr>`;
        })
        .join("");
    }

    // P0-01 FIX: Dynamically compute zero-sharing sanity verdicts & description strictly from loaded JSON!
    const sanity = evaluateZeroSharingSanity();
    const sanityRows = Array.isArray(benchmarkData?.zero_sharing_sanity_6run) ? benchmarkData.zero_sharing_sanity_6run : [];
    const reqLabel = isNum(sanity.numRequests) ? String(sanity.numRequests) : "N/A";
    const p95Label = isNum(sanity.minP95) && isNum(sanity.maxP95)
      ? (Math.abs(sanity.maxP95 - sanity.minP95) < 1e-4 ? `${sanity.minP95.toFixed(2)} ms` : `${sanity.minP95.toFixed(2)}–${sanity.maxP95.toFixed(2)} ms`)
      : "N/A";

    const descEl = $("sanity-desc");
    if (descEl) {
      if (sanity.status === "PASS") {
        descEl.textContent = state.lang === "zh"
          ? `${reqLabel} 条完全独立随机前缀请求：全部 ${sanityRows.length} 种策略实测收敛至 0.00% 命中率、100.00% 重算与一致的 ${p95Label} TTFT P95（校验通过）。`
          : `${reqLabel} independent random-prefix queries: all ${sanityRows.length} policies verified at 0.00% hit rate, 100.00% recompute, and identical ${p95Label} TTFT P95 (PASS).`;
      } else if (sanity.status === "FAIL") {
        descEl.textContent = state.lang === "zh"
          ? `告警：零共享反例校验失败（${reqLabel} 条请求，P95 区间 ${p95Label}），检测到非零命中或策略间 P95 偏差！`
          : `ALERT: Zero-sharing sanity FAILED (${reqLabel} queries, P95 range ${p95Label}) — non-zero cache hit or cross-policy bias detected!`;
      } else {
        descEl.textContent = state.lang === "zh"
          ? "零共享反例数据缺失或不完整（N/A）。"
          : "Zero-sharing sanity dataset unavailable or incomplete (N/A).";
      }
    }

    if (sanityRows.length === 0) {
      $("sanity-tbody").innerHTML = `<tr><td colspan="8" class="num verdict-na">N/A</td></tr>`;
    } else {
      $("sanity-tbody").innerHTML = sanityRows
        .map((r, i) => {
          const safe = r !== null && typeof r === "object" && !Array.isArray(r) ? r : {};
          const st = sanity.rowStatuses[i] || "NA";
          const vClass = st === "PASS" ? "verdict-pass" : st === "FAIL" ? "verdict-fail" : "verdict-na";
          const vText = st === "PASS" ? "PASS · 0.00% BIAS" : st === "FAIL" ? "FAIL · LEAK DETECTED" : "N/A";
          return `
        <tr class="${safe.policy === "PhaseGuard-KV" ? "row-pg" : ""}">
          <td class="col-policy">${typeof safe.policy === "string" && safe.policy ? safe.policy : "--"}</td>
          <td class="num">${fmtPct(safe.l1_hit_rate)}</td>
          <td class="num">${fmtPct(safe.total_prefix_hit_rate)}</td>
          <td class="num">${fmtPct(safe.recompute_rate)}</td>
          <td class="num">${fmtMs(safe.ttft_mean_ms, 2, true)}</td>
          <td class="num">${fmtMs(safe.ttft_p95_ms, 2, true)}</td>
          <td class="num">${fmtGib(safe.l3_read_gib, 3, true)}</td>
          <td class="num ${vClass}">${vText}</td>
        </tr>`;
        })
        .join("");
    }

    renderRealGpuCalibration();
    renderV3AnalyticalBlocks();
    renderHeaderVerificationPills();
  }

  function renderRealGpuCalibration() {
    const kpiWrap = $("gpu-cal-kpis");
    const tbody = $("gpu-cal-tbody");
    const scopeEl = $("gpu-cal-scope");
    if (!kpiWrap || !tbody || !scopeEl) return;

    if (!realGpuCalData || !realGpuCalData.phase1_microbenchmarks) {
      kpiWrap.innerHTML = `<div class="cal-kpi-cell"><span class="cal-kpi-label">STATUS</span><span class="cal-kpi-val na-val">N/A</span><span class="cal-kpi-sub">real_gpu_calibration.json not loaded</span></div>`;
      tbody.innerHTML = `<tr><td colspan="7" class="num verdict-na">N/A</td></tr>`;
      scopeEl.textContent = state.lang === "zh" ? "未加载真机 GPU 校准数据。" : "Real GPU calibration data unavailable.";
      return;
    }

    const p1 = realGpuCalData.phase1_microbenchmarks;
    const cmp = realGpuCalData.live_vllm_vs_simulator_calibration || {};
    const proj = realGpuCalData.calibrated_3tier_7b_simulation_projection || {};
    const cross = realGpuCalData.compute_vs_fetch_crossover_and_l3_bypass || {};
    const rel = realGpuCalData.relative_delta_track || {};
    const h2dBw = p1?.pcie_pinned?.h2d?.bw_gb_s_median;
    const d2hBw = p1?.pcie_pinned?.d2h?.bw_gb_s_median;
    const ssdRd = p1?.local_ssd?.seq_read_gb_s_median;
    const ssd4k = p1?.local_ssd?.rand_4k_overhead_p50_ms;
    const dmaPct = p1?.dma_compute_interference?.dma_interference_slowdown_pct;
    const twoTierDrop = cross?.two_tier_p95_reduction_vs_radix_pct;
    const l3SlowX = cross?.l3_slowdown_vs_recompute_x;
    const twoTierRl = cross?.two_tier_l3_bypass_radix_lru?.ttft_p95_ms;
    const twoTierPg = cross?.two_tier_l3_bypass_phaseguard?.ttft_p95_ms;

    const kpis = state.lang === "zh"
      ? [
          {
            label: "PCIe 锁页实测带宽 (H2D / D2H)",
            val: `${fmtNum(h2dBw, 2)} / ${fmtNum(d2hBw, 2)} GB/s`,
            sub: "A100-40GB 虚拟化 Gen4（较 Gen5 32 GB/s 假设慢约 2.5×）",
          },
          {
            label: "本地 pd-ssd 读带宽 / 4K 延迟",
            val: `${fmtNum(ssdRd, 3)} GB/s · ${fmtNum(ssd4k, 3)} ms`,
            sub: `GCP 150 GB pd-ssd（7B 块回读比重算慢 ${fmtNum(l3SlowX, 1)}×，触发 L3 旁路）`,
          },
          {
            label: "后台 H2D DMA → 解码实测干扰",
            val: `${isNum(dmaPct) ? (dmaPct >= 0 ? "+" : "") + dmaPct.toFixed(2) + "%" : "--"}`,
            sub: "饱和 H2D 拷贝与 7B BF16 Decode 并发竞争的真机实测系数",
          },
          {
            label: "第一性原理门控 2-Tier 推演 (7B)",
            val: isNum(twoTierDrop) ? `-${twoTierDrop.toFixed(2)}% P95` : "--",
            sub: `旁路慢盘后 RL ${fmtMs(twoTierRl, 1)} → PG ${fmtMs(twoTierPg, 1)}（强启 3-Tier 慢盘会倒挂至 34.2s→10.7s）`,
            accent: true,
          },
        ]
      : [
          {
            label: "Measured Pinned PCIe (H2D / D2H)",
            val: `${fmtNum(h2dBw, 2)} / ${fmtNum(d2hBw, 2)} GB/s`,
            sub: "A100-40GB virtualized Gen4 (~2.5x slower than 32 GB/s Gen5 assumption)",
          },
          {
            label: "Measured Local pd-ssd Read / 4K",
            val: `${fmtNum(ssdRd, 3)} GB/s · ${fmtNum(ssd4k, 3)} ms`,
            sub: `GCP 150 GB pd-ssd (${fmtNum(l3SlowX, 1)}x slower than 7B recompute -> L3 bypass)`,
          },
          {
            label: "Measured H2D DMA -> Decode Interference",
            val: `${isNum(dmaPct) ? (dmaPct >= 0 ? "+" : "") + dmaPct.toFixed(2) + "%" : "--"}`,
            sub: "Concurrent pinned H2D flood slowdown on 7B BF16 decode proxy",
          },
          {
            label: "Fetch-vs-Recompute Gated 2-Tier (7B)",
            val: isNum(twoTierDrop) ? `-${twoTierDrop.toFixed(2)}% P95` : "--",
            sub: `L3 bypassed: RL ${fmtMs(twoTierRl, 1)} -> PG ${fmtMs(twoTierPg, 1)} (naive pd-ssd L3 inverts to 34.2s->10.7s)`,
            accent: true,
          },
        ];

    kpiWrap.innerHTML = kpis
      .map(
        (k) => `
      <div class="cal-kpi-cell ${k.accent ? "cal-kpi-accent" : ""}">
        <span class="cal-kpi-label">${k.label}</span>
        <span class="cal-kpi-val">${k.val}</span>
        <span class="cal-kpi-sub">${k.sub}</span>
      </div>`
      )
      .join("");

    const runSpecs = [
      {
        key: "run_a_wall_prefix_on",
        label: state.lang === "zh" ? "Run A · KV 容量墙 (util=0.44, Prefix ON)" : "Run A · KV Capacity Wall (util=0.44, Prefix ON)",
        highlight: true,
      },
      {
        key: "run_b_abundant_prefix_on",
        label: state.lang === "zh" ? "Run B · KV 充裕对照 (util=0.85, Prefix ON)" : "Run B · Abundant KV (util=0.85, Prefix ON)",
        highlight: false,
      },
      {
        key: "run_c_wall_prefix_off",
        label: state.lang === "zh" ? "Run C · 关闭前缀缓存 (util=0.44, Prefix OFF)" : "Run C · Prefix Cache OFF (util=0.44)",
        highlight: false,
      },
    ];

    tbody.innerHTML = runSpecs
      .map((sp) => {
        const c = cmp[sp.key];
        if (!c) return "";
        const realHit = isNum(c.real_vllm_prefix_hit_rate) ? fmtPct(c.real_vllm_prefix_hit_rate, 1) : "N/A";
        const simHit = fmtPct(c.sim_l1_hit_rate, 1);
        return `
      <tr class="${sp.highlight ? "row-pg" : ""}">
        <td class="col-policy">${sp.label}</td>
        <td>${c.allocated_gpu_blocks ?? "--"} blks (${fmtGib(c.allocated_kv_gib, 2)})</td>
        <td class="num">${fmtNum(c.real_all_mean_ms, 1)} / ${fmtNum(c.real_all_p95_ms, 1)} ms</td>
        <td class="num">${fmtNum(c.sim_all_mean_ms, 1)} / ${fmtNum(c.sim_all_p95_ms, 1)} ms</td>
        <td class="num">${fmtNum(c.all_mean_mape_pct, 1)}% / ${fmtNum(c.all_p95_mape_pct, 1)}%</td>
        <td class="num">${fmtNum(c.real_resume_mean_ms, 1)} / ${fmtNum(c.real_resume_p95_ms, 1)} ms</td>
        <td class="num">${realHit} / ${simHit}</td>
      </tr>`;
      })
      .join("");

    const wallReal = rel?.real_wall_vs_nocache_resume_speedup_pct;
    const wallSim = rel?.sim_wall_vs_nocache_resume_speedup_pct;
    const abReal = rel?.real_abundant_vs_nocache_resume_speedup_pct;
    const abSim = rel?.sim_abundant_vs_nocache_resume_speedup_pct;
    scopeEl.textContent = state.lang === "zh"
      ? `相对加速双轨对照（Run C 冷重算 → Run A 容量墙 / Run B 充裕区）：真机 vLLM 恢复步提速 ${fmtNum(wallReal, 1)}% / ${fmtNum(abReal, 1)}%，仿真器预测 ${fmtNum(wallSim, 1)}% / ${fmtNum(abSim, 1)}%。注：35.33%（Run A）/ 30.71%（Run B）来自 vLLM 周期日志，逐请求 JSON 不返回单次命中率故表列标 N/A。诚实边界：单卡 A100-40GB 运行 Qwen2.5-7B-Instruct BF16（32B BF16 需 65.5 GB）；单机无法测跨节点 RDMA L2；原版 vLLM 仅含 HBM 前缀缓存，三级 PhaseGuard-KV 系基于 100% 真卡实测硬件常数的离线推演。`
      : `Relative Delta Track (Run C Cold -> Run A Wall / Run B Abundant): Live vLLM resume speedup ${fmtNum(wallReal, 1)}% / ${fmtNum(abReal, 1)}% vs Simulator ${fmtNum(wallSim, 1)}% / ${fmtNum(abSim, 1)}%. Note: 35.33% (Run A) / 30.71% (Run B) come from vLLM's periodic logger; per-request JSON omits hit rate so the table column reports N/A. Scope: Single A100-40GB runs Qwen2.5-7B-Instruct BF16 (32B needs 65.5 GB); single VM cannot measure cross-node RDMA L2; stock vLLM is HBM-only, so 3-tier PhaseGuard-KV is simulation-projected on real A100 constants.`;
  }

  function renderV3AnalyticalBlocks() {
    const cmTbody = $("cross-model-tbody");
    const costTbody = $("cost-tradeoff-tbody");
    if (cmTbody) {
      const rows = Array.isArray(benchmarkData?.cross_model_generalization)
        ? benchmarkData.cross_model_generalization
        : [];
      cmTbody.innerHTML = rows.length
        ? rows
            .map((r) => {
              const p95Red = isNum(r.p95_reduction_vs_radix_pct) ? r.p95_reduction_vs_radix_pct : null;
              const l3Red = isNum(r.l3_read_reduction_pct) ? r.l3_read_reduction_pct : null;
              const isBig = p95Red !== null && p95Red >= 75;
              const p95Str = p95Red === null ? "--" : (Math.abs(p95Red) < 0.01 ? "0.00%" : (p95Red > 0 ? `-${p95Red.toFixed(2)}%` : `+${Math.abs(p95Red).toFixed(2)}%`));
              const l3Str = l3Red === null ? "--" : (Math.abs(l3Red) < 0.01 ? "0.00%" : `-${l3Red.toFixed(1)}%`);
              const shortModel = r.model_profile === "qwen25_32b_bf16"
                ? "Qwen2.5-32B BF16 (256 KiB/tok)"
                : r.model_profile === "qwen25_7b_bf16"
                  ? "Qwen2.5-7B BF16 (56 KiB/tok)"
                  : "MLA Light-KV (67.5 KiB/tok)";
              return `
        <tr class="${isBig ? "row-pg" : ""}">
          <td class="col-policy">${shortModel}</td>
          <td>${r.agent_wait_profile} (${r.l3_nvme_gb_s} GB/s)</td>
          <td class="num">${fmtGib(r.l1_gib, 2, true)}</td>
          <td class="num">${fmtMs(r.radix_lru_p95_ms, 2, true)}</td>
          <td class="num">${fmtMs(r.phaseguard_p95_ms, 2, true)}</td>
          <td class="num ${isBig ? "verdict-pass" : ""}">${p95Str}</td>
          <td class="num">${l3Str}</td>
          <td class="num">${fmtPct(r.radix_lru_non_pinned_l1_hit_rate, 1)} → ${fmtPct(r.phaseguard_non_pinned_l1_hit_rate, 1)}</td>
          <td class="num">${fmtPct(r.phaseguard_prefetch_waste_rate, 1)}</td>
        </tr>`;
            })
            .join("")
        : `<tr><td colspan="9" class="num verdict-na">N/A</td></tr>`;
    }

    if (costTbody) {
      const costRows = Array.isArray(benchmarkData?.cost_side_effects_summary)
        ? benchmarkData.cost_side_effects_summary
        : [];
      const paretoRegs = benchmarkData?.pareto_grid_sensitivity?.regimes || {};
      const overlapRows = Array.isArray(benchmarkData?.chunked_prefill_overlap_comparison)
        ? benchmarkData.chunked_prefill_overlap_comparison
        : [];
      costTbody.innerHTML = costRows.length
        ? costRows
            .map((r) => {
              const npDelta = isNum(r.non_pinned_l1_delta_pp)
                ? `${r.non_pinned_l1_delta_pp >= 0 ? "+" : ""}${r.non_pinned_l1_delta_pp.toFixed(2)} pp`
                : "--";
              const pgGapObj = paretoRegs[r.regime];
              const gapStr = pgGapObj && isNum(pgGapObj.adaptive_gap_to_best_grid_p95_ms)
                ? `+${pgGapObj.adaptive_gap_to_best_grid_p95_ms.toFixed(2)} ms`
                : "—";
              const ovObj = overlapRows.find((x) => x.regime === r.regime);
              const ovStr = ovObj && isNum(ovObj.overlap_p95_reduction_pct)
                ? (Math.abs(ovObj.overlap_p95_reduction_pct) < 0.01 ? "0.00%" : `-${ovObj.overlap_p95_reduction_pct.toFixed(2)}%`)
                : "--";
              return `
        <tr class="${r.regime === "mixed_production_diurnal" ? "row-pg" : ""}">
          <td class="col-policy">${REGIME_LABELS[r.regime]?.[state.lang] || r.regime}</td>
          <td class="num ${isNum(r.non_pinned_l1_delta_pp) && r.non_pinned_l1_delta_pp >= 0 ? "verdict-pass" : ""}">${npDelta}</td>
          <td class="num">${r.radix_lru_live_evictions} → ${r.phaseguard_live_evictions}</td>
          <td class="num">${fmtMs(r.demand_stall_attributed_to_prefetch_ms, 2, true)}</td>
          <td class="num">${fmtGib(r.wasted_prefetch_gib, 2, true)} (${fmtPct(r.prefetch_waste_rate, 1)})</td>
          <td class="num">${fmtGib(r.shed_reuse_recompute_gib, 3, true)}</td>
          <td class="num">${gapStr}</td>
          <td class="num">${ovStr}</td>
        </tr>`;
            })
            .join("")
        : `<tr><td colspan="8" class="num verdict-na">N/A</td></tr>`;
    }
  }

  /* --------------------------------------------------------------------------
   * UI STATE SYNCHRONIZATION & 60FPS ANIMATION LOOP
   * ------------------------------------------------------------------------ */
  function resetFxLastFrames() {
    [fx.left, fx.right].forEach((bag) => {
      bag.lastFrame = -1;
      bag.particles = [];
      bag.callouts = [];
      bag.stallFlash = 0;
      bag.l1Smooth = 0;
      bag.l2Smooth = 0;
      bag.l3Smooth = 0;
      bag.pinSmooth = 0;
      bag.needsSnap = true;
    });
  }

  function syncSmoothLevelsToFrame(leftFr, rightFr) {
    if (leftFr) {
      fx.left.l1Smooth = numOr(leftFr.l1_used_gib, 0);
      fx.left.l2Smooth = numOr(leftFr.l2_used_gib, 0);
      fx.left.l3Smooth = numOr(leftFr.l3_used_gib, 0);
      fx.left.pinSmooth = numOr(leftFr.l1_pinned_gib, 0);
      fx.left.needsSnap = false;
    }
    if (rightFr) {
      fx.right.l1Smooth = numOr(rightFr.l1_used_gib, 0);
      fx.right.l2Smooth = numOr(rightFr.l2_used_gib, 0);
      fx.right.l3Smooth = numOr(rightFr.l3_used_gib, 0);
      fx.right.pinSmooth = numOr(rightFr.l1_pinned_gib, 0);
      fx.right.needsSnap = false;
    }
  }

  function updatePlayButtons() {
    const btn = $("btn-play");
    const dot = $("live-dot");
    btn.textContent = state.playing ? I18N[state.lang].btn_pause : I18N[state.lang].btn_play;
    btn.classList.toggle("btn-play-active", state.playing);
    dot.classList.toggle("paused", !state.playing);
  }

  function setFrameIndex(idx, { snapSmooth = true } = {}) {
    const n = getFrameCount();
    if (!n || !isNum(idx)) return false;
    const clamped = Math.max(0, Math.min(n - 1, Math.round(idx)));
    const jumped = Math.abs(clamped - state.frameIndex) > 1 || clamped < state.frameIndex;
    // S1B-P2-01 FIX: Clear stale particles, callouts, and stallFlash on backward/non-consecutive frame jumps!
    if (jumped) {
      resetFxLastFrames();
    }
    state.frameIndex = clamped;
    state.frameFloat = clamped;
    if (snapSmooth && jumped) {
      fx.left.needsSnap = true;
      fx.right.needsSnap = true;
    }
    renderDynamicFrame();
    return true;
  }

  function renderDynamicFrame() {
    if (!replayData) return;
    const snap = getRegimeSnap();
    if (!snap) return;
    const leftFrames = snap.timelines[state.baselinePolicy];
    const rightFrames = snap.timelines[state.primaryPolicy];
    if (!Array.isArray(leftFrames) || !Array.isArray(rightFrames) || rightFrames.length === 0) return;
    const idx = Math.min(state.frameIndex, rightFrames.length - 1);
    const leftFr = leftFrames[idx];
    const rightFr = rightFrames[idx];
    spawnChamberEventFx("left", leftFr, idx > 0 ? leftFrames[idx - 1] : null, false);
    spawnChamberEventFx("right", rightFr, idx > 0 ? rightFrames[idx - 1] : null, true);

    // P2-01 FIX: Cleanly snap BOTH left and right chambers whenever reset or jumped!
    if (fx.left.needsSnap || fx.right.needsSnap) {
      syncSmoothLevelsToFrame(leftFr, rightFr);
    }

    renderTimelineSvg();
    renderLiveRaceBars();
    renderRaceCanvas();
  }

  function tickVisualEngine(dtMs) {
    if (!replayData || !isNum(dtMs) || dtMs <= 0) return;
    const dtSec = Math.min(0.1, Math.max(0.001, dtMs / 1000));
    visualClockMs += dtMs;

    const snap = getRegimeSnap();
    if (!snap || !snap.timelines[state.primaryPolicy] || !snap.timelines[state.baselinePolicy]) return;
    const n = snap.timelines[state.primaryPolicy].length;
    if (n === 0) return;

    if (state.playing && !state.modalOpen && n > 1) {
      const framesPerSec = 5.2 * state.speed;
      state.frameFloat += dtSec * framesPerSec;
      if (state.frameFloat >= n) {
        state.frameFloat = state.frameFloat % n;
        resetFxLastFrames();
      }
      const nextIdx = Math.floor(state.frameFloat);
      if (nextIdx !== state.frameIndex) {
        state.frameIndex = nextIdx;
        renderTimelineSvg();
        renderLiveRaceBars();
      }
    }

    const idx = Math.min(state.frameIndex, n - 1);
    const leftFr = snap.timelines[state.baselinePolicy][idx];
    const rightFr = snap.timelines[state.primaryPolicy][idx];
    spawnChamberEventFx("left", leftFr, idx > 0 ? snap.timelines[state.baselinePolicy][idx - 1] : null, false);
    spawnChamberEventFx("right", rightFr, idx > 0 ? snap.timelines[state.primaryPolicy][idx - 1] : null, true);
    stepFx(dtSec, leftFr, rightFr);
    renderRaceCanvas();
  }

  function startRafLoop() {
    if (rafId !== null) return;
    lastRafTs = performance.now();
    const loop = (now) => {
      try {
        if (!externalClockMode) {
          const dt = Math.min(60, Math.max(4, now - lastRafTs));
          lastRafTs = now;
          tickVisualEngine(dt);
        }
      } catch (err) {
        console.error("RadixPulse RAF tick error:", err);
      } finally {
        rafId = requestAnimationFrame(loop);
      }
    };
    rafId = requestAnimationFrame(loop);
  }

  function renderRegimeTabs() {
    const wrap = $("regime-tabs");
    wrap.innerHTML = "";
    benchmarkData.metadata.production_regimes.forEach((regime) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `seg-btn${regime === state.regime ? " active" : ""}`;
      btn.setAttribute("role", "tab");
      btn.setAttribute("aria-selected", String(regime === state.regime));
      btn.textContent = REGIME_LABELS[regime][state.lang];
      btn.addEventListener("click", () => {
        if (state.regime === regime) return;
        state.regime = regime;
        state.frameIndex = 0;
        state.frameFloat = 0;
        state.selectedParetoPolicy = null;
        resetFxLastFrames();
        renderRegimeTabs();
        renderAll();
      });
      wrap.appendChild(btn);
    });
  }

  function renderTableFilterOptions() {
    const sel = $("table-regime-filter");
    const prev = state.tableRegimeFilter;
    sel.innerHTML = "";
    const optAll = document.createElement("option");
    optAll.value = "ALL";
    optAll.textContent = I18N[state.lang].opt_all_regimes;
    sel.appendChild(optAll);
    benchmarkData.metadata.production_regimes.forEach((r) => {
      const opt = document.createElement("option");
      opt.value = r;
      opt.textContent = `${REGIME_LABELS[r][state.lang]} (${r})`;
      sel.appendChild(opt);
    });
    sel.value = prev;
  }

  function applyI18n() {
    const dict = I18N[state.lang];
    document.documentElement.lang = state.lang === "zh" ? "zh-CN" : "en";
    document.querySelectorAll("[data-i18n]").forEach((el) => {
      const key = el.getAttribute("data-i18n");
      if (dict[key] !== undefined) {
        if (dict[key].includes("<")) el.innerHTML = dict[key];
        else el.textContent = dict[key];
      }
    });
    $("btn-lang-toggle").textContent = state.lang === "zh" ? "EN" : "中文";
    updatePlayButtons();
    renderRegimeTabs();
    renderTableFilterOptions();
    renderAll();
  }

  function renderAll() {
    if (!benchmarkData || !replayData) return;
    renderRaceBookmarksAndPips();
    renderHeroReadouts();
    renderDynamicFrame();
    renderParetoSvg();
    renderSweepSection();
    renderMooncakeCompat();
    renderTables();
  }

  /* --------------------------------------------------------------------------
   * ACCESSIBLE MODAL (RSI-012 Escape / Tab / Space isolation)
   * ------------------------------------------------------------------------ */
  function openModal() {
    if (state.modalOpen) return;
    lastFocusedTrigger = document.activeElement;
    state.modalOpen = true;
    const modal = $("method-modal");
    modal.hidden = false;
    // P2-02 FIX: Focus first focusable button inside modal-sheet so immediate Shift+Tab wraps cleanly!
    const focusables = modal.querySelectorAll('button, [href], input, select, textarea, [tabindex]:not([tabindex="-1"])');
    if (focusables.length > 0) focusables[0].focus();
    else modal.querySelector(".modal-sheet").focus();
  }

  function closeModal() {
    if (!state.modalOpen) return;
    state.modalOpen = false;
    $("method-modal").hidden = true;
    if (lastFocusedTrigger && typeof lastFocusedTrigger.focus === "function") {
      lastFocusedTrigger.focus();
    }
  }

  function bindEvents() {
    $("btn-lang-toggle").addEventListener("click", () => {
      state.lang = state.lang === "zh" ? "en" : "zh";
      applyI18n();
    });

    $("primary-policy-select").addEventListener("change", (e) => {
      state.primaryPolicy = e.target.value;
      resetFxLastFrames();
      renderHeroReadouts();
      renderDynamicFrame();
    });

    $("baseline-policy-select").addEventListener("change", (e) => {
      state.baselinePolicy = e.target.value;
      resetFxLastFrames();
      renderRaceBookmarksAndPips();
      renderHeroReadouts();
      renderDynamicFrame();
    });

    $("btn-play").addEventListener("click", () => {
      state.playing = !state.playing;
      updatePlayButtons();
    });

    $("race-canvas").addEventListener("click", () => {
      state.playing = !state.playing;
      updatePlayButtons();
    });

    $("btn-step-prev").addEventListener("click", () => {
      state.playing = false;
      updatePlayButtons();
      setFrameIndex(state.frameIndex - 1);
    });

    $("btn-step-next").addEventListener("click", () => {
      state.playing = false;
      updatePlayButtons();
      setFrameIndex(state.frameIndex + 1);
    });

    $("btn-reset").addEventListener("click", () => {
      resetFxLastFrames();
      setFrameIndex(0);
    });

    $("btn-speed").addEventListener("click", () => {
      const speeds = [0.5, 1, 2, 4];
      state.speed = speeds[(speeds.indexOf(state.speed) + 1) % speeds.length];
      $("btn-speed").textContent = `${state.speed}x`;
    });

    $("timeline-scrubber").addEventListener("input", (e) => {
      state.playing = false;
      updatePlayButtons();
      setFrameIndex(Number(e.target.value));
    });

    // Click anywhere on oscilloscope SVG to scrub immediately
    $("timeline-svg").addEventListener("click", (e) => {
      const svg = $("timeline-svg");
      const rect = svg.getBoundingClientRect();
      const relX = ((e.clientX - rect.left) / rect.width) * 840;
      const plotW = 840 - 50 - 54;
      const frac = Math.max(0, Math.min(1, (relX - 50) / plotW));
      const n = getFrameCount();
      if (n > 1) setFrameIndex(Math.round(frac * (n - 1)));
    });

    $("sweep-metric-tabs").querySelectorAll("button").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.sweepMetric = btn.getAttribute("data-metric");
        $("sweep-metric-tabs").querySelectorAll("button").forEach((b) => {
          const act = b === btn;
          b.classList.toggle("active", act);
          b.setAttribute("aria-selected", String(act));
        });
        renderSweepSection();
      });
    });

    $("l1-budget-buttons").querySelectorAll("button").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.sweepL1Gib = Number(btn.getAttribute("data-gib"));
        $("l1-budget-buttons").querySelectorAll("button").forEach((b) => b.classList.toggle("active", b === btn));
        renderSweepSection();
      });
    });

    $("table-regime-filter").addEventListener("change", (e) => {
      state.tableRegimeFilter = e.target.value;
      renderTables();
    });

    $("table-sort-select").addEventListener("change", (e) => {
      state.tableSort = e.target.value;
      renderTables();
    });

    // Modal handlers (RSI-012 strict isolation)
    $("btn-method-modal").addEventListener("click", openModal);
    $("btn-modal-close").addEventListener("click", closeModal);
    $("method-modal").addEventListener("click", (e) => {
      if (e.target === $("method-modal")) closeModal();
    });

    document.addEventListener("keydown", (e) => {
      if (state.modalOpen) {
        if (e.key === "Escape") {
          e.preventDefault();
          closeModal();
          return;
        }
        if (e.key === "Tab") {
          const modal = $("method-modal");
          const sheet = modal.querySelector(".modal-sheet");
          const focusables = modal.querySelectorAll('button, [href], input, select, textarea, [tabindex]:not([tabindex="-1"])');
          if (focusables.length > 0) {
            const first = focusables[0];
            const last = focusables[focusables.length - 1];
            const active = document.activeElement;
            if (!modal.contains(active) || active === sheet) {
              e.preventDefault();
              (e.shiftKey ? last : first).focus();
            } else if (e.shiftKey && active === first) {
              e.preventDefault();
              last.focus();
            } else if (!e.shiftKey && active === last) {
              e.preventDefault();
              first.focus();
            }
          } else {
            e.preventDefault();
            if (sheet) sheet.focus();
          }
          return;
        }
        if (e.key === " " || e.key === "ArrowLeft" || e.key === "ArrowRight") {
          e.preventDefault();
          e.stopPropagation();
        }
        return;
      }

      const tag = document.activeElement ? document.activeElement.tagName : "";
      if (tag === "INPUT" || tag === "SELECT" || tag === "BUTTON" || tag === "TEXTAREA") return;
      if (e.key === " ") {
        e.preventDefault();
        state.playing = !state.playing;
        updatePlayButtons();
      } else if (e.key === "ArrowRight") {
        e.preventDefault();
        state.playing = false;
        updatePlayButtons();
        setFrameIndex(state.frameIndex + 1);
      } else if (e.key === "ArrowLeft") {
        e.preventDefault();
        state.playing = false;
        updatePlayButtons();
        setFrameIndex(state.frameIndex - 1);
      }
    });

    window.addEventListener("resize", () => renderRaceCanvas());
  }

  // RSI-012 deep-cloned immutable snapshot + strictly validated public control API for E2E & 30fps capture
  // S1B-P1-02 FIX: Use Object.hasOwn() and verify non-empty timeline structure so "constructor"/"toString" are rejected!
  function setRegimeValidated(regimeName) {
    if (
      typeof regimeName !== "string" ||
      !replayData ||
      !replayData.regimes ||
      !Object.hasOwn(replayData.regimes, regimeName)
    ) {
      return false;
    }
    const targetReg = replayData.regimes[regimeName];
    if (
      !targetReg ||
      typeof targetReg !== "object" ||
      !targetReg.timelines ||
      typeof targetReg.timelines !== "object" ||
      !Object.hasOwn(targetReg.timelines, state.primaryPolicy) ||
      !Object.hasOwn(targetReg.timelines, state.baselinePolicy) ||
      !Array.isArray(targetReg.timelines[state.primaryPolicy]) ||
      targetReg.timelines[state.primaryPolicy].length === 0 ||
      !Array.isArray(targetReg.timelines[state.baselinePolicy]) ||
      targetReg.timelines[state.baselinePolicy].length === 0
    ) {
      return false;
    }
    state.regime = regimeName;
    state.frameIndex = 0;
    state.frameFloat = 0;
    state.selectedParetoPolicy = null;
    resetFxLastFrames();
    renderRegimeTabs();
    renderAll();
    return true;
  }

  function setFrameValidated(idx) {
    const n = getFrameCount();
    if (typeof idx !== "number" || !Number.isFinite(idx) || !Number.isInteger(idx) || idx < 0 || idx >= n) {
      return false;
    }
    return setFrameIndex(idx, { snapSmooth: true });
  }

  window.RadixPulseApp = {
    getSnapshot() {
      return JSON.parse(
        JSON.stringify({
          loaded: Boolean(benchmarkData && replayData),
          state,
          totalRuns: benchmarkData?.metadata?.total_runs ?? 0,
          mooncakeRuns: Array.isArray(benchmarkData?.mooncake_open_compat_5run) ? benchmarkData.mooncake_open_compat_5run.length : 0,
          imperfectRuns: Array.isArray(benchmarkData?.imperfect_signal_ablation) ? benchmarkData.imperfect_signal_ablation.length : 0,
          seed: benchmarkData?.metadata?.seed ?? null,
          sanityStatus: evaluateZeroSharingSanity().status,
        })
      );
    },
    getLastRenderStats() {
      return JSON.parse(
        JSON.stringify({
          ...lastRenderStats,
          fxStats: {
            leftParticles: fx.left.particles.length,
            rightParticles: fx.right.particles.length,
            leftCallouts: fx.left.callouts.length,
            rightCallouts: fx.right.callouts.length,
            leftStallFlash: fx.left.stallFlash,
            rightStallFlash: fx.right.stallFlash,
          },
        })
      );
    },
    setPlaying(flag) {
      if (typeof flag !== "boolean") return false;
      state.playing = flag;
      updatePlayButtons();
      return true;
    },
    setSpeed(mult) {
      if (typeof mult !== "number" || !Number.isFinite(mult) || mult <= 0 || mult > 16) return false;
      state.speed = mult;
      $("btn-speed").textContent = `${state.speed}x`;
      return true;
    },
    setRegime: setRegimeValidated,
    setWorkload: setRegimeValidated,
    setBaseline(policyName) {
      if (!isValidPolicyForRegime(policyName)) return false;
      state.baselinePolicy = policyName;
      const sel = $("baseline-policy-select");
      if (sel && Array.from(sel.options).some((o) => o.value === policyName)) sel.value = policyName;
      resetFxLastFrames();
      renderRaceBookmarksAndPips();
      renderHeroReadouts();
      renderDynamicFrame();
      return true;
    },
    setPrimary(policyName) {
      if (!isValidPolicyForRegime(policyName)) return false;
      state.primaryPolicy = policyName;
      const sel = $("primary-policy-select");
      if (sel && Array.from(sel.options).some((o) => o.value === policyName)) sel.value = policyName;
      resetFxLastFrames();
      renderRaceBookmarksAndPips();
      renderHeroReadouts();
      renderDynamicFrame();
      return true;
    },
    setFrame: setFrameValidated,
    setFrameIndex: setFrameValidated,
    setExternalClockMode(enabled) {
      if (typeof enabled !== "boolean") return false;
      externalClockMode = enabled;
      return true;
    },
    stepVisualClock(dtMs) {
      if (typeof dtMs !== "number" || !Number.isFinite(dtMs) || dtMs <= 0 || dtMs > 1000) return false;
      tickVisualEngine(dtMs);
      return true;
    },
  };

  async function init() {
    bindEvents();
    const [benchResp, replayResp, gpuCalResp] = await Promise.all([
      fetch("data/benchmark_summary.json"),
      fetch("data/replay_snapshots.json"),
      fetch("data/real_gpu_calibration.json").catch(() => null),
    ]);
    if (!benchResp.ok || !replayResp.ok) {
      throw new Error("Failed to load RadixPulse verified benchmark JSON data");
    }
    benchmarkData = await benchResp.json();
    replayData = await replayResp.json();
    if (gpuCalResp && gpuCalResp.ok) {
      realGpuCalData = await gpuCalResp.json();
    }

    renderHeaderVerificationPills();
    applyI18n();
    startRafLoop();
  }

  init().catch((err) => {
    console.error("RadixPulse bootstrap failed:", err);
  });
})();
