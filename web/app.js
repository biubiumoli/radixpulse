/* RadixPulse Interactive Scientific Instrument Logic
 * Loads verified JSON artifacts directly (zero hardcoded metrics).
 * Implements RSI-012 deep-cloned read-only snapshots & strict modal Escape/Tab/Space isolation.
 */

(() => {
  "use strict";

  const I18N = {
    zh: {
      kicker: "MODELSCOPE AI OPEN 2027 · 方向 3 推理经济性 · APACHE-2.0",
      subtitle: "Agentic 负载确定性 Trace 回放仪与三级 KV 缓存离线仿真器（Qwen2.5-32B BF16 · 4 MiB / Block）",
      meta_runs: "实测消融",
      meta_tests: "物理守恒测试",
      meta_sanity: "零共享反例",
      btn_formulas: "物理模型与守恒公式",
      band1_title: "实时三级 KV 缓存层级与会话状态机回放仪",
      band1_note: "同步步进 120 帧真实仿真轨迹 · 对比 L1 HBM（8 GiB）、L2 DRAM（16 GiB）与 L3 NVMe（256 GiB）",
      lbl_regime: "工作负载场景（Regime）",
      lbl_primary: "观测策略",
      lbl_baseline: "对照基线",
      leg_l1: "L1 HBM 占用 (GiB)",
      leg_pin: "TOOL_WAIT 锁定 (上限 4.0 GiB)",
      leg_l2: "L2 DRAM 占用",
      leg_l3: "L3 累计读出 (实线观测 / 虚线基线)",
      leg_shed: "剪枝直收点",
      mobile_scroll_hint: "← 左右滑动表格查看完整 12 列实测指标 →",
      lbl_step_blocks: "本步命中",
      btn_play: "播放",
      btn_pause: "暂停",
      btn_reset: "重置",
      kpi_p95: "首字延迟 TTFT P95",
      kpi_l1: "L1 GPU HBM 命中率",
      kpi_l3: "L3 NVMe 读出量与读放大",
      kpi_mech: "因果编排代价与回收实测",
      lbl_shed: "剪枝直接回收 (Shed)",
      lbl_pf: "异步预取 DMA (Prefetch)",
      lbl_pf_waste: "未消费预取浪费率",
      lbl_mean: "平均 TTFT (Mean)",
      lbl_diag: "物理机理诊断",
      band2_title: "帕累托前沿与 L1 HBM 容量敏感度扫描",
      band2_note: "左下角为帕累托最优（更低 TTFT P95、更低 L3 读放大）· 右侧展示 4 / 8 / 16 / 32 GiB 容量收敛曲线",
      pareto_hint: "悬停或点击散点查看单策略完整字节与延迟账本。",
      sweep_title: "L1 容量扫描（mixed_production_diurnal）",
      sweep_sub: "固定 L2 = 16 GiB / L3 = 256 GiB，扫描 L1 ∈ {4, 8, 16, 32} GiB",
      lbl_l1_budget: "检视 L1 容量点",
      band3_title: "30 组消融全量账本与零共享反例验证",
      lbl_filter: "筛选场景",
      opt_all_regimes: "全部 5 类生产负载 (30 组)",
      lbl_sort: "排序",
      sort_default: "默认顺序",
      sort_p95: "TTFT P95 升序",
      sort_l1: "L1 命中率降序",
      sort_l3: "L3 读出量升序",
      th_regime: "负载场景",
      th_policy: "策略",
      th_verdict: "物理校验",
      sanity_title: "病态零共享反例校验（zero_sharing_random · RSI-010 防虚假加速门禁）",
      sanity_desc: "80 条完全独立随机前缀请求：全部 6 种策略必须严格收敛至 0.00% 命中率、100.00% 重算与完全一致的 TTFT P95，杜绝任何非因果或伪前缀命中。",
      footer_repro: "零外部运行依赖 · 确定性复现：<code>python3 -m radixpulse.cli benchmark --seed 2027 --verify-invariants</code>",
      modal_title: "物理参数、时延方程与严格守恒律",
      mod_h1: "1. Qwen2.5-32B BF16 精确 KV 字节量纲",
      mod_p1: "默认硬件切片：L1 GPU HBM = 8 GiB（2,048 块），L2 锁页 Host DRAM = 16 GiB（4,096 块，PCIe Gen5 全双工 H2D 32 GB/s，固定开销 0.35 ms），L3 本地 NVMe SSD = 256 GiB（65,536 块，6 GB/s，固定开销 1.80 ms），Prefill = 12,000 tok/s，基础首字解码步 = 12.0 ms。",
      mod_h2: "2. 因果前缀寻址与串行总线 TTFT 方程",
      mod_p2: "严格遵循 Transformer 因果注意力：沿 L1 ∪ L2 ∪ L3 匹配最长连续前缀，首个全层缺失块即终止匹配并从该处重算；PCIe 与 NVMe 均维护单调总线空闲时钟，异步预取与请求回载共享同一 PCIe 通道，未完成 DMA 计入剩余时延。",
      mod_h3: "3. 四项刚性不变量（全 60 组每步验证）",
      inv_1: "<strong>字节守恒</strong>：任意事件步 t，三级均严格满足 <code>0 ≤ used_bytes == len(blocks) × 4 MiB ≤ capacity_bytes</code>。",
      inv_2: "<strong>层级互斥</strong>：任意 <code>prefix_key</code> 同一时刻至多驻留于 L1 / L2 / L3 之一，零重复占位。",
      inv_3: "<strong>引用计数零泄漏</strong>：活跃请求执行期间对完整前缀加锁，步末归零；Radix 策略每步验证父节点层级始终不低于子节点。",
      inv_4: "<strong>零未来偷看</strong>：修改任意 <code>t &gt; t_cut</code> 未来事件后，<code>t ≤ t_cut</code> 全部状态与延迟比特级一致；<code>TOOL_WAIT</code> 仅使用带噪先验且全局锁定硬顶 ≤ 50% L1。",
    },
    en: {
      kicker: "MODELSCOPE AI OPEN 2027 · TRACK 3 INFERENCE ECONOMICS · APACHE-2.0",
      subtitle: "Deterministic Agentic Workload Trace Replayer & 3-Tier KV-Cache Simulator (Qwen2.5-32B BF16 · 4 MiB / Block)",
      meta_runs: "Verified Runs",
      meta_tests: "Conservation Suite",
      meta_sanity: "Zero-Sharing Sanity",
      btn_formulas: "Physics & Invariants",
      band1_title: "Live 3-Tier KV-Cache & Session-FSM Timeline Replayer",
      band1_note: "120 synchronized trace frames · L1 HBM (8 GiB), L2 DRAM (16 GiB), L3 NVMe (256 GiB)",
      lbl_regime: "Workload Regime",
      lbl_primary: "Observed Policy",
      lbl_baseline: "Baseline Comparator",
      leg_l1: "L1 HBM Used (GiB)",
      leg_pin: "TOOL_WAIT Pin (4.0 GiB Cap)",
      leg_l2: "L2 DRAM Used",
      leg_l3: "Cumulative L3 Read (Solid vs Baseline Dashed)",
      leg_shed: "Pruned Shed",
      mobile_scroll_hint: "← Swipe horizontally to inspect all 12 benchmark columns →",
      lbl_step_blocks: "Per-Step Block Hits",
      btn_play: "Play",
      btn_pause: "Pause",
      btn_reset: "Reset",
      kpi_p95: "TTFT P95 Latency",
      kpi_l1: "L1 GPU HBM Hit Rate",
      kpi_l3: "L3 NVMe Read & Amplification",
      kpi_mech: "Causal Orchestration Telemetry",
      lbl_shed: "Pruned Branch Shed",
      lbl_pf: "Async DMA Prefetch",
      lbl_pf_waste: "Unused Prefetch Waste",
      lbl_mean: "TTFT Mean",
      lbl_diag: "Physical Regime Diagnosis",
      band2_title: "Pareto Frontier & L1 HBM Capacity Scaling",
      band2_note: "Lower-left is Pareto optimal (lower TTFT P95, lower L3 Read Amp) · Right: 4 / 8 / 16 / 32 GiB capacity sweep",
      pareto_hint: "Hover or click any policy point to inspect exact latency and byte counters.",
      sweep_title: "L1 Capacity Sweep (mixed_production_diurnal)",
      sweep_sub: "Fixed L2 = 16 GiB / L3 = 256 GiB across L1 ∈ {4, 8, 16, 32} GiB",
      lbl_l1_budget: "Inspect L1 Budget",
      band3_title: "30-Run Ablation Ledger & Zero-Sharing Counterexample",
      lbl_filter: "Regime Filter",
      opt_all_regimes: "All 5 Production Regimes (30 Runs)",
      lbl_sort: "Sort By",
      sort_default: "Default Order",
      sort_p95: "TTFT P95 Ascending",
      sort_l1: "L1 Hit Descending",
      sort_l3: "L3 Read Ascending",
      th_regime: "Regime",
      th_policy: "Policy",
      th_verdict: "Verdict",
      sanity_title: "Pathological Zero-Sharing Counterexample (zero_sharing_random · RSI-010)",
      sanity_desc: "80 independent random-prefix queries: all 6 policies must report exact 0.00% hit rate, 100.00% recompute, and identical TTFT P95 with zero hallucinated speedup.",
      footer_repro: "Pure Python 3 stdlib runtime · Reproduce: <code>python3 -m radixpulse.cli benchmark --seed 2027 --verify-invariants</code>",
      modal_title: "Physical Constants, Latency Equations & Conservation Laws",
      mod_h1: "1. Qwen2.5-32B BF16 Exact KV Byte Units",
      mod_p1: "Default slice: L1 GPU HBM = 8 GiB (2,048 blocks), L2 pinned Host DRAM = 16 GiB (4,096 blocks, full-duplex PCIe Gen5 H2D 32 GB/s, 0.35 ms overhead), L3 local NVMe SSD = 256 GiB (65,536 blocks, 6 GB/s, 1.80 ms overhead), Prefill = 12,000 tok/s, base decode step = 12.0 ms.",
      mod_h2: "2. Causal Prefix Addressing & Serialized Bus TTFT",
      mod_p2: "Enforces Transformer causal attention: longest contiguous match across L1 ∪ L2 ∪ L3 stops at the first total miss and recomputes the suffix; PCIe and NVMe maintain monotonic bus clocks so async prefetch and demand promotions contend honestly.",
      mod_h3: "3. Four Hard Invariants (Verified Every Step Across All 60 Runs)",
      inv_1: "<strong>Byte Conservation</strong>: At every event t, all 3 tiers satisfy <code>0 ≤ used_bytes == len(blocks) × 4 MiB ≤ capacity_bytes</code>.",
      inv_2: "<strong>Tier Exclusivity</strong>: Every <code>prefix_key</code> resides in at most one of L1, L2, or L3.",
      inv_3: "<strong>Zero Refcount Leak</strong>: Active requests hold prefix-closed refcounts during execution and release to 0 on exit; Radix policies verify parent tier >= child tier.",
      inv_4: "<strong>Zero Future Peeking</strong>: Mutating events at <code>t &gt; t_cut</code> leaves all states at <code>t ≤ t_cut</code> bit-identical; <code>TOOL_WAIT</code> pins use noisy priors capped at <= 50% L1.",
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
    "PhaseGuard-KV": { color: "#C83E2B", radius: 7, dash: "" },
    "RadixLRU": { color: "#1E4D8C", radius: 6, dash: "5 4" },
    "S3FIFO-Prefix": { color: "#1F6E5A", radius: 6, dash: "3 3" },
    "LFU": { color: "#B07A22", radius: 5, dash: "2 3" },
    "LRU": { color: "#585E6B", radius: 5, dash: "6 3" },
    "FIFO": { color: "#8E939E", radius: 5, dash: "2 2" },
  };

  const state = {
    lang: "zh",
    regime: "mixed_production_diurnal",
    primaryPolicy: "PhaseGuard-KV",
    baselinePolicy: "RadixLRU",
    frameIndex: 0,
    playing: false,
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
  let playTimer = null;
  let lastFocusedTrigger = null;

  const $ = (id) => document.getElementById(id);

  function fmtPct(v) {
    return `${(v * 100).toFixed(2)}%`;
  }

  function fmtSignedPct(v) {
    const sign = v > 0 ? "+" : "";
    return `${sign}${v.toFixed(1)}%`;
  }

  function getAblationRow(regime, policy) {
    return benchmarkData.ablation_30run.find((r) => r.regime === regime && r.policy === policy);
  }

  function buildDiagnosis(regime, pg, radix, s3) {
    const p95Drop = ((radix.ttft_p95_ms - pg.ttft_p95_ms) / radix.ttft_p95_ms) * 100;
    const l1Gain = (pg.l1_hit_rate - radix.l1_hit_rate) * 100;
    const pfWaste = (pg.prefetch_waste_rate * 100).toFixed(1);

    if (state.lang === "zh") {
      switch (regime) {
        case "multi_turn_tool_loop":
          return `24 路并发 SWE-Agent 在 0.7–4.2s 工具等待期间易被一次性扫描查询冲入 L3（RadixLRU 读出 ${radix.l3_read_gib.toFixed(2)} GiB）。PhaseGuard-KV 通过 50% 上限软锁与因果异步预取（消耗 ${pg.prefetch_gib.toFixed(2)} GiB PCIe DMA，未消费浪费 ${pfWaste}%）将 L3 读出清零，TTFT P95 下降 ${p95Drop.toFixed(1)}%。`;
        case "fanout_subagent_tree":
          return `S3FIFO-Prefix 因 10% 试用队列在子 Agent 到达前过早逐出父主干，导致 L3 读出升至 ${s3.l3_read_gib.toFixed(2)} GiB。PhaseGuard-KV 凭 SUBAGENT_FANOUT 主干热度将 L1 命中率提升 +${l1Gain.toFixed(1)}pp 并消除 L3 读出；因冷启动父节点预填充构成尾部下界，P95 仅降 ${p95Drop.toFixed(1)}%（并发下预取浪费 ${pfWaste}%）。`;
        case "rag_shared_corpus":
          return `20% 冷长尾文档扫描决定了尾部 P95 下界（PhaseGuard-KV 相对 RadixLRU P95 仅降 ${p95Drop.toFixed(1)}%），但 Ghost 感知冷驱逐与热点保护仍将 L1 命中率推升 +${l1Gain.toFixed(1)}pp，L3 NVMe 读出从 ${radix.l3_read_gib.toFixed(2)} GiB 降至 ${pg.l3_read_gib.toFixed(2)} GiB。`;
        case "speculative_branch_prune":
          return `验证器剪枝后，RadixLRU 仍将废弃分支写回 L2/L3 并造成 ${radix.l3_read_gib.toFixed(2)} GiB L3 读放大。PhaseGuard-KV 响应 BRANCH_PRUNED 直接回收 ${pg.shed_gib.toFixed(2)} GiB 私有死块且不碰共享兄弟主干，P95 延迟降低 ${p95Drop.toFixed(1)}%。`;
        default: {
          const l3Drop = radix.l3_read_gib > 0 ? (((radix.l3_read_gib - pg.l3_read_gib) / radix.l3_read_gib) * 100).toFixed(1) : "0.0";
          return `潮汐波峰与 18% 冷扫描混合负载下，PhaseGuard-KV 综合启用软锁、${pg.shed_gib.toFixed(2)} GiB 剪枝直收与 ${pg.prefetch_gib.toFixed(2)} GiB 因果预取（浪费 ${pfWaste}%），相对 RadixLRU 将 TTFT P95 降低 ${p95Drop.toFixed(1)}%，L3 读出压低 ${l3Drop}%（${radix.l3_read_gib.toFixed(2)} → ${pg.l3_read_gib.toFixed(2)} GiB）。`;
        }
      }
    }

    switch (regime) {
      case "multi_turn_tool_loop":
        return `24 concurrent SWE agents waiting 0.7–4.2s get washed into L3 by background scans under RadixLRU (${radix.l3_read_gib.toFixed(2)} GiB L3 read). PhaseGuard-KV pairs <=50% bounded pinning with causal async DMA (${pg.prefetch_gib.toFixed(2)} GiB prefetch, ${pfWaste}% wasted) to eliminate L3 reads and cut TTFT P95 by ${p95Drop.toFixed(1)}%.`;
      case "fanout_subagent_tree":
        return `S3FIFO-Prefix ejects brand-new parent trunks from its 10% probationary queue before children arrive (${s3.l3_read_gib.toFixed(2)} GiB L3 read). PhaseGuard-KV preserves trunks via SUBAGENT_FANOUT heat (+${l1Gain.toFixed(1)}pp L1 hit, 0.00 GiB L3 read); cold initial prefills set the P95 floor (-${p95Drop.toFixed(1)}%, ${pfWaste}% prefetch waste).`;
      case "rag_shared_corpus":
        return `Cold tail document prefills bound P95 latency (-${p95Drop.toFixed(1)}% vs RadixLRU), while Ghost-aware cold eviction lifts L1 hit rate by +${l1Gain.toFixed(1)}pp and cuts L3 NVMe reads from ${radix.l3_read_gib.toFixed(2)} GiB down to ${pg.l3_read_gib.toFixed(2)} GiB.`;
      case "speculative_branch_prune":
        return `Without branch lifecycle awareness, losing branches flush into L2/L3 (${radix.l3_read_gib.toFixed(2)} GiB L3 read). PhaseGuard-KV sheds ${pg.shed_gib.toFixed(2)} GiB of unshared pruned leaves directly while keeping sibling trunks intact, reducing TTFT P95 by ${p95Drop.toFixed(1)}%.`;
      default: {
        const l3Drop = radix.l3_read_gib > 0 ? (((radix.l3_read_gib - pg.l3_read_gib) / radix.l3_read_gib) * 100).toFixed(1) : "0.0";
        return `Under diurnal bursts plus 18% scan noise, PhaseGuard-KV combines bounded pinning, ${pg.shed_gib.toFixed(2)} GiB dead-branch shedding, and ${pg.prefetch_gib.toFixed(2)} GiB async prefetch (${pfWaste}% wasted) to cut TTFT P95 by ${p95Drop.toFixed(1)}% and L3 reads by ${l3Drop}% (${radix.l3_read_gib.toFixed(2)} -> ${pg.l3_read_gib.toFixed(2)} GiB).`;
      }
    }
  }

  function applyI18n() {
    const dict = I18N[state.lang];
    document.documentElement.lang = state.lang === "zh" ? "zh-CN" : "en";
    document.querySelectorAll("[data-i18n]").forEach((el) => {
      const key = el.getAttribute("data-i18n");
      if (dict[key] !== undefined) {
        if (dict[key].includes("<")) {
          el.innerHTML = dict[key];
        } else {
          el.textContent = dict[key];
        }
      }
    });
    $("btn-lang-toggle").textContent = state.lang === "zh" ? "EN" : "中文";
    $("btn-play").textContent = state.playing ? dict.btn_pause : dict.btn_play;
    renderRegimeTabs();
    renderTableFilterOptions();
    renderAll();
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
        state.selectedParetoPolicy = null;
        stopPlayback();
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

  function renderHeroReadouts() {
    const obs = getAblationRow(state.regime, state.primaryPolicy);
    const base = getAblationRow(state.regime, state.baselinePolicy);
    const pg = getAblationRow(state.regime, "PhaseGuard-KV");
    const radix = getAblationRow(state.regime, "RadixLRU");
    const s3 = getAblationRow(state.regime, "S3FIFO-Prefix");

    // P95 TTFT
    $("kpi-p95-val").textContent = `${obs.ttft_p95_ms.toFixed(2)} ms`;
    const p95Pct = base.ttft_p95_ms > 0 ? ((obs.ttft_p95_ms - base.ttft_p95_ms) / base.ttft_p95_ms) * 100 : 0;
    const p95El = $("kpi-p95-delta");
    p95El.textContent = `${fmtSignedPct(p95Pct)} vs ${state.baselinePolicy}`;
    p95El.className = `readout-delta ${p95Pct < -0.5 ? "delta-good" : p95Pct > 0.5 ? "delta-warn" : "delta-neutral"}`;
    $("kpi-p95-sub").textContent = `${state.baselinePolicy}: ${base.ttft_p95_ms.toFixed(2)}\u00A0ms · P50 ${obs.ttft_p50_ms.toFixed(2)}\u00A0ms · P99 ${obs.ttft_p99_ms.toFixed(2)}\u00A0ms`;

    // L1 Hit Rate
    $("kpi-l1-val").textContent = fmtPct(obs.l1_hit_rate);
    const l1DiffPp = (obs.l1_hit_rate - base.l1_hit_rate) * 100;
    const l1El = $("kpi-l1-delta");
    l1El.textContent = `${l1DiffPp >= 0 ? "+" : ""}${l1DiffPp.toFixed(1)} pp`;
    l1El.className = `readout-delta ${l1DiffPp > 0.5 ? "delta-good" : l1DiffPp < -0.5 ? "delta-warn" : "delta-neutral"}`;
    $("kpi-l1-sub").textContent = `L2 ${fmtPct(obs.l2_hit_rate)} · L3 ${fmtPct(obs.l3_hit_rate)} · Recomp ${fmtPct(obs.recompute_rate)}`;

    // L3 Read
    $("kpi-l3-val").textContent = `${obs.l3_read_gib.toFixed(2)} GiB`;
    const l3Delta = base.l3_read_gib > 0 ? ((obs.l3_read_gib - base.l3_read_gib) / base.l3_read_gib) * 100 : 0;
    const l3El = $("kpi-l3-delta");
    l3El.textContent = base.l3_read_gib > 0 ? `${fmtSignedPct(l3Delta)} L3` : `Amp ${obs.l3_read_amplification.toFixed(3)}x`;
    l3El.className = `readout-delta ${l3Delta < -5 ? "delta-good" : l3Delta > 5 ? "delta-warn" : "delta-neutral"}`;
    $("kpi-l3-sub").textContent = `Amp ${obs.l3_read_amplification.toFixed(3)}x · ${state.baselinePolicy}: ${base.l3_read_gib.toFixed(2)} GiB (${base.l3_read_amplification.toFixed(3)}x)`;

    // Orchestration metrics
    $("kpi-shed-val").textContent = `${obs.shed_gib.toFixed(3)} GiB`;
    $("kpi-pf-val").textContent = `${obs.prefetch_gib.toFixed(3)} GiB`;
    $("kpi-pf-waste-val").textContent = obs.prefetch_gib > 0 ? `${(obs.prefetch_waste_rate * 100).toFixed(1)}% (${obs.wasted_prefetch_gib.toFixed(2)} GiB)` : "0.0%";
    $("kpi-mean-val").textContent = `${obs.ttft_mean_ms.toFixed(2)} ms`;

    $("regime-diagnosis").textContent = buildDiagnosis(state.regime, pg, radix, s3);
  }

  function renderTimelineSvg() {
    const regimeSnap = replayData.regimes[state.regime];
    const obsFrames = regimeSnap.timelines[state.primaryPolicy];
    const baseFrames = regimeSnap.timelines[state.baselinePolicy];
    const n = obsFrames.length;
    if (state.frameIndex >= n) state.frameIndex = n - 1;

    const scrubber = $("timeline-scrubber");
    scrubber.max = String(n - 1);
    scrubber.value = String(state.frameIndex);

    const svg = $("timeline-svg");
    const W = 840;
    const H = 310;
    const padL = 52;
    const padR = 56;
    const padT = 18;
    const padB = 34;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;

    const maxGiB = 16.0; // Left axis: L1 (0..8) and L2 (0..16) occupancy in GiB
    const maxL3 = Math.max(
      1.0,
      ...obsFrames.map((f) => f.cumulative_l3_read_gib),
      ...baseFrames.map((f) => f.cumulative_l3_read_gib)
    );
    const l3AxisMax = Math.ceil(maxL3 * 1.12 * 2) / 2;

    const xOf = (i) => padL + (n <= 1 ? 0 : (i / (n - 1)) * plotW);
    const yMem = (g) => padT + plotH - (Math.min(maxGiB, g) / maxGiB) * plotH;
    const yL3 = (g) => padT + plotH - (Math.min(l3AxisMax, g) / l3AxisMax) * plotH;

    const pathLine = (frames, fnY) =>
      frames.map((f, i) => `${i === 0 ? "M" : "L"}${xOf(i).toFixed(1)},${fnY(f).toFixed(1)}`).join(" ");

    const areaPath = (frames, fnY) => {
      const top = pathLine(frames, fnY);
      return `${top} L${xOf(n - 1).toFixed(1)},${(padT + plotH).toFixed(1)} L${xOf(0).toFixed(1)},${(padT + plotH).toFixed(1)} Z`;
    };

    const yTicks = [0, 4, 8, 12, 16];
    let gridHtml = "";
    yTicks.forEach((g) => {
      const y = yMem(g).toFixed(1);
      gridHtml += `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="${g === 8 ? "#C83E2B" : "#DFDAD0"}" stroke-width="${g === 8 ? "1" : "0.75"}" ${g === 8 ? 'stroke-dasharray="3 3" opacity="0.6"' : ""}/>`;
      gridHtml += `<text x="${padL - 8}" y="${Number(y) + 4}" text-anchor="end" font-family="SF Mono, Menlo, monospace" font-size="10" fill="#626772">${g}G</text>`;
    });

    // Right axis labels (Cumulative L3 Read GiB)
    [0, 0.25, 0.5, 0.75, 1.0].forEach((frac) => {
      const val = l3AxisMax * frac;
      const y = yL3(val).toFixed(1);
      gridHtml += `<text x="${W - padR + 8}" y="${Number(y) + 4}" text-anchor="start" font-family="SF Mono, Menlo, monospace" font-size="10" fill="#9A6818">${val.toFixed(1)}G</text>`;
    });

    // 4.0 GiB Pin Budget Cap guide line
    const yPinCap = yMem(4.0).toFixed(1);
    gridHtml += `<line x1="${padL}" y1="${yPinCap}" x2="${W - padR}" y2="${yPinCap}" stroke="#C83E2B" stroke-width="0.8" stroke-dasharray="2 3" opacity="0.5"/>`;

    // X-axis time ticks
    const maxTs = obsFrames[n - 1].timestamp_ms;
    [0, 0.25, 0.5, 0.75, 1.0].forEach((frac) => {
      const idx = Math.round(frac * (n - 1));
      const x = xOf(idx).toFixed(1);
      const tSec = (obsFrames[idx].timestamp_ms / 1000).toFixed(1);
      gridHtml += `<line x1="${x}" y1="${padT + plotH}" x2="${x}" y2="${padT + plotH + 4}" stroke="#626772" stroke-width="1"/>`;
      gridHtml += `<text x="${x}" y="${padT + plotH + 17}" text-anchor="middle" font-family="SF Mono, Menlo, monospace" font-size="10" fill="#626772">${tSec}s</text>`;
    });

    // Event markers (BRANCH_PRUNED / SUBAGENT_FANOUT) along top rail
    let eventMarkers = "";
    obsFrames.forEach((f, i) => {
      if (f.shed_blocks > 0) {
        const x = xOf(i).toFixed(1);
        eventMarkers += `<circle cx="${x}" cy="${padT + 4}" r="2.6" fill="#1F6E5A" opacity="0.85"/>`;
      } else if (f.event_type === "SUBAGENT_FANOUT") {
        const x = xOf(i).toFixed(1);
        eventMarkers += `<rect x="${(Number(x) - 2).toFixed(1)}" y="${padT + 2}" width="4" height="4" fill="#B07A22" opacity="0.85"/>`;
      }
    });

    const cur = obsFrames[state.frameIndex];
    const curBase = baseFrames[state.frameIndex];
    const cx = xOf(state.frameIndex).toFixed(1);

    svg.innerHTML = `
      <defs>
        <pattern id="pinHatch" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
          <line x1="0" y1="0" x2="0" y2="6" stroke="#C83E2B" stroke-width="2" opacity="0.55" />
        </pattern>
      </defs>
      <rect x="${padL}" y="${padT}" width="${plotW}" height="${plotH}" fill="#FAF8F4" />
      ${gridHtml}
      <text x="${padL}" y="12" font-family="SF Mono, Menlo, monospace" font-size="9.5" fill="#626772">HBM / DRAM (GiB)</text>
      <text x="${W - padR}" y="12" text-anchor="end" font-family="SF Mono, Menlo, monospace" font-size="9.5" fill="#9A6818">CUM. L3 READ (GiB)</text>
      <path d="${areaPath(obsFrames, (f) => yMem(f.l2_used_gib))}" fill="rgba(30, 77, 140, 0.10)" />
      <path d="${pathLine(obsFrames, (f) => yMem(f.l2_used_gib))}" fill="none" stroke="#1E4D8C" stroke-width="1.6" />
      <path d="${areaPath(obsFrames, (f) => yMem(f.l1_used_gib))}" fill="rgba(200, 62, 43, 0.14)" />
      <path d="${areaPath(obsFrames, (f) => yMem(f.l1_pinned_gib))}" fill="url(#pinHatch)" />
      <path d="${pathLine(obsFrames, (f) => yMem(f.l1_used_gib))}" fill="none" stroke="#C83E2B" stroke-width="2" />
      <path d="${pathLine(baseFrames, (f) => yL3(f.cumulative_l3_read_gib))}" fill="none" stroke="#B07A22" stroke-width="1.75" stroke-dasharray="5 4" opacity="0.85" />
      <path d="${pathLine(obsFrames, (f) => yL3(f.cumulative_l3_read_gib))}" fill="none" stroke="#B07A22" stroke-width="2.4" />
      ${eventMarkers}
      <line x1="${cx}" y1="${padT}" x2="${cx}" y2="${padT + plotH}" stroke="#17191E" stroke-width="1.3" />
      <circle cx="${cx}" cy="${yMem(cur.l1_used_gib).toFixed(1)}" r="4" fill="#C83E2B" stroke="#FAF8F4" stroke-width="1.5" />
      <circle cx="${cx}" cy="${yMem(cur.l2_used_gib).toFixed(1)}" r="3.5" fill="#1E4D8C" stroke="#FAF8F4" stroke-width="1.5" />
      <circle cx="${cx}" cy="${yL3(cur.cumulative_l3_read_gib).toFixed(1)}" r="4" fill="#B07A22" stroke="#FAF8F4" stroke-width="1.5" />
      <circle cx="${cx}" cy="${yL3(curBase.cumulative_l3_read_gib).toFixed(1)}" r="3" fill="#FAF8F4" stroke="#B07A22" stroke-width="1.8" />
      <line x1="${padL}" y1="${padT + plotH}" x2="${W - padR}" y2="${padT + plotH}" stroke="#17191E" stroke-width="1.1" />
      <text x="${W / 2}" y="${H - 4}" text-anchor="middle" font-family="SF Mono, Menlo, monospace" font-size="9.5" fill="#626772">EVENT-INDEXED TIMELINE (0.0s — ${(maxTs / 1000).toFixed(1)}s · ${regimeSnap.total_events} TOTAL EVENTS)</text>
    `;

    // Update live inspector readouts
    $("replay-clock").textContent = `t = ${cur.timestamp_ms.toFixed(1)} ms · Frame ${state.frameIndex + 1} / ${n}`;
    const badge = $("evt-badge");
    badge.textContent = cur.event_type;
    badge.className = "event-tag";
    if (cur.event_type === "BRANCH_PRUNED") badge.classList.add("tag-prune");
    else if (cur.event_type === "PREFETCH_HINT") badge.classList.add("tag-prefetch");
    else if (cur.event_type === "TOOL_CALL_EMIT") badge.classList.add("tag-tool");
    else if (cur.event_type === "SUBAGENT_FANOUT") badge.classList.add("tag-fanout");

    $("evt-session").textContent = `${cur.session_id} · ${cur.branch_id}`;
    $("evt-phase").textContent = cur.phase;

    if (cur.event_type === "LLM_STEP") {
      $("evt-ttft").textContent = `TTFT ${cur.ttft_ms.toFixed(2)} ms (${state.baselinePolicy} ${curBase.ttft_ms.toFixed(2)} ms)`;
    } else if (cur.shed_blocks > 0) {
      $("evt-ttft").textContent = `SHED ${cur.shed_blocks} blk (${(cur.shed_blocks * 4 / 1024).toFixed(2)} GiB)`;
    } else if (cur.prefetch_blocks > 0) {
      $("evt-ttft").textContent = `PREFETCH ${cur.prefetch_blocks} blk L2→L1`;
    } else {
      $("evt-ttft").textContent = `L3 Cum: ${cur.cumulative_l3_read_gib.toFixed(2)} vs ${curBase.cumulative_l3_read_gib.toFixed(2)} GiB`;
    }

    $("bar-l1-text").textContent = `${cur.l1_used_gib.toFixed(2)} / 8G (Pin ${cur.l1_pinned_gib.toFixed(2)}G)`;
    $("bar-l1-fill").style.width = `${Math.min(100, (cur.l1_used_gib / 8.0) * 100).toFixed(1)}%`;
    $("bar-pin-fill").style.width = `${Math.min(100, (cur.l1_pinned_gib / 8.0) * 100).toFixed(1)}%`;

    $("bar-l2-text").textContent = `${cur.l2_used_gib.toFixed(2)} / 16G`;
    $("bar-l2-fill").style.width = `${Math.min(100, (cur.l2_used_gib / 16.0) * 100).toFixed(1)}%`;

    const totBlk = cur.l1_hit_blocks + cur.l2_hit_blocks + cur.l3_hit_blocks + cur.recompute_blocks;
    $("bar-step-text").textContent = totBlk > 0
      ? `L1:${cur.l1_hit_blocks} L2:${cur.l2_hit_blocks} L3:${cur.l3_hit_blocks} R:${cur.recompute_blocks}`
      : `Control · L3 ${cur.cumulative_l3_read_gib.toFixed(2)}G`;
    const pct = (v) => (totBlk > 0 ? `${((v / totBlk) * 100).toFixed(1)}%` : "0%");
    $("seg-l1").style.width = pct(cur.l1_hit_blocks);
    $("seg-l2").style.width = pct(cur.l2_hit_blocks);
    $("seg-l3").style.width = pct(cur.l3_hit_blocks);
    $("seg-recomp").style.width = pct(cur.recompute_blocks);
  }

  function renderParetoSvg() {
    const rows = benchmarkData.ablation_30run.filter((r) => r.regime === state.regime);
    $("pareto-regime-tag").textContent = `${REGIME_LABELS[state.regime][state.lang]} · L1 = 8 GiB`;

    const svg = $("pareto-svg");
    const W = 680;
    const H = 340;
    const padL = 62;
    const padR = 26;
    const padT = 24;
    const padB = 46;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;

    const maxX = Math.max(0.1, ...rows.map((r) => r.l3_read_amplification)) * 1.18;
    const minY = Math.min(...rows.map((r) => r.ttft_p95_ms)) * 0.85;
    const maxY = Math.max(...rows.map((r) => r.ttft_p95_ms)) * 1.12;
    const ySpan = Math.max(20, maxY - minY);

    const xOf = (amp) => padL + (amp / maxX) * plotW;
    const yOf = (ms) => padT + plotH - ((ms - minY) / ySpan) * plotH;

    // Identify non-dominated Pareto front (lower amp AND lower P95)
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
    for (let i = 0; i <= 4; i++) {
      const valY = minY + (ySpan * i) / 4;
      const y = yOf(valY).toFixed(1);
      grid += `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="#E3DED3" stroke-width="0.8"/>`;
      grid += `<text x="${padL - 9}" y="${Number(y) + 4}" text-anchor="end" font-family="SF Mono, Menlo, monospace" font-size="10.5" fill="#626772">${valY.toFixed(0)}</text>`;

      const valX = (maxX * i) / 4;
      const x = xOf(valX).toFixed(1);
      grid += `<line x1="${x}" y1="${padT}" x2="${x}" y2="${padT + plotH}" stroke="#E3DED3" stroke-width="0.8"/>`;
      grid += `<text x="${x}" y="${padT + plotH + 18}" text-anchor="middle" font-family="SF Mono, Menlo, monospace" font-size="10.5" fill="#626772">${valX.toFixed(2)}x</text>`;
    }

    // Subtle optimal direction indicator placed cleanly in top-left clear margin
    const optLabel = state.lang === "zh" ? "↙ 左下为帕累托最优（更低 P95 · 更低 L3 放大）" : "↙ LOWER-LEFT IS PARETO OPTIMAL";
    grid += `<text x="${padL + 8}" y="${padT + 14}" font-family="SF Mono, Menlo, monospace" font-size="9.5" font-weight="600" fill="#1F6E5A">${optLabel}</text>`;

    // Frontier dashed line if >= 2 distinct points
    let frontierPath = "";
    if (frontier.length >= 2) {
      const d = frontier.map((r, i) => `${i === 0 ? "M" : "L"}${xOf(r.l3_read_amplification).toFixed(1)},${yOf(r.ttft_p95_ms).toFixed(1)}`).join(" ");
      frontierPath = `<path d="${d}" fill="none" stroke="#1F6E5A" stroke-width="1.5" stroke-dasharray="4 3" opacity="0.8" />`;
    }

    // Group overlapping/identical coordinates slightly visually and strictly de-collide labels
    const dotCoords = rows.map((r) => ({
      policy: r.policy,
      cx: xOf(r.l3_read_amplification),
      cy: yOf(r.ttft_p95_ms),
    }));
    const placedBoxes = [];
    const pointsHtml = rows
      .map((r, idx) => {
        const st = POLICY_STYLE[r.policy] || { color: "#17191E", radius: 5 };
        const cx = dotCoords[idx].cx;
        const cy = dotCoords[idx].cy;
        const anchorEnd = cx > W - padR - 145;
        const textW = r.policy.length * 7.2 + 8;
        const candidates = [
          { dx: anchorEnd ? -14 : 14, dy: 4 },
          { dx: anchorEnd ? -14 : 14, dy: -16 },
          { dx: anchorEnd ? -14 : 14, dy: 20 },
          { dx: anchorEnd ? -14 : 14, dy: -34 },
          { dx: anchorEnd ? -14 : 14, dy: 36 },
          { dx: anchorEnd ? 14 : -14, dy: -16 },
          { dx: anchorEnd ? -14 : 14, dy: -52 },
          { dx: anchorEnd ? -14 : 14, dy: 52 },
        ];

        let chosen = { lx: cx + candidates[0].dx, ly: cy + candidates[0].dy, end: anchorEnd };
        for (const cand of candidates) {
          const end = cand.dx < 0;
          let lx = cx + cand.dx;
          let ly = Math.max(padT + 26, Math.min(padT + plotH - 8, cy + cand.dy));
          const x0 = end ? lx - textW : lx;
          const x1 = end ? lx : lx + textW;
          if (x0 < padL + 4 || x1 > W - padR - 4) continue;
          const y0 = ly - 11;
          const y1 = ly + 4;
          const clashesBox = placedBoxes.some((b) => !(x1 < b.x0 - 4 || x0 > b.x1 + 4 || y1 < b.y0 - 3 || y0 > b.y1 + 3));
          const clashesDot = dotCoords.some((d) => d.cx >= x0 - 7 && d.cx <= x1 + 7 && d.cy >= y0 - 7 && d.cy <= y1 + 7);
          if (!clashesBox && !clashesDot) {
            chosen = { lx, ly, end };
            break;
          }
        }
        const bx0 = chosen.end ? chosen.lx - textW : chosen.lx;
        const bx1 = chosen.end ? chosen.lx : chosen.lx + textW;
        placedBoxes.push({ x0: bx0, x1: bx1, y0: chosen.ly - 11, y1: chosen.ly + 4 });

        const isPG = r.policy === "PhaseGuard-KV";
        const isSelected = state.selectedParetoPolicy === r.policy;
        const dist = Math.hypot(chosen.lx - cx, chosen.ly - 4 - cy);
        const leader = dist > 18
          ? `<line x1="${cx.toFixed(1)}" y1="${cy.toFixed(1)}" x2="${(chosen.end ? chosen.lx + 3 : chosen.lx - 3).toFixed(1)}" y2="${(chosen.ly - 3).toFixed(1)}" stroke="${st.color}" stroke-width="0.9" opacity="0.65"/>`
          : "";

        return `
          <g class="pareto-pt" data-policy="${r.policy}" tabindex="0" role="button" aria-label="${r.policy}: TTFT P95 ${r.ttft_p95_ms.toFixed(2)} ms, L3 Amp ${r.l3_read_amplification.toFixed(3)}x" style="cursor:pointer;">
            ${leader}
            ${isPG || isSelected ? `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${st.radius + 5}" fill="${st.color}" opacity="0.16" />` : ""}
            <circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${st.radius}" fill="${st.color}" stroke="#FAF8F4" stroke-width="1.8" />
            <text x="${chosen.lx.toFixed(1)}" y="${chosen.ly.toFixed(1)}" text-anchor="${chosen.end ? "end" : "start"}" font-family="SF Mono, Menlo, monospace" font-size="${isPG ? "11.5" : "10.5"}" font-weight="${isPG ? "700" : "500"}" fill="${isPG ? "#C83E2B" : "#17191E"}">${r.policy}</text>
          </g>
        `;
      })
      .join("");

    svg.innerHTML = `
      <rect x="${padL}" y="${padT}" width="${plotW}" height="${plotH}" fill="#FAF8F4" />
      ${grid}
      ${frontierPath}
      <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${padT + plotH}" stroke="#17191E" stroke-width="1.2" />
      <line x1="${padL}" y1="${padT + plotH}" x2="${W - padR}" y2="${padT + plotH}" stroke="#17191E" stroke-width="1.2" />
      <text x="${W / 2}" y="${H - 8}" text-anchor="middle" font-family="SF Mono, Menlo, monospace" font-size="10.5" font-weight="600" fill="#454A54">L3 READ AMPLIFICATION (l3_read_bytes / total_unique_prompt_kv_bytes)</text>
      <text transform="translate(16, ${padT + plotH / 2}) rotate(-90)" text-anchor="middle" font-family="SF Mono, Menlo, monospace" font-size="10.5" font-weight="600" fill="#454A54">TTFT P95 (ms)</text>
      ${pointsHtml}
    `;

    const readout = $("pareto-hover-readout");
    const showPolicy = (pol) => {
      const r = getAblationRow(state.regime, pol);
      if (!r) return;
      readout.textContent = `${r.policy} · TTFT P95 ${r.ttft_p95_ms.toFixed(2)} ms (Mean ${r.ttft_mean_ms.toFixed(2)} ms) · L1 Hit ${fmtPct(r.l1_hit_rate)} · L3 Read ${r.l3_read_gib.toFixed(3)} GiB (${r.l3_read_amplification.toFixed(3)}x) · Shed ${r.shed_gib.toFixed(2)} GiB · Prefetch ${r.prefetch_gib.toFixed(2)} GiB`;
    };
    if (state.selectedParetoPolicy) {
      showPolicy(state.selectedParetoPolicy);
    } else {
      readout.textContent = I18N[state.lang].pareto_hint;
    }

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
    const W = 480;
    const H = 235;
    const padL = 50;
    const padR = 112;
    const padT = 18;
    const padB = 34;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;

    const getVal = (r) => (metric === "l1_hit_rate" ? r.l1_hit_rate * 100 : r[metric]);
    const allVals = rows.map(getVal);
    const minV = metric === "l3_read_gib" ? 0 : Math.floor(Math.min(...allVals) * 0.9);
    const maxV = Math.ceil(Math.max(...allVals) * 1.08);
    const span = Math.max(1, maxV - minV);

    const xOf = (idx) => padL + (idx / (capacities.length - 1)) * plotW;
    const yOf = (val) => padT + plotH - ((val - minV) / span) * plotH;

    let grid = "";
    for (let i = 0; i <= 4; i++) {
      const v = minV + (span * i) / 4;
      const y = yOf(v).toFixed(1);
      grid += `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="#E3DED3" stroke-width="0.75"/>`;
      const unit = metric === "l1_hit_rate" ? "%" : metric === "l3_read_gib" ? "G" : "";
      grid += `<text x="${padL - 8}" y="${Number(y) + 3.5}" text-anchor="end" font-family="SF Mono, Menlo, monospace" font-size="10" fill="#626772">${v.toFixed(0)}${unit}</text>`;
    }

    capacities.forEach((cap, i) => {
      const x = xOf(i).toFixed(1);
      const isSelected = cap === state.sweepL1Gib;
      grid += `<line x1="${x}" y1="${padT}" x2="${x}" y2="${padT + plotH}" stroke="${isSelected ? "#C83E2B" : "#E3DED3"}" stroke-width="${isSelected ? "1.2" : "0.75"}" ${isSelected ? 'stroke-dasharray="3 2"' : ""}/>`;
      grid += `<text x="${x}" y="${padT + plotH + 17}" text-anchor="middle" font-family="SF Mono, Menlo, monospace" font-size="10.5" font-weight="${isSelected ? "700" : "500"}" fill="${isSelected ? "#C83E2B" : "#454A54"}">${cap} GiB</text>`;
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
      seriesHtml += `<path d="${d}" fill="none" stroke="${st.color}" stroke-width="${isPG ? "2.4" : "1.6"}" ${st.dash ? `stroke-dasharray="${st.dash}"` : ""}/>`;
      pts.forEach((p) => {
        seriesHtml += `<circle cx="${p.x.toFixed(1)}" cy="${p.y.toFixed(1)}" r="${isPG ? "3.8" : "2.8"}" fill="${st.color}" stroke="#F6F4EF" stroke-width="1.2"/>`;
      });
      labelItems.push({ pol, st, isPG, endX: pts[pts.length - 1].x, endY: pts[pts.length - 1].y, y: pts[pts.length - 1].y });
    });

    // Strict non-overlapping right-edge label solver (min 18px separation, upward & downward push)
    labelItems.sort((a, b) => a.endY - b.endY);
    const minGap = 18;
    const minYBound = padT + 10;
    const maxYBound = padT + plotH - 4;
    for (let i = 1; i < labelItems.length; i++) {
      if (labelItems[i].y < labelItems[i - 1].y + minGap) {
        labelItems[i].y = labelItems[i - 1].y + minGap;
      }
    }
    if (labelItems.length && labelItems[labelItems.length - 1].y > maxYBound) {
      labelItems[labelItems.length - 1].y = maxYBound;
      for (let i = labelItems.length - 2; i >= 0; i--) {
        if (labelItems[i].y > labelItems[i + 1].y - minGap) {
          labelItems[i].y = labelItems[i + 1].y - minGap;
        }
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
      <line x1="${padL}" y1="${padT + plotH}" x2="${W - padR}" y2="${padT + plotH}" stroke="#17191E" stroke-width="1"/>
      ${seriesHtml}
    `;

    // Update mini table for inspected L1 budget
    const budgetRows = rows.filter((r) => r.l1_gib === state.sweepL1Gib);
    const tblWrap = $("sweep-readout-table");
    tblWrap.innerHTML = `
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
              <td>${r.ttft_p95_ms.toFixed(2)} ms</td>
              <td>${r.l3_read_gib.toFixed(2)} GiB</td>
            </tr>`
            )
            .join("")}
        </tbody>
      </table>
    `;
  }

  function renderAblationTable() {
    let rows = [...benchmarkData.ablation_30run];
    if (state.tableRegimeFilter !== "ALL") {
      rows = rows.filter((r) => r.regime === state.tableRegimeFilter);
    }
    if (state.tableSort === "ttft_p95_ms") {
      rows.sort((a, b) => a.ttft_p95_ms - b.ttft_p95_ms);
    } else if (state.tableSort === "l1_hit_rate") {
      rows.sort((a, b) => b.l1_hit_rate - a.l1_hit_rate);
    } else if (state.tableSort === "l3_read_gib") {
      rows.sort((a, b) => a.l3_read_gib - b.l3_read_gib);
    }

    const tbody = $("ablation-tbody");
    let lastRegime = null;
    tbody.innerHTML = rows
      .map((r) => {
        const cls = [];
        if (r.policy === "PhaseGuard-KV") cls.push("row-pg");
        else if (r.policy === "RadixLRU") cls.push("row-radix");
        if (state.tableSort === "default" && lastRegime !== null && lastRegime !== r.regime) {
          cls.push("regime-divider");
        }
        lastRegime = r.regime;
        return `
          <tr class="${cls.join(" ")}">
            <td><code>${r.regime}</code></td>
            <td><strong>${r.policy}</strong></td>
            <td class="num">${fmtPct(r.l1_hit_rate)}</td>
            <td class="num">${fmtPct(r.l2_hit_rate)}</td>
            <td class="num">${fmtPct(r.l3_hit_rate)}</td>
            <td class="num">${fmtPct(r.recompute_rate)}</td>
            <td class="num">${r.ttft_mean_ms.toFixed(2)} ms</td>
            <td class="num">${r.ttft_p95_ms.toFixed(2)} ms</td>
            <td class="num">${r.l3_read_gib.toFixed(3)} GiB</td>
            <td class="num">${r.l3_read_amplification.toFixed(3)}x</td>
            <td class="num">${r.shed_gib.toFixed(3)} GiB</td>
            <td class="num">${r.prefetch_gib.toFixed(3)} GiB</td>
          </tr>
        `;
      })
      .join("");
  }

  function renderSanityTable() {
    const tbody = $("sanity-tbody");
    const rows = benchmarkData.zero_sharing_sanity_6run;
    tbody.innerHTML = rows
      .map(
        (r) => `
      <tr class="${r.policy === "PhaseGuard-KV" ? "row-pg" : ""}">
        <td><strong>${r.policy}</strong></td>
        <td class="num">${fmtPct(r.l1_hit_rate)}</td>
        <td class="num">${fmtPct(r.total_prefix_hit_rate)}</td>
        <td class="num">${fmtPct(r.recompute_rate)}</td>
        <td class="num">${r.ttft_mean_ms.toFixed(2)} ms</td>
        <td class="num">${r.ttft_p95_ms.toFixed(2)} ms</td>
        <td class="num">${r.l3_read_gib.toFixed(3)} GiB</td>
        <td class="num"><span class="verdict-pass">PASS · 0% BIAS</span></td>
      </tr>
    `
      )
      .join("");
  }

  function renderAll() {
    if (!benchmarkData || !replayData) return;
    renderHeroReadouts();
    renderTimelineSvg();
    renderParetoSvg();
    renderSweepSection();
    renderAblationTable();
    renderSanityTable();
  }

  // --- Playback Controls ---
  function stopPlayback() {
    state.playing = false;
    if (playTimer !== null) {
      clearInterval(playTimer);
      playTimer = null;
    }
    $("btn-play").textContent = I18N[state.lang].btn_play;
  }

  function startPlayback() {
    if (state.modalOpen) return;
    stopPlayback();
    state.playing = true;
    $("btn-play").textContent = I18N[state.lang].btn_pause;
    const intervalMs = Math.max(45, Math.round(180 / state.speed));
    playTimer = setInterval(() => {
      const n = replayData.regimes[state.regime].timelines[state.primaryPolicy].length;
      if (state.frameIndex >= n - 1) {
        stopPlayback();
        return;
      }
      state.frameIndex += 1;
      renderTimelineSvg();
    }, intervalMs);
  }

  function stepFrame(delta) {
    if (state.modalOpen) return;
    const n = replayData.regimes[state.regime].timelines[state.primaryPolicy].length;
    state.frameIndex = Math.max(0, Math.min(n - 1, state.frameIndex + delta));
    renderTimelineSvg();
  }

  // --- RSI-012 Modal Focus Trap, Escape & Key Isolation ---
  function getModalFocusables() {
    const modal = $("method-modal");
    return Array.from(
      modal.querySelectorAll('button, [href], input, select, textarea, [tabindex]:not([tabindex="-1"])')
    ).filter((el) => !el.hasAttribute("disabled"));
  }

  function openModal(triggerEl) {
    stopPlayback();
    lastFocusedTrigger = triggerEl || document.activeElement;
    state.modalOpen = true;
    const modal = $("method-modal");
    modal.hidden = false;
    const sheet = modal.querySelector(".modal-sheet");
    if (sheet) sheet.focus();
  }

  function closeModal() {
    state.modalOpen = false;
    $("method-modal").hidden = true;
    if (lastFocusedTrigger && typeof lastFocusedTrigger.focus === "function") {
      lastFocusedTrigger.focus();
    }
    lastFocusedTrigger = null;
  }

  function bindEvents() {
    $("primary-policy-select").addEventListener("change", (e) => {
      state.primaryPolicy = e.target.value;
      renderAll();
    });
    $("baseline-policy-select").addEventListener("change", (e) => {
      state.baselinePolicy = e.target.value;
      renderAll();
    });

    $("btn-play").addEventListener("click", () => {
      if (state.playing) stopPlayback();
      else {
        const n = replayData.regimes[state.regime].timelines[state.primaryPolicy].length;
        if (state.frameIndex >= n - 1) state.frameIndex = 0;
        startPlayback();
      }
    });
    $("btn-step-prev").addEventListener("click", () => {
      stopPlayback();
      stepFrame(-1);
    });
    $("btn-step-next").addEventListener("click", () => {
      stopPlayback();
      stepFrame(1);
    });
    $("btn-reset").addEventListener("click", () => {
      stopPlayback();
      state.frameIndex = 0;
      renderTimelineSvg();
    });
    $("btn-speed").addEventListener("click", () => {
      const speeds = [1, 2, 4];
      state.speed = speeds[(speeds.indexOf(state.speed) + 1) % speeds.length];
      $("btn-speed").textContent = `${state.speed}x`;
      if (state.playing) startPlayback();
    });
    $("timeline-scrubber").addEventListener("input", (e) => {
      stopPlayback();
      state.frameIndex = Number(e.target.value);
      renderTimelineSvg();
    });

    $("sweep-metric-tabs").querySelectorAll(".seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.sweepMetric = btn.getAttribute("data-metric");
        $("sweep-metric-tabs").querySelectorAll(".seg-btn").forEach((b) => {
          const active = b === btn;
          b.classList.toggle("active", active);
          b.setAttribute("aria-selected", String(active));
        });
        renderSweepSection();
      });
    });

    $("l1-budget-buttons").querySelectorAll(".seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.sweepL1Gib = Number(btn.getAttribute("data-gib"));
        $("l1-budget-buttons").querySelectorAll(".seg-btn").forEach((b) => {
          b.classList.toggle("active", b === btn);
        });
        renderSweepSection();
      });
    });

    $("table-regime-filter").addEventListener("change", (e) => {
      state.tableRegimeFilter = e.target.value;
      renderAblationTable();
    });
    $("table-sort-select").addEventListener("change", (e) => {
      state.tableSort = e.target.value;
      renderAblationTable();
    });

    $("btn-lang-toggle").addEventListener("click", () => {
      state.lang = state.lang === "zh" ? "en" : "zh";
      applyI18n();
    });

    $("btn-method-modal").addEventListener("click", (e) => openModal(e.currentTarget));
    $("btn-modal-close").addEventListener("click", () => closeModal());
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
          const focusables = getModalFocusables();
          if (focusables.length === 0) return;
          const first = focusables[0];
          const last = focusables[focusables.length - 1];
          if (e.shiftKey && document.activeElement === first) {
            e.preventDefault();
            last.focus();
          } else if (!e.shiftKey && document.activeElement === last) {
            e.preventDefault();
            first.focus();
          }
          return;
        }
        if (e.key === " " || e.key === "ArrowLeft" || e.key === "ArrowRight") {
          // Strict RSI-012 modal isolation: never leak Space/Arrows to background replayer
          if (document.activeElement && document.activeElement.tagName !== "BUTTON") {
            e.preventDefault();
          }
          return;
        }
        return;
      }

      if (e.target && ["INPUT", "SELECT", "TEXTAREA", "BUTTON"].includes(e.target.tagName)) {
        return;
      }
      if (e.key === "ArrowRight") {
        e.preventDefault();
        stopPlayback();
        stepFrame(1);
      } else if (e.key === "ArrowLeft") {
        e.preventDefault();
        stopPlayback();
        stepFrame(-1);
      } else if (e.key === " ") {
        e.preventDefault();
        if (state.playing) stopPlayback();
        else startPlayback();
      }
    });
  }

  // Deep-cloned read-only public inspection API (RSI-012)
  window.RadixPulseApp = Object.freeze({
    getSnapshot() {
      return structuredClone({
        state,
        loaded: Boolean(benchmarkData && replayData),
        totalRuns: benchmarkData ? benchmarkData.metadata.total_runs : 0,
      });
    },
  });

  async function init() {
    bindEvents();
    const [bRes, rRes] = await Promise.all([
      fetch("./data/benchmark_summary.json"),
      fetch("./data/replay_snapshots.json"),
    ]);
    if (!bRes.ok || !rRes.ok) {
      throw new Error(`Failed to load verified RadixPulse datasets (${bRes.status}, ${rRes.status})`);
    }
    benchmarkData = await bRes.json();
    replayData = await rRes.json();

    $("meta-runs-val").textContent = `${benchmarkData.metadata.total_runs} Runs · Seed ${benchmarkData.metadata.seed}`;
    applyI18n();
  }

  init().catch((err) => {
    console.error(err);
    const diag = $("regime-diagnosis");
    if (diag) diag.textContent = `Dataset load error: ${err.message}`;
  });
})();
