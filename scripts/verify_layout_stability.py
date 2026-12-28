#!/usr/bin/env python3
"""Playwright 5-viewport zero-jitter, pixel-alignment, zero-clipping & visual-evidence verifier for RadixPulse v4.2."""

from __future__ import annotations

import argparse
import http.server
import json
import os
import pathlib
import shutil
import socketserver
import threading
import time
from typing import Any

from playwright.sync_api import Page, sync_playwright


def _resolve_chrome_bin() -> str | None:
    env_bin = os.environ.get("CHROME_BIN")
    if env_bin and pathlib.Path(env_bin).exists():
        return env_bin
    mac_chrome = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
    if pathlib.Path(mac_chrome).exists():
        return mac_chrome
    for name in ("google-chrome", "chromium", "chromium-browser"):
        found = shutil.which(name)
        if found:
            return found
    return None


CHROME_BIN = _resolve_chrome_bin()

VIEWPORTS = [
    ("1440x900", 1440, 900),
    ("1280x720", 1280, 720),
    ("1280x800", 1280, 800),
    ("1024x768", 1024, 768),
    ("375x812", 375, 812),
]

JITTER_SELECTORS = [
    ".viewport-header",
    ".vh-row-top",
    ".vh-right",
    "#scenario-fingerprint-bar",
    "#causal-narrator-bar",
    "#evt-badge",
    "#evt-session",
    "#replay-clock",
    "#race-canvas-wrap",
    ".race-bars-strip",
    ".workbench-nav",
    ".panel-head-scope",
    ".panel-signal-bar",
    "#timeline-svg-wrap",
    ".step-breakdown-bar",
    ".seg-progress",
    "#bar-step-text",
    ".telemetry-rail",
    ".panel-head-pareto",
    ".panel-foot",
    ".sweep-rail",
]


def start_static_server(root: pathlib.Path) -> tuple[socketserver.TCPServer, int]:
    class QuietServer(socketserver.TCPServer):
        allow_reuse_address = True

    class QuietHandler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(root), **kwargs)

        def log_message(self, format, *args):
            return

    srv = QuietServer(("127.0.0.1", 0), QuietHandler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, port


def measure_boxes(page: Page, selectors: list[str]) -> dict[str, list[float]]:
    return page.evaluate(
        """(sels) => {
          const out = {};
          const sy = window.scrollY;
          const sx = window.scrollX;
          for (const s of sels) {
            const el = document.querySelector(s);
            if (!el) continue;
            const b = el.getBoundingClientRect();
            if (b.width === 0 && b.height === 0) continue;
            out[s] = [b.top + sy, b.left + sx, b.width, b.height];
          }
          document.querySelectorAll('#live-race-bars .race-lane').forEach((el, idx) => {
            const b = el.getBoundingClientRect();
            out[`.race-lane[${idx}]`] = [b.top + sy, b.left + sx, b.width, b.height];
          });
          return out;
        }""",
        selectors,
    )


def find_event_frames(page: Page) -> dict[str, Any]:
    return page.evaluate(
        """async () => {
          const resp = await fetch('data/replay_snapshots.json');
          const d = await resp.json();
          const reg = d.regimes.mixed_production_diurnal;
          const frames = reg.timelines['PhaseGuard-KV'];
          const byType = {};
          let ttftFrame = null;
          let shedFrame = null;
          let prefetchFrame = null;
          frames.forEach((f, idx) => {
            if (!byType[f.event_type]) byType[f.event_type] = idx;
            if (ttftFrame === null && f.event_type === 'LLM_STEP' && (f.ttft_ms || 0) > 100 && idx > 30) {
              ttftFrame = idx;
            }
            if (shedFrame === null && (f.shed_blocks || 0) > 0) {
              shedFrame = idx;
            }
            if (prefetchFrame === null && (f.prefetch_blocks || 0) > 0) {
              prefetchFrame = idx;
            }
          });
          return {
            total: frames.length,
            eventTypes: Object.keys(byType).sort(),
            byType,
            ttftFrame: ttftFrame ?? 10,
            shedFrame: shedFrame ?? 20,
            prefetchFrame: prefetchFrame ?? 5,
          };
        }"""
    )


def check_alignment_and_clipping(page: Page, vw: int) -> dict[str, Any]:
    return page.evaluate(
        """(vw) => {
          const docOverflow = document.documentElement.scrollWidth - window.innerWidth;
          const shell = document.querySelector('.console-shell');
          const cs = getComputedStyle(shell);
          const sr = shell.getBoundingClientRect();
          const innerLeft = sr.left + parseFloat(cs.paddingLeft);
          const innerRight = sr.right - parseFloat(cs.paddingRight);

          const fullWidthTargets = [
            ['top-bar', '.top-bar'],
            ['hero-kpi-row', '.hero-kpi-row'],
            ['control-deck', '.control-deck'],
            ['race-viewport', '.race-viewport'],
            ['workbench-nav', '.workbench-nav'],
            ['sandbox-grid', '#panel-sandbox:not([hidden]) .sandbox-grid'],
            ['gpu-evict-block', '#panel-realgpu:not([hidden]) #gpu-evict-block'],
            ['core-mechanisms-block', '#panel-realgpu:not([hidden]) #core-mechanisms-block'],
            ['gpu-cal-block', '#panel-realgpu:not([hidden]) #gpu-cal-block'],
            ['next-step-bridge', '#panel-realgpu:not([hidden]) .next-step-bridge'],
            ['scope-grid', '#panel-scope:not([hidden]) .scope-grid'],
            ['analysis-grid', '#panel-scope:not([hidden]) .analysis-grid'],
            ['mooncake-strip', '#panel-ledger:not([hidden]) #subpanel-ablation:not([hidden]) .mooncake-strip'],
            ['footer', '.console-footer'],
          ];

          const edgeAlignment = {};
          let maxEdgeErrorPx = 0;
          for (const [name, sel] of fullWidthTargets) {
            const el = document.querySelector(sel);
            if (!el) continue;
            const r = el.getBoundingClientRect();
            if (r.width === 0 || r.height === 0) continue;
            const dL = Math.abs(r.left - innerLeft);
            const dR = Math.abs(r.right - innerRight);
            edgeAlignment[name] = {
              left_err: Number(dL.toFixed(2)),
              right_err: Number(dR.toFixed(2)),
              width: Number(r.width.toFixed(1)),
            };
            maxEdgeErrorPx = Math.max(maxEdgeErrorPx, dL, dR);
          }

          // Top & bottom column baseline alignment on desktop (> 1120px)
          const baselineDiffs = {};
          const sandboxVisible = document.querySelector('#panel-sandbox:not([hidden])');
          if (vw > 1120 && sandboxVisible) {
            const sbL = sandboxVisible.querySelector('.sandbox-grid .sandbox-controls').getBoundingClientRect();
            const sbR = sandboxVisible.querySelector('.sandbox-grid .sandbox-output').getBoundingClientRect();
            baselineDiffs.sandbox_top_diff = Number(Math.abs(sbL.top - sbR.top).toFixed(2));
            baselineDiffs.sandbox_bottom_diff = Number(Math.abs(sbL.bottom - sbR.bottom).toFixed(2));
          }
          const scopeVisible = document.querySelector('#panel-scope:not([hidden])');
          if (vw > 1120 && scopeVisible) {
            const b2L = scopeVisible.querySelector('.scope-grid .instrument-panel').getBoundingClientRect();
            const b2R = scopeVisible.querySelector('.scope-grid .telemetry-rail').getBoundingClientRect();
            baselineDiffs.band02_top_diff = Number(Math.abs(b2L.top - b2R.top).toFixed(2));
            baselineDiffs.band02_bottom_diff = Number(Math.abs(b2L.bottom - b2R.bottom).toFixed(2));

            const b3L = scopeVisible.querySelector('.analysis-grid .instrument-panel').getBoundingClientRect();
            const b3R = scopeVisible.querySelector('.analysis-grid .sweep-rail').getBoundingClientRect();
            baselineDiffs.band03_top_diff = Number(Math.abs(b3L.top - b3R.top).toFixed(2));
            baselineDiffs.band03_bottom_diff = Number(Math.abs(b3L.bottom - b3R.bottom).toFixed(2));
          }

          // Check clipping / horizontal overflow on visible text & UI containers
          const clipped = [];
          const checkSels = [
            '.band-head', '.band-note', '.hero-kpi-card', '.vh-title', '#scenario-fingerprint-bar', '#causal-narrator-bar', '#evt-badge', '#evt-session', '#replay-clock',
            '.panel-head', '#evt-ttft', '#bar-step-text', '.mc-cell', '.mc-pol', '.mc-val', '.mc-sub',
            '.lane-p95', '.lane-meta', '.top-bar', '.console-select', '.inversion-meter', '.sb-card', '.sb-physics-footer', '.mech-card',
          ];
          const measureCanvas = document.createElement('canvas');
          const mCtx = measureCanvas.getContext('2d');
          for (const sel of checkSels) {
            document.querySelectorAll(sel).forEach((el) => {
              const r = el.getBoundingClientRect();
              if (r.width === 0 || r.height === 0) return;
              if (r.right > window.innerWidth + 0.5) {
                clipped.push({ sel, reason: 'viewport_right_overflow', right: Number(r.right.toFixed(1)), vw: window.innerWidth, text: (el.value || el.innerText || '').slice(0, 48) });
              }
              if (el.tagName === 'SELECT') {
                const opt = el.options[el.selectedIndex];
                const labelText = opt ? opt.text : '';
                const cs = getComputedStyle(el);
                mCtx.font = `${cs.fontWeight} ${cs.fontSize} ${cs.fontFamily}`;
                const textW = mCtx.measureText(labelText).width;
                const padL = parseFloat(cs.paddingLeft) || 0;
                const padR = parseFloat(cs.paddingRight) || 0;
                const neededW = textW + padL + Math.max(padR, 22);
                if (neededW > el.clientWidth + 1.5) {
                  clipped.push({
                    sel,
                    reason: 'select_option_text_clipped',
                    neededW: Number(neededW.toFixed(1)),
                    clientW: el.clientWidth,
                    text: labelText.slice(0, 48),
                  });
                }
              } else if (el.scrollWidth > el.clientWidth + 1) {
                clipped.push({ sel, reason: 'scrollWidth_gt_clientWidth', sw: el.scrollWidth, cw: el.clientWidth, text: el.innerText.slice(0, 48) });
              }
            });
          }

          return {
            docOverflowPx: docOverflow,
            innerLeft: Number(innerLeft.toFixed(2)),
            innerRight: Number(innerRight.toFixed(2)),
            maxEdgeErrorPx: Number(maxEdgeErrorPx.toFixed(2)),
            edgeAlignment,
            baselineDiffs,
            clippedCount: clipped.length,
            clipped,
          };
        }""",
        vw,
    )


def verify_viewport(
    browser,
    url: str,
    label: str,
    vw: int,
    vh: int,
    out_dir: pathlib.Path,
    prefix: str,
    capture_shots: bool,
) -> dict[str, Any]:
    console_errors: list[str] = []
    page_errors: list[str] = []

    ctx = browser.new_context(viewport={"width": vw, "height": vh}, device_scale_factor=2 if vw >= 1280 else 1)
    page = ctx.new_page()
    page.on("console", lambda m: console_errors.append(m.text) if m.type == "error" else None)
    page.on("pageerror", lambda e: page_errors.append(str(e)))

    page.goto(url, wait_until="networkidle", timeout=30000)
    page.wait_for_function("() => window.RadixPulseApp && window.RadixPulseApp.getSnapshot().loaded === true")
    time.sleep(0.25)

    # Confirm landing frame is non-0% dramatic crisis divergence!
    landing_frame_idx = page.evaluate("() => window.RadixPulseApp.getSnapshot().state.frameIndex")

    evt_info = find_event_frames(page)

    # Switch to Scope tab during jitter testing so BOTH Hero AND Scope/Pareto boxes are measured together!
    page.evaluate("() => window.RadixPulseApp.setTab('scope')")
    time.sleep(0.1)

    # 1) Measure jitter during LIVE auto-playback (continuous RAF)
    page.evaluate("() => { window.RadixPulseApp.setSpeed(2); window.RadixPulseApp.setPlaying(true); }")
    live_samples: list[dict[str, list[float]]] = []
    for _ in range(25):
        live_samples.append(measure_boxes(page, JITTER_SELECTORS))
        time.sleep(0.08)

    # 2) Measure jitter across ALL 150 frames in default scenario
    page.evaluate("() => window.RadixPulseApp.setPlaying(false)")
    step_samples: list[dict[str, list[float]]] = []
    seen_event_types: set[str] = set()
    for fi in range(evt_info["total"]):
        page.evaluate(f"() => window.RadixPulseApp.setFrame({fi})")
        et = page.locator("#evt-badge").inner_text().strip()
        seen_event_types.add(et)
        step_samples.append(measure_boxes(page, JITTER_SELECTORS))

    # Hover every Pareto point (zero .panel-foot jump!)
    pareto_samples: list[dict[str, list[float]]] = []
    pareto_pts = page.locator("#pareto-svg .pareto-pt")
    for idx in range(pareto_pts.count()):
        pareto_pts.nth(idx).locator("circle").last.hover()
        pareto_samples.append(measure_boxes(page, [".panel-foot", ".analysis-grid"]))

    # Play/pause & speed button toggles must not shift transport scrubber
    scrubber_samples: list[dict[str, list[float]]] = []
    for _ in range(4):
        scrubber_samples.append(measure_boxes(page, [".scrubber-container", ".transport-row"]))
        page.locator("#btn-play").click()
        page.locator("#btn-speed").click()
    page.evaluate("() => { window.RadixPulseApp.setPlaying(false); window.RadixPulseApp.setSpeed(1); }")

    # Verify zero Pareto label overlaps across all 5 regimes on desktop 1440x900
    pareto_label_overlaps: list[dict[str, Any]] = []
    if vw == 1440:
        regimes = [
            "mixed_production_diurnal",
            "multi_turn_tool_loop",
            "fanout_subagent_tree",
            "rag_shared_corpus",
            "speculative_branch_prune",
        ]
        for reg_name in regimes:
            page.evaluate(f"() => window.RadixPulseApp.setRegime('{reg_name}')")
            overlaps = page.evaluate(
                """() => {
                  const texts = Array.from(document.querySelectorAll('#pareto-svg .pareto-pt text')).map((el) => {
                    const r = el.getBoundingClientRect();
                    return { label: el.textContent, x0: r.left, x1: r.right, y0: r.top, y1: r.bottom };
                  });
                  const hits = [];
                  for (let i = 0; i < texts.length; i++) {
                    for (let j = i + 1; j < texts.length; j++) {
                      const a = texts[i], b = texts[j];
                      if (!(a.x1 <= b.x0 || a.x0 >= b.x1 || a.y1 <= b.y0 || a.y0 >= b.y1)) {
                        hits.push([a.label, b.label]);
                      }
                    }
                  }
                  return hits;
                }"""
            )
            if overlaps:
                pareto_label_overlaps.append({"regime": reg_name, "overlaps": overlaps})
        page.evaluate("() => window.RadixPulseApp.setRegime('mixed_production_diurnal')")

    def compute_max_drift(samples: list[dict[str, list[float]]]) -> tuple[float, dict[str, dict[str, float]]]:
        keys = list(samples[0].keys()) if samples else []
        per_sel: dict[str, dict[str, float]] = {}
        global_max = 0.0
        for k in keys:
            vals = [s[k] for s in samples if k in s]
            if not vals:
                continue
            d = [max(v[i] for v in vals) - min(v[i] for v in vals) for i in range(4)]
            m = max(d)
            global_max = max(global_max, m)
            per_sel[k] = {
                "top": round(d[0], 3),
                "left": round(d[1], 3),
                "width": round(d[2], 3),
                "height": round(d[3], 3),
                "max": round(m, 3),
            }
        return round(global_max, 3), per_sel

    all_frame_samples = live_samples + step_samples
    max_frame_drift, frame_drifts = compute_max_drift(all_frame_samples)
    max_pareto_drift, _ = compute_max_drift(pareto_samples)
    max_transport_drift, _ = compute_max_drift(scrubber_samples)

    # Check alignment & clipping across ALL 4 tabs in ZH + EN!
    tab_checks_zh: dict[str, Any] = {}
    for tk in ("realgpu", "sandbox", "scope", "ledger"):
        page.evaluate(f"() => {{ window.RadixPulseApp.setTab('{tk}'); window.RadixPulseApp.setFrame({evt_info['ttftFrame']}); }}")
        time.sleep(0.06)
        tab_checks_zh[tk] = check_alignment_and_clipping(page, vw)

    # EN mode jitter & alignment across default RealGPU + Sandbox + Scope
    page.locator("#btn-lang-toggle").click()
    time.sleep(0.08)
    page.evaluate("() => window.RadixPulseApp.setTab('scope')")
    en_samples = []
    for fi in range(0, evt_info["total"], 5):
        page.evaluate(f"() => window.RadixPulseApp.setFrame({fi})")
        en_samples.append(measure_boxes(page, JITTER_SELECTORS))
    max_en_drift, _ = compute_max_drift(en_samples)
    align_scope_en = check_alignment_and_clipping(page, vw)
    page.evaluate("() => window.RadixPulseApp.setTab('realgpu')")
    align_realgpu_en = check_alignment_and_clipping(page, vw)
    page.evaluate("() => window.RadixPulseApp.setTab('sandbox')")
    align_sandbox_en = check_alignment_and_clipping(page, vw)

    # Switch back to ZH for screenshots
    page.locator("#btn-lang-toggle").click()
    time.sleep(0.08)

    shots: dict[str, str] = {}
    if capture_shots:
        shot_dir = out_dir
        shot_dir.mkdir(parents=True, exist_ok=True)
        # Restore dramatic crisis landing frame & default Tab 01 (realgpu) for Hero capture
        page.evaluate(f"""() => {{
          window.RadixPulseApp.stopGuidedStory();
          window.RadixPulseApp.setPlaying(false);
          window.RadixPulseApp.setTab('realgpu');
          window.RadixPulseApp.resetSandboxA100();
          window.RadixPulseApp.setFrame({landing_frame_idx});
          for (let i = 0; i < 6; i++) window.RadixPulseApp.stepVisualClock(33.333);
          document.activeElement && document.activeElement.blur();
          window.scrollTo(0, 0);
        }}""")
        time.sleep(0.12)

        if vw == 1440:
            p_hero = shot_dir / f"{prefix}_{label}_01_hero_fold.png"
            page.screenshot(path=str(p_hero), full_page=False)
            shots["hero_fold"] = str(p_hero)

            # Guided Story Beat 1/3 -> Beat 2/3 -> Beat 3/3 (capture Beat 3 showing emerald spotlight + bridge CTA, or Beat 1)
            page.evaluate("""() => {
              window.RadixPulseApp.setGuidedBeat(3);
              for (let i = 0; i < 4; i++) window.RadixPulseApp.stepVisualClock(33.333);
              document.activeElement && document.activeElement.blur();
              window.scrollTo(0, 0);
            }""")
            time.sleep(0.12)
            p_guided = shot_dir / f"{prefix}_{label}_02_guided_beat.png"
            page.screenshot(path=str(p_guided), full_page=False)
            shots["guided_beat"] = str(p_guided)
            page.evaluate("() => window.RadixPulseApp.stopGuidedStory()")

            # Tab 01: Real A100 + vLLM Eviction Proof + 3 Core Mechanisms Strip
            sb_y = page.evaluate("() => Math.max(0, Math.floor(document.querySelector('#workbench-tabs').getBoundingClientRect().top + window.scrollY - 8))")
            page.evaluate(f"() => {{ window.RadixPulseApp.setTab('realgpu'); window.scrollTo(0, {sb_y}); }}")
            time.sleep(0.12)
            p_gpu = shot_dir / f"{prefix}_{label}_03_tab1_realgpu_mech.png"
            page.screenshot(path=str(p_gpu), full_page=False)
            shots["tab1_realgpu_mech"] = str(p_gpu)

            # Tab 02: Interactive Physics Sandbox (Exact calibrated 3.8x slow-disk alert + strict equal-height bottom!)
            page.evaluate(f"() => {{ window.RadixPulseApp.setTab('sandbox'); window.RadixPulseApp.resetSandboxA100(); window.scrollTo(0, {sb_y}); }}")
            time.sleep(0.12)
            p_sb = shot_dir / f"{prefix}_{label}_04_tab2_sandbox.png"
            page.screenshot(path=str(p_sb), full_page=False)
            shots["tab2_sandbox"] = str(p_sb)

            # All 5 Workload Regimes at signature frames (proving unmistakable visual differentiation!)
            for r_idx, reg_key in enumerate([
                "multi_turn_tool_loop",
                "fanout_subagent_tree",
                "rag_shared_corpus",
                "speculative_branch_prune",
                "mixed_production_diurnal",
            ], start=5):
                page.evaluate(f"""() => {{
                  window.RadixPulseApp.setPlaying(false);
                  window.RadixPulseApp.setRegime('{reg_key}');
                  for (let i = 0; i < 6; i++) window.RadixPulseApp.stepVisualClock(33.333);
                  document.activeElement && document.activeElement.blur();
                  window.scrollTo(0, 0);
                }}""")
                time.sleep(0.10)
                p_reg = shot_dir / f"{prefix}_{label}_{r_idx:02d}_regime_{reg_key}.png"
                page.screenshot(path=str(p_reg), full_page=False)
                shots[f"regime_{reg_key}"] = str(p_reg)
        elif vw == 1280 and vh == 720:
            p_hero_720 = shot_dir / f"{prefix}_{label}_01_hero_fold.png"
            page.screenshot(path=str(p_hero_720), full_page=False)
            shots["hero_fold_1280x720"] = str(p_hero_720)
            sb_y_720 = page.evaluate("() => Math.max(0, Math.floor(document.querySelector('#panel-sandbox').getBoundingClientRect().top + window.scrollY - 12))")
            page.evaluate("() => { window.RadixPulseApp.setTab('sandbox'); window.RadixPulseApp.resetSandboxA100(); }")
            time.sleep(0.08)
            sb_y_720 = page.evaluate("() => Math.max(0, Math.floor(document.querySelector('#panel-sandbox').getBoundingClientRect().top + window.scrollY - 8))")
            page.evaluate(f"() => window.scrollTo(0, {sb_y_720})")
            time.sleep(0.10)
            p_sb_720 = shot_dir / f"{prefix}_{label}_02_tab2_sandbox.png"
            page.screenshot(path=str(p_sb_720), full_page=False)
            shots["tab2_sandbox_1280x720"] = str(p_sb_720)
        elif vw == 375:
            p_fold = shot_dir / f"{prefix}_{label}_01_mobile_fold.png"
            page.screenshot(path=str(p_fold), full_page=False)
            shots["mobile_fold"] = str(p_fold)

    ctx.close()

    return {
        "viewport": label,
        "landing_frame_idx": landing_frame_idx,
        "frames_sampled": len(all_frame_samples),
        "event_types_covered": sorted(seen_event_types),
        "max_frame_drift_px": max_frame_drift,
        "max_en_frame_drift_px": max_en_drift,
        "max_pareto_hover_drift_px": max_pareto_drift,
        "max_transport_toggle_drift_px": max_transport_drift,
        "pareto_label_overlaps": pareto_label_overlaps,
        "frame_drifts_nonzero": {k: v for k, v in frame_drifts.items() if v["max"] > 0.0},
        "tab_checks_zh": tab_checks_zh,
        "align_scope_en": align_scope_en,
        "align_realgpu_en": align_realgpu_en,
        "align_sandbox_en": align_sandbox_en,
        "console_errors": console_errors,
        "page_errors": page_errors,
        "screenshots": shots,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", type=str, default=None)
    parser.add_argument("--web-dir", type=pathlib.Path, default=pathlib.Path("web"))
    parser.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("../qc_evidence/v42_release"))
    parser.add_argument("--prefix", type=str, default="local")
    parser.add_argument("--no-shots", action="store_true")
    args = parser.parse_args()

    srv = None
    try:
        if args.url:
            target = args.url
        else:
            srv, port = start_static_server(args.web_dir.resolve())
            target = f"http://127.0.0.1:{port}/index.html"

        results: dict[str, Any] = {"url": target, "prefix": args.prefix, "viewports": {}}
        failures: list[str] = []

        with sync_playwright() as p:
            launch_kwargs = {"headless": True}
            if CHROME_BIN:
                launch_kwargs["executable_path"] = CHROME_BIN
            browser = p.chromium.launch(**launch_kwargs)
            for label, vw, vh in VIEWPORTS:
                res = verify_viewport(browser, target, label, vw, vh, args.out_dir.resolve(), args.prefix, not args.no_shots)
                results["viewports"][label] = res

                if res["console_errors"] or res["page_errors"]:
                    failures.append(f"[{label}] errors: console={res['console_errors']} page={res['page_errors']}")
                if res["landing_frame_idx"] <= 0:
                    failures.append(f"[{label}] Dead 0.0% landing frame! landing_frame_idx={res['landing_frame_idx']}")
                if res["max_frame_drift_px"] > 0.5:
                    failures.append(f"[{label}] ZH frame drift {res['max_frame_drift_px']}px > 0.5px: {res['frame_drifts_nonzero']}")
                if res["max_en_frame_drift_px"] > 0.5:
                    failures.append(f"[{label}] EN frame drift {res['max_en_frame_drift_px']}px > 0.5px")
                if res["max_pareto_hover_drift_px"] > 0.5:
                    failures.append(f"[{label}] Pareto hover drift {res['max_pareto_hover_drift_px']}px > 0.5px")
                if res["max_transport_toggle_drift_px"] > 0.5:
                    failures.append(f"[{label}] Transport toggle drift {res['max_transport_toggle_drift_px']}px > 0.5px")
                if res.get("pareto_label_overlaps"):
                    failures.append(f"[{label}] Pareto label overlaps: {res['pareto_label_overlaps']}")

                all_checks = [(f"ZH_{tk}", al) for tk, al in res["tab_checks_zh"].items()] + [
                    ("EN_scope", res["align_scope_en"]),
                    ("EN_realgpu", res["align_realgpu_en"]),
                    ("EN_sandbox", res["align_sandbox_en"]),
                ]
                max_edge = 0.0
                max_ov = 0
                tot_clip = 0
                for tag, al in all_checks:
                    max_edge = max(max_edge, al["maxEdgeErrorPx"])
                    max_ov = max(max_ov, al["docOverflowPx"])
                    tot_clip += al["clippedCount"]
                    if al["docOverflowPx"] > 0:
                        failures.append(f"[{label}/{tag}] docOverflow={al['docOverflowPx']}px")
                    if al["maxEdgeErrorPx"] > 1.0:
                        failures.append(f"[{label}/{tag}] maxEdgeError={al['maxEdgeErrorPx']}px: {al['edgeAlignment']}")
                    if al["clippedCount"] > 0:
                        failures.append(f"[{label}/{tag}] clipped={al['clipped']}")
                    for bk, bv in al["baselineDiffs"].items():
                        limit_px = 2.0 if bk == "sandbox_bottom_diff" else 1.0
                        if bv > limit_px:
                            failures.append(f"[{label}/{tag}] baseline {bk}={bv}px > {limit_px}px")

                print(
                    f"[{label}] landing_frame={res['landing_frame_idx']} frames={res['frames_sampled']} "
                    f"max_drift_zh={res['max_frame_drift_px']}px max_drift_en={res['max_en_frame_drift_px']}px "
                    f"edge_err={max_edge}px overflow={max_ov}px clipped={tot_clip}"
                )
            browser.close()

        args.out_dir.resolve().mkdir(parents=True, exist_ok=True)
        rep_path = args.out_dir.resolve() / f"{args.prefix}_layout_report.json"
        rep_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Report written -> {rep_path}")

        if failures:
            print("\nFAILED HARD GATES:")
            for f in failures:
                print("  -", f)
            return 1
        print("\nALL HARD GATES PASSED WITH 0 VIOLATIONS!")
        return 0
    finally:
        if srv is not None:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    raise SystemExit(main())
