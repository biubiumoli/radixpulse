#!/usr/bin/env python3
"""Playwright E2E + Seat 1B Regression + 30s Desktop/Mobile RAF FPS verifier for RadixPulse v4.2 Web UI."""

from __future__ import annotations

import argparse
import functools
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
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    return srv, port


def measure_raf_fps(page: Page, duration_s: float) -> dict[str, Any]:
    """Measure real continuous requestAnimationFrame intervals while live 60fps race plays."""
    page.evaluate(
        """() => {
          window.RadixPulseApp.setExternalClockMode(false);
          window.RadixPulseApp.setPlaying(true);
        }"""
    )
    duration_ms = int(duration_s * 1000)
    stats = page.evaluate(
        """(durMs) => new Promise((resolve) => {
          const deltas = [];
          let firstTs = null;
          let prevTs = null;
          function step(ts) {
            if (firstTs === null) {
              firstTs = ts;
              prevTs = ts;
            } else {
              deltas.push(ts - prevTs);
              prevTs = ts;
            }
            if (ts - firstTs >= durMs) {
              const sorted = [...deltas].sort((a, b) => a - b);
              const n = sorted.length;
              const sum = deltas.reduce((a, b) => a + b, 0);
              const elapsedS = (ts - firstTs) / 1000;
              const pct = (q) => n ? sorted[Math.min(n - 1, Math.floor(q * (n - 1)))] : 0;
              const drop25 = deltas.filter((d) => d > 25.0).length;
              const drop33 = deltas.filter((d) => d > 33.33).length;
              resolve({
                frames: n,
                elapsed_s: Number(elapsedS.toFixed(3)),
                avg_fps: Number((n / Math.max(0.001, elapsedS)).toFixed(2)),
                mean_frame_ms: Number((sum / Math.max(1, n)).toFixed(2)),
                p50_frame_ms: Number(pct(0.50).toFixed(2)),
                p95_frame_ms: Number(pct(0.95).toFixed(2)),
                max_frame_ms: Number((n ? sorted[n - 1] : 0).toFixed(2)),
                dropped_over_25ms_pct: Number(((drop25 / Math.max(1, n)) * 100).toFixed(2)),
                dropped_over_33ms_pct: Number(((drop33 / Math.max(1, n)) * 100).toFixed(2)),
              });
              return;
            }
            requestAnimationFrame(step);
          }
          requestAnimationFrame(step);
        })""",
        duration_ms,
    )
    return stats


def run_edge_case_regressions(browser, url: str) -> dict[str, str]:
    """Seat 1B P0/P1/P2 automated regressions using Playwright route interception."""
    results: dict[str, str] = {}
    reg_errors: list[str] = []

    # 1. P0-01: Injected zero-sharing sanity violation MUST show FAIL · LEAK DETECTED (never hardcoded PASS!)
    ctx1 = browser.new_context(viewport={"width": 1440, "height": 900}, device_scale_factor=1)
    p1 = ctx1.new_page()
    p1.on("pageerror", lambda e: reg_errors.append(f"[reg1] {e}"))
    p1.on("console", lambda m: reg_errors.append(f"[reg1] {m.text}") if m.type == "error" else None)

    def mutate_sanity(route):
        resp = route.fetch()
        data = resp.json()
        data["zero_sharing_sanity_6run"][-1]["l1_hit_rate"] = 0.125
        data["zero_sharing_sanity_6run"][-1]["total_prefix_hit_rate"] = 0.125
        data["zero_sharing_sanity_6run"][-1]["recompute_rate"] = 0.875
        data["zero_sharing_sanity_6run"][-1]["ttft_p95_ms"] = 210.0
        route.fulfill(status=200, content_type="application/json", body=json.dumps(data))

    p1.route("**/data/benchmark_summary.json*", mutate_sanity)
    p1.goto(url, wait_until="networkidle", timeout=30000)
    p1.wait_for_function("() => window.RadixPulseApp && window.RadixPulseApp.getSnapshot().loaded === true")
    p1.evaluate("() => { window.RadixPulseApp.setTab('ledger'); window.RadixPulseApp.setLedgerSubtab('robustness'); }")
    sanity_pill = p1.locator("#meta-sanity-val").inner_text()
    sanity_table = p1.locator("#sanity-tbody").inner_text()
    sanity_desc = p1.locator("#sanity-desc").inner_text()
    assert "FAIL" in sanity_pill and "PASS" not in sanity_pill, f"P0-01 fail: header pill showed {sanity_pill!r}"
    assert "FAIL · LEAK DETECTED" in sanity_table, f"P0-01 fail: table missing FAIL verdict: {sanity_table!r}"
    assert "失败" in sanity_desc or "FAILED" in sanity_desc, f"P0-01 fail: desc missing alert: {sanity_desc!r}"
    assert p1.evaluate("() => window.RadixPulseApp.getSnapshot().sanityStatus") == "FAIL"
    results["P0-01_dynamic_sanity_fail_detection"] = f"PASS (pill={sanity_pill!r})"
    ctx1.close()

    # 2. P1-01 + P1-02 + P1-03 + P1-04: Empty radix_branches, null running_p95_ms, 40.0 GiB L3, null/NaN metrics
    ctx2 = browser.new_context(viewport={"width": 1440, "height": 900}, device_scale_factor=1)
    p2 = ctx2.new_page()
    p2.on("pageerror", lambda e: reg_errors.append(f"[reg2] {e}"))
    p2.on("console", lambda m: reg_errors.append(f"[reg2] {m.text}") if m.type == "error" else None)

    def mutate_replay(route):
        resp = route.fetch()
        data = resp.json()
        reg = data["regimes"]["mixed_production_diurnal"]
        for pol, frames in reg["timelines"].items():
            f0 = frames[0]
            f0["radix_branches"] = []
            f0["running_p95_ms"] = None
            f0["l3_used_gib"] = 40.0
            f0["cumulative_l3_read_gib"] = None if pol == "FIFO" else f0["cumulative_l3_read_gib"]
        route.fulfill(status=200, content_type="application/json", body=json.dumps(data))

    p2.route("**/data/replay_snapshots.json*", mutate_replay)
    p2.goto(url, wait_until="networkidle", timeout=30000)
    p2.wait_for_function("() => window.RadixPulseApp && window.RadixPulseApp.getSnapshot().loaded === true")
    p2.evaluate("() => { document.querySelector('.lanes-disclosure')?.setAttribute('open', ''); window.RadixPulseApp.setPlaying(false); window.RadixPulseApp.setFrame(0); }")
    time.sleep(0.1)
    rstats = p2.evaluate("() => window.RadixPulseApp.getLastRenderStats()")
    lane_p95s = p2.locator("#live-race-bars .lane-p95").all_inner_texts()
    lane_widths = p2.evaluate(
        "() => Array.from(document.querySelectorAll('#live-race-bars .lane-fill')).map(el => el.style.width)"
    )

    assert rstats["leftBranchCount"] == 0 and rstats["rightBranchCount"] == 0, f"P1-01 fail: {rstats}"
    assert rstats["leftIdle"] is True and rstats["rightIdle"] is True, f"P1-01 idle flag fail: {rstats}"
    results["P1-01_empty_radix_no_fabrication"] = "PASS (0 branches, IDLE)"

    assert rstats["leftP95Text"] == "P95 --" and rstats["rightP95Text"] == "P95 --", f"P1-02 chamber fail: {rstats}"
    assert rstats["spineP95DeltaText"] == "--", f"P1-02 spine fail: {rstats}"
    assert all(t.strip() == "--" for t in lane_p95s), f"P1-02 leaderboard leaked summary P95: {lane_p95s}"
    assert all(w in ("0%", "0.0%") for w in lane_widths), f"P1-02 leaderboard bar width non-zero: {lane_widths}"
    results["P1-02_null_running_p95_unified"] = "PASS (all '--', 0% width, zero summary leakage)"

    assert rstats["rightL3DisplayText"] == "40.00 GiB", f"P1-03 fail: L3 clipped to {rstats['rightL3DisplayText']!r}"
    assert abs(rstats["rightL3ActualGib"] - 40.0) < 1e-6 and rstats["rightL3Overflow"] is True, f"P1-03 fail: {rstats}"
    results["P1-03_unclipped_40gib_l3_readout"] = f"PASS (display={rstats['rightL3DisplayText']!r}, scale=36G overflow=True)"
    ctx2.close()

    # 3. P1-05: Invalid RadixPulseApp API inputs rejected without mutating state
    ctx3 = browser.new_context(viewport={"width": 1440, "height": 900}, device_scale_factor=1)
    p3 = ctx3.new_page()
    p3.on("pageerror", lambda e: reg_errors.append(f"[reg3] {e}"))
    p3.on("console", lambda m: reg_errors.append(f"[reg3] {m.text}") if m.type == "error" else None)
    p3.goto(url, wait_until="networkidle", timeout=30000)
    p3.wait_for_function("() => window.RadixPulseApp && window.RadixPulseApp.getSnapshot().loaded === true")
    api_ok = p3.evaluate(
        """() => {
          const app = window.RadixPulseApp;
          app.setPlaying(false);
          app.setFrame(10);
          const before = JSON.stringify(app.getSnapshot().state);
          const results = [
            app.setFrame(NaN),
            app.setFrame(Infinity),
            app.setFrame(-1),
            app.setFrame(99999),
            app.setFrame(3.5),
            app.setFrameIndex('10'),
            app.setSpeed(0),
            app.setSpeed(-2),
            app.setSpeed(NaN),
            app.setSpeed(Infinity),
            app.setBaseline('NON_EXISTENT'),
            app.setPrimary('NON_EXISTENT'),
            app.setRegime('NON_EXISTENT'),
            app.setWorkload('NON_EXISTENT'),
            app.setRegime('constructor'),
            app.setRegime('toString'),
            app.setWorkload('__proto__'),
            app.setBaseline('constructor'),
            app.setPrimary('toString'),
            app.setPlaying('true'),
            app.setGuidedBeat(0),
            app.setGuidedBeat(4),
            app.setGuidedBeat(1.5),
            app.setGuidedBeat('2'),
            app.stepVisualClock(-10),
            app.stepVisualClock(NaN),
          ];
          const after = JSON.stringify(app.getSnapshot().state);
          return results.every((r) => r === false) && before === after;
        }"""
    )
    assert api_ok, "P1-05 / S1B-P1-02 fail: Invalid RadixPulseApp API call (incl. prototype keys) mutated state or returned true"
    results["P1-05_S1B-P1-02_api_strict_and_prototype_guards"] = "PASS (26 invalid/prototype calls rejected, zero mutation)"

    # S1B-P2-01: Backward / non-consecutive frame jump MUST clear stale particles, callouts, and stallFlash!
    jump_fx_ok = p3.evaluate(
        """() => {
          const app = window.RadixPulseApp;
          app.setRegime('multi_turn_tool_loop');
          app.setPlaying(false);
          // Step sequentially through frames 80..90 so baseline triggers L3 NVMe stall callout + particles + stallFlash
          app.setFrame(80);
          for (let f = 81; f <= 90; f++) app.setFrame(f);
          const beforeJump = app.getLastRenderStats().fxStats;
          // Jump backward to frame 0 (cold start event with 0 hits/stalls/sheds)
          app.setFrame(0);
          const afterJump = app.getLastRenderStats().fxStats;
          return (
            (beforeJump.leftParticles > 0 || beforeJump.rightParticles > 0 || beforeJump.leftCallouts > 0 || beforeJump.leftStallFlash > 0) &&
            afterJump.leftParticles === 0 &&
            afterJump.rightParticles === 0 &&
            afterJump.leftCallouts === 0 &&
            afterJump.rightCallouts === 0 &&
            afterJump.leftStallFlash === 0 &&
            afterJump.rightStallFlash === 0
          );
        }"""
    )
    assert jump_fx_ok, "S1B-P2-01 fail: Backward frame jump did not clear stale particles/callouts/stallFlash"
    results["S1B-P2-01_backward_jump_clears_stale_fx"] = "PASS (particles=0, callouts=0, stallFlash=0 after jump)"
    ctx3.close()

    # 4. S1B-P1-01 (Missing policy row -> N/A, Duplicate policy row -> N/A, Null row -> N/A without crash)
    for case_name, mutator in [
        ("S1B-P1-01_missing_policy_row_NA", lambda rows: rows[:-1]),
        ("S1B-P1-01_duplicate_policy_row_NA", lambda rows: rows[:-1] + [dict(rows[0])]),
        ("S1B-P1-01_null_sanity_row_NA", lambda rows: rows[:-1] + [None]),
    ]:
        ctx_s = browser.new_context(viewport={"width": 1440, "height": 900}, device_scale_factor=1)
        ps = ctx_s.new_page()
        ps.on("pageerror", lambda e, cn=case_name: reg_errors.append(f"[{cn}] {e}"))
        ps.on("console", lambda m, cn=case_name: reg_errors.append(f"[{cn}] {m.text}") if m.type == "error" else None)

        def make_handler(fn):
            def _h(route):
                resp = route.fetch()
                data = resp.json()
                data["zero_sharing_sanity_6run"] = fn(data["zero_sharing_sanity_6run"])
                route.fulfill(status=200, content_type="application/json", body=json.dumps(data))
            return _h

        ps.route("**/data/benchmark_summary.json*", make_handler(mutator))
        ps.goto(url, wait_until="networkidle", timeout=30000)
        ps.wait_for_function("() => window.RadixPulseApp && window.RadixPulseApp.getSnapshot().loaded === true")
        pill = ps.locator("#meta-sanity-val").inner_text().strip()
        snap_status = ps.evaluate("() => window.RadixPulseApp.getSnapshot().sanityStatus")
        assert pill == "N/A" and snap_status == "NA", f"{case_name} fail: pill={pill!r}, status={snap_status!r}"
        results[case_name] = f"PASS (pill={pill!r}, sanityStatus={snap_status!r}, 0 errors)"
        ctx_s.close()

    # 5. S1B-P1-03: Missing/null/NaN cumulative_l3_read_gib in timeline MUST NOT emit NaN in SVG paths!
    ctx5 = browser.new_context(viewport={"width": 1440, "height": 900}, device_scale_factor=1)
    p5 = ctx5.new_page()
    p5.on("pageerror", lambda e: reg_errors.append(f"[reg5] {e}"))
    p5.on("console", lambda m: reg_errors.append(f"[reg5] {m.text}") if m.type == "error" else None)

    def mutate_nan_timeline(route):
        resp = route.fetch()
        data = resp.json()
        reg = data["regimes"]["mixed_production_diurnal"]
        for pol in ("RadixLRU", "PhaseGuard-KV"):
            reg["timelines"][pol][5]["cumulative_l3_read_gib"] = None
            reg["timelines"][pol][6]["l1_used_gib"] = None
        route.fulfill(status=200, content_type="application/json", body=json.dumps(data))

    p5.route("**/data/replay_snapshots.json*", mutate_nan_timeline)
    p5.goto(url, wait_until="networkidle", timeout=30000)
    p5.wait_for_function("() => window.RadixPulseApp && window.RadixPulseApp.getSnapshot().loaded === true")
    p5.evaluate("() => { window.RadixPulseApp.setPlaying(false); window.RadixPulseApp.setFrame(5); }")
    time.sleep(0.1)
    svg_html = p5.locator("#timeline-svg").inner_html()
    assert "NaN" not in svg_html, "S1B-P1-03 fail: Found NaN inside #timeline-svg!"
    results["S1B-P1-03_timeline_svg_zero_nan_paths"] = "PASS (null telemetry cleanly skipped, 0 'NaN' in SVG)"
    ctx5.close()

    assert not reg_errors, f"Regression suite errors: {reg_errors}"
    return results


def verify_url(url: str, out_dir: pathlib.Path, prefix: str, fps_seconds: float) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    console_errors: list[str] = []
    page_errors: list[str] = []

    with sync_playwright() as p:
        launch_kwargs = {"headless": True}
        if CHROME_BIN:
            launch_kwargs["executable_path"] = CHROME_BIN
        browser = p.chromium.launch(**launch_kwargs)

        # 1. Desktop 1440x900
        ctx = browser.new_context(viewport={"width": 1440, "height": 900}, device_scale_factor=2)
        page = ctx.new_page()
        page.on("console", lambda m: console_errors.append(m.text) if m.type == "error" else None)
        page.on("pageerror", lambda err: page_errors.append(str(err)))

        page.goto(url, wait_until="networkidle", timeout=30000)
        page.wait_for_function("() => window.RadixPulseApp && window.RadixPulseApp.getSnapshot().loaded === true")
        time.sleep(0.35)

        # Verify dynamic header sanity chip & dramatic non-0% initial landing frame
        meta_sanity = page.locator("#meta-sanity-val").inner_text()
        assert "PASS · 0.00% Bias" in meta_sanity, f"Unexpected header sanity pill: {meta_sanity!r}"
        initial_state = page.evaluate("() => window.RadixPulseApp.getSnapshot().state")
        initial_frame = initial_state["frameIndex"]
        assert initial_frame > 0, f"v4.1 Hero landed on dead 0.0% frame 0! initial_frame={initial_frame}"

        # V4.1-01: Live 1-Line Causal Narrator Strip updates cleanly across Warmup -> Crisis -> Recovery
        narrator_land = page.locator("#narrator-text").inner_text().strip()
        assert len(narrator_land) > 15 and "NaN" not in narrator_land, f"Landing narrator invalid: {narrator_land!r}"
        page.evaluate("() => { window.RadixPulseApp.setPlaying(false); window.RadixPulseApp.setFrame(0); }")
        narrator_warm = page.locator("#narrator-text").inner_text().strip()
        assert "预热" in page.locator("#narrator-phase-pill").inner_text() or "HBM" in narrator_warm, f"Warmup narrator mismatch: {narrator_warm!r}"
        page.evaluate("() => window.RadixPulseApp.setFrame(111)")
        narrator_crisis = page.locator("#narrator-text").inner_text().strip()
        assert "慢盘" in narrator_crisis and "3409" in narrator_crisis, f"Crisis narrator mismatch: {narrator_crisis!r}"
        page.evaluate("() => window.RadixPulseApp.setFrame(112)")
        narrator_recov = page.locator("#narrator-text").inner_text().strip()
        assert "156.0" in narrator_recov and "93.9%" in narrator_recov, f"Recovery narrator mismatch: {narrator_recov!r}"

        # V4.1-02: One-click 10s Guided Story (3-Beat Walkthrough + Bridge CTA + Cancelability)
        page.locator("#btn-guided-story").click()
        time.sleep(0.08)
        g1 = page.evaluate("() => window.RadixPulseApp.getSnapshot().state.guidedStory")
        assert g1["active"] is True and g1["beat"] == 1, f"Guided Beat 1 failed: {g1}"
        assert "故障" in page.locator("#narrator-text").inner_text(), "Beat 1 narrator missing failure cue"
        page.evaluate("() => window.RadixPulseApp.setGuidedBeat(2)")
        time.sleep(0.08)
        g2 = page.evaluate("() => window.RadixPulseApp.getSnapshot().state.guidedStory")
        assert g2["active"] is True and g2["beat"] == 2, f"Guided Beat 2 failed: {g2}"
        assert "λ_L1" in page.locator("#narrator-text").inner_text(), "Beat 2 narrator missing λ_L1 cue"
        page.evaluate("() => window.RadixPulseApp.setGuidedBeat(3)")
        time.sleep(0.08)
        g3 = page.evaluate("() => window.RadixPulseApp.getSnapshot().state.guidedStory")
        assert g3["active"] is True and g3["beat"] == 3, f"Guided Beat 3 failed: {g3}"
        assert page.locator("#btn-narrator-next").is_visible(), "Beat 3 bridge CTA pill not visible"
        page.locator("#btn-narrator-next").click()
        time.sleep(0.1)
        g_after = page.evaluate("() => window.RadixPulseApp.getSnapshot().state")
        assert g_after["guidedStory"]["active"] is False and g_after["activeTab"] == "realgpu", f"Bridge CTA failed: {g_after}"

        # V4.1-03: Tab 01 (DEFAULT ACTIVE) Real A100 + vLLM Eviction Proof & 3 Core Mechanisms Strip
        assert initial_state["activeTab"] == "realgpu", f"Expected Tab 01 default 'realgpu', got {initial_state['activeTab']!r}"
        assert page.locator("#gpu-evict-bars .vc-card").count() == 4, "Missing 4 visual comparison cards in Tab 01 Real A100 Eviction"
        assert page.locator("#core-mechanisms-block .mech-card").count() == 3, "Missing 3 Core Mechanisms cards in Tab 01"
        assert "0.04 pp" in page.locator("#gpu-cal-kpis").inner_text(), "Missing 0.04 pp relative calibration KPI in Tab 01"
        assert page.locator("#panel-realgpu details[open]").count() == 0, "Tab 01 raw tables must start collapsed!"
        assert page.locator("#gpu-evict-tbody tr").count() == 2, "Missing 2 real A100 eviction rows"
        assert page.locator("#gpu-cal-tbody tr").count() >= 3, "Missing real A100 calibration rows"

        # V4.1-04: Bridge CTA from Tab 01 -> Tab 02 Interactive Physics Sandbox + Exact v4.0.1 Calibrated Physics Parity
        page.locator("#btn-bridge-to-sandbox").click()
        time.sleep(0.1)
        assert page.evaluate("() => window.RadixPulseApp.getSnapshot().state.activeTab") == "sandbox", "Tab 01 -> Tab 02 bridge failed"
        meter_cls_before = page.locator("#sb-meter-card").get_attribute("class") or ""
        assert "meter-danger" in meter_cls_before, f"Expected initial RED L3 inversion alert on 7B pd-ssd, got {meter_cls_before!r}"
        sb_headline = page.locator("#sb-meter-headline").inner_text()
        sb_ratio = page.locator("#sb-blk-ratio").inner_text()
        sb_l2_val = page.locator("#sb-bar-l2-val").inner_text()
        sb_l3_val = page.locator("#sb-bar-l3-val").inner_text()
        sb_rl_red = page.locator("#sb-proj-rl-p95").inner_text()
        sb_pg_red = page.locator("#sb-proj-pg-p95").inner_text()
        assert "3.8×" in sb_headline, f"Expected 3.8× inversion ratio, got {sb_headline!r}"
        assert "PCIe 9.1× faster" in sb_ratio, f"Expected PCIe 9.1× faster, got {sb_ratio!r}"
        assert "0.092 ms" in sb_l2_val and "3.19 ms" in sb_l3_val, f"Expected 0.092 ms L2 & 3.19 ms L3, got L2={sb_l2_val!r} L3={sb_l3_val!r}"
        assert "34.2 s" in sb_rl_red and "10.7 s" in sb_pg_red, f"Expected 34.2 s -> 10.7 s slow L3, got {sb_rl_red!r} -> {sb_pg_red!r}"

        page.locator("#sb-bypass-toggle").click()
        time.sleep(0.08)
        meter_cls_after = page.locator("#sb-meter-card").get_attribute("class") or ""
        assert "meter-safe" in meter_cls_after, f"Expected GREEN meter-safe after Auto-Bypass ON, got {meter_cls_after!r}"
        sb_rl_by = page.locator("#sb-proj-rl-p95").inner_text()
        sb_pg_by = page.locator("#sb-proj-pg-p95").inner_text()
        sb_delta_by = page.locator("#sb-proj-delta-val").inner_text()
        assert "162.1 ms" in sb_rl_by and "114.8 ms" in sb_pg_by and ("-29.1%" in sb_delta_by or "-29.2%" in sb_delta_by), (
            f"Auto-Bypass physics mismatch: {sb_rl_by!r} -> {sb_pg_by!r} ({sb_delta_by!r})"
        )
        # V4.2-01: RP-P0-02 Full 2-Hop L3 Crossover (2.188 GB/s) — 7B @ 1.50 GB/s MUST be INVERTED (1.03 ms > 0.84 ms)!
        page.evaluate("() => window.RadixPulseApp.setSandbox({ model: 'qwen25_7b_bf16', l1Gib: 1.75, l3BwGbS: 1.50, toolWaitS: 2.5, autoBypassL3: false })")
        time.sleep(0.08)
        meter_cls_150 = page.locator("#sb-meter-card").get_attribute("class") or ""
        detail_150 = page.locator("#sb-meter-detail").inner_text()
        assert "meter-danger" in meter_cls_150, f"RP-P0-02 fail: 7B @ 1.50 GB/s MUST be inverted (meter-danger), got {meter_cls_150!r}"
        assert "2.188 GB/s" in detail_150, f"RP-P0-02 fail: expected 2.188 GB/s break-even in detail, got {detail_150!r}"
        assert "1.03 ms >" in detail_150 and "低于 GPU 重算" not in detail_150, (
            f"RP-P0-02 fail: 7B @ 1.50 GB/s must report 1.03 ms > 0.84 ms honestly, got {detail_150!r}"
        )

        # V4.2-02: RP-P1-01 Unclamped Honest Regression — 32B · 16 GiB · 8.0 GB/s · 2.5 s MUST show real positive +X.X% regression!
        page.evaluate("() => window.RadixPulseApp.setSandbox({ model: 'qwen25_32b_bf16', l1Gib: 16.0, l3BwGbS: 8.0, toolWaitS: 2.5, autoBypassL3: false })")
        time.sleep(0.08)
        regress_val = page.locator("#sb-proj-delta-val").inner_text().strip()
        regress_cls = page.locator("#sb-proj-delta-val").get_attribute("class") or ""
        assert regress_val.startswith("+") and regress_val != "+0.0%", (
            f"RP-P1-01 fail: 32B 16GiB 8GB/s must display genuine positive regression (not clamped 0%), got {regress_val!r}"
        )
        assert ("fail-val" in regress_cls or "warn-val" in regress_cls), (
            f"RP-P1-01 fail: positive regression must use warn/fail color class, got {regress_cls!r}"
        )

        # Reset back to measured A100 state & assert Tab 02 strict equal-height alignment (<= 2px!)
        page.locator("#btn-sb-reset-a100").click()
        time.sleep(0.08)
        assert "meter-danger" in (page.locator("#sb-meter-card").get_attribute("class") or ""), "Reset to A100 did not restore initial red L3 inversion state"
        sb_align = page.evaluate(
            """() => {
              const l = document.querySelector('#panel-sandbox .sandbox-controls').getBoundingClientRect();
              const r = document.querySelector('#panel-sandbox .sandbox-output').getBoundingClientRect();
              return { topDiff: Math.abs(l.top - r.top), bottomDiff: Math.abs(l.bottom - r.bottom), lH: l.height, rH: r.height };
            }"""
        )
        assert sb_align["bottomDiff"] <= 2.0 and sb_align["topDiff"] <= 2.0, (
            f"Tab 02 equal-height alignment failed: {sb_align}"
        )

        # V4.2-05: Assert Dynamic Hero Card 1 + Scenario Fingerprint Bar + 5-Regime Signature Frames!
        expected_hero_card1 = [
            (0, "multi_turn_tool_loop", "-94.2%", "34.5 GiB"),
            (1, "fanout_subagent_tree", "-95.1%", "6.63→0.00 GiB"),
            (2, "rag_shared_corpus", "+15.9 pp", "37.5→53.4%"),
            (3, "speculative_branch_prune", "-93.9%", "20.80 GiB"),
            (4, "mixed_production_diurnal", "-93.2%", "2210→150ms"),
        ]
        for tab_idx, reg_key, exp_val, exp_sub in expected_hero_card1:
            page.locator("#regime-tabs button").nth(tab_idx).click()
            time.sleep(0.08)
            hk1_v = page.locator("#hk1-val").inner_text().strip()
            hk1_s = page.locator("#hk1-sub").inner_text().strip()
            sfp_t = page.locator("#scenario-fingerprint-bar").inner_text().strip()
            snap_r = page.evaluate("() => window.RadixPulseApp.getSnapshot().state")
            rstats_r = page.evaluate("() => window.RadixPulseApp.getLastRenderStats()")
            assert hk1_v == exp_val, f"[{reg_key}] Hero Card 1 val mismatch: expected {exp_val!r}, got {hk1_v!r}"
            assert exp_sub in hk1_s, f"[{reg_key}] Hero Card 1 sub mismatch: expected {exp_sub!r} in {hk1_s!r}"
            assert len(sfp_t) > 10 and "核心痛点" in sfp_t and "主攻机制" in sfp_t, f"[{reg_key}] Fingerprint bar invalid: {sfp_t!r}"
            assert snap_r["frameIndex"] > 0, f"[{reg_key}] Switching regime landed on frame 0 instead of signature frame!"
            assert rstats_r["activeRegimeTopology"] == reg_key, f"[{reg_key}] Topology mismatch: {rstats_r}"

        # Switch to Tab 3 Scope for KPI & Sweep assertions
        page.evaluate("() => window.RadixPulseApp.setTab('scope')")
        time.sleep(0.08)

        # Measure real continuous RAF FPS telemetry on Desktop 1440x900
        desktop_fps = measure_raf_fps(page, fps_seconds)

        canvas_ok = page.evaluate(
            """() => {
              const c = document.getElementById('race-canvas');
              const ctx = c.getContext('2d');
              const data = ctx.getImageData(0, 0, Math.min(200, c.width), Math.min(200, c.height)).data;
              let nonZero = 0;
              for (let i = 0; i < data.length; i += 16) { if (data[i] + data[i+1] + data[i+2] > 30) nonZero++; }
              return c.width > 400 && c.height > 300 && nonZero > 20;
            }"""
        )
        assert canvas_ok, "60fps Race Canvas appears blank or collapsed"
        page.evaluate("() => { window.RadixPulseApp.setPlaying(false); window.RadixPulseApp.setFrame(0); }")
        time.sleep(0.1)

        # Check deep-cloned snapshot immutability (RSI-012)
        immut_ok = page.evaluate(
            """() => {
              const s1 = window.RadixPulseApp.getSnapshot();
              s1.state.regime = 'MUTATED';
              s1.state.frameIndex = 9999;
              const s2 = window.RadixPulseApp.getSnapshot();
              return s2.state.regime === 'mixed_production_diurnal' && s2.state.frameIndex === 0 && s2.totalRuns === 60 && s2.mooncakeRuns === 5 && s2.sanityStatus === 'PASS';
            }"""
        )
        assert immut_ok, "RSI-012 failure: getSnapshot() did not return deep-cloned immutable snapshot"

        # Check zero horizontal overflow at desktop
        overflow_desktop = page.evaluate("() => document.documentElement.scrollWidth - window.innerWidth")
        assert overflow_desktop <= 1, f"Desktop horizontal overflow detected: {overflow_desktop}px"

        # Step forward to frame 92 (active diurnal burst + pin + shed) and advance FX 120ms for crisp kinetic frame
        page.evaluate("""() => {
          window.RadixPulseApp.setFrame(92);
          for (let i = 0; i < 6; i++) window.RadixPulseApp.stepVisualClock(33.333);
          document.activeElement && document.activeElement.blur();
        }""")
        time.sleep(0.15)
        page.screenshot(path=str(out_dir / f"{prefix}_desktop_fold.png"), full_page=False)
        page.screenshot(path=str(out_dir / f"{prefix}_desktop_full.png"), full_page=True)

        # Switch regime to multi_turn_tool_loop and verify exact dynamic JSON binding
        page.locator("#regime-tabs button").nth(0).click()
        time.sleep(0.15)
        p95_text = page.locator("#kpi-p95-val").inner_text()
        expected_mt_p95 = page.evaluate(
            """async () => {
              const s = await (await fetch('./data/benchmark_summary.json')).json();
              return s.headline_comparisons.multi_turn_tool_loop.phaseguard_ttft_p95_ms.toFixed(2) + ' ms';
            }"""
        )
        assert expected_mt_p95 in p95_text, f"Expected {expected_mt_p95} for multi_turn_tool_loop, got {p95_text}"
        page.evaluate("""() => {
          window.RadixPulseApp.setFrame(88);
          for (let i = 0; i < 6; i++) window.RadixPulseApp.stepVisualClock(33.333);
        }""")
        time.sleep(0.1)
        page.screenshot(path=str(out_dir / f"{prefix}_desktop_multiturn.png"), full_page=False)

        # Switch to speculative_branch_prune and verify exact dynamic Shed GiB binding
        page.locator("#regime-tabs button").nth(3).click()
        time.sleep(0.15)
        shed_text = page.locator("#kpi-shed-val").inner_text()
        expected_shed = page.evaluate(
            """async () => {
              const s = await (await fetch('./data/benchmark_summary.json')).json();
              return s.headline_comparisons.speculative_branch_prune.phaseguard_shed_gib.toFixed(3) + ' GiB';
            }"""
        )
        assert expected_shed in shed_text, f"Expected {expected_shed} shed, got {shed_text}"
        page.evaluate("""() => {
          window.RadixPulseApp.setFrame(78);
          for (let i = 0; i < 5; i++) window.RadixPulseApp.stepVisualClock(33.333);
        }""")
        time.sleep(0.15)
        page.screenshot(path=str(out_dir / f"{prefix}_desktop_prune.png"), full_page=False)

        # Switch L1 budget button to 4 GiB and check table updates (read dynamically from loaded JSON summary!)
        page.locator("#l1-budget-buttons button[data-gib='4']").click()
        time.sleep(0.1)
        expected_4g_p95 = page.evaluate(
            """() => {
              const cells = Array.from(document.querySelectorAll('#sweep-readout-table tbody tr.row-highlight td'));
              return cells.length >= 3 ? cells[2].innerText : '';
            }"""
        )
        assert "ms" in expected_4g_p95 and "--" not in expected_4g_p95, f"Unexpected 4 GiB sweep readout: {expected_4g_p95!r}"

        # Test EN language toggle
        page.locator("#btn-lang-toggle").click()
        time.sleep(0.1)
        assert "Live Dual-Engine Radix-Tree" in page.locator("#hero-heading").inner_text()
        page.locator("#btn-lang-toggle").click()
        time.sleep(0.1)

        # Test RSI-012 + P2-02 Modal Escape / Shift+Tab / Tab / Space isolation
        page.evaluate("() => window.RadixPulseApp.setPlaying(false)")
        frame_before = page.evaluate("() => window.RadixPulseApp.getSnapshot().state.frameIndex")
        page.locator("#btn-method-modal").click()
        time.sleep(0.1)
        assert page.locator("#method-modal").is_visible()
        # Immediate Shift+Tab must stay strictly inside modal!
        page.keyboard.press("Shift+Tab")
        in_modal_after_shift_tab = page.evaluate(
            "() => document.getElementById('method-modal').contains(document.activeElement)"
        )
        assert in_modal_after_shift_tab, "P2-02 failure: Shift+Tab escaped modal!"
        page.keyboard.press("Tab")
        in_modal_after_tab = page.evaluate(
            "() => document.getElementById('method-modal').contains(document.activeElement)"
        )
        assert in_modal_after_tab, "P2-02 failure: Tab escaped modal!"

        page.keyboard.press("ArrowRight")
        page.keyboard.press("Space")
        time.sleep(0.1)
        assert page.locator("#method-modal").is_visible(), "RSI-012 failure: Space unexpectedly closed modal"
        snap_in_modal = page.evaluate("() => window.RadixPulseApp.getSnapshot().state")
        assert snap_in_modal["frameIndex"] == frame_before, "RSI-012 failure: ArrowRight leaked through modal"
        assert snap_in_modal["playing"] is False, "RSI-012 failure: Space started playback while modal open"
        page.screenshot(path=str(out_dir / f"{prefix}_desktop_modal.png"), full_page=False)
        page.keyboard.press("Escape")
        time.sleep(0.1)
        assert not page.locator("#method-modal").is_visible(), "RSI-012 failure: Escape did not close modal"

        # Verify zero SVG polygon coastlines (RSI-015 sanity check)
        poly_count = page.evaluate("() => document.querySelectorAll('svg polygon').length")
        assert poly_count == 0, f"Unexpected SVG polygons found: {poly_count}"

        ctx.close()

        # 2. Mobile narrow viewport 375x812 (RSI-012 + 30s RAF FPS)
        mctx = browser.new_context(viewport={"width": 375, "height": 812}, device_scale_factor=2)
        mpage = mctx.new_page()
        mpage.on("console", lambda m: console_errors.append(f"[mobile] {m.text}") if m.type == "error" else None)
        mpage.on("pageerror", lambda err: page_errors.append(f"[mobile] {err}"))

        mpage.goto(url, wait_until="networkidle", timeout=30000)
        mpage.wait_for_function("() => window.RadixPulseApp && window.RadixPulseApp.getSnapshot().loaded === true")
        time.sleep(0.25)

        mobile_fps = measure_raf_fps(mpage, fps_seconds)

        overflow_mobile = mpage.evaluate("() => document.documentElement.scrollWidth - window.innerWidth")
        assert overflow_mobile <= 1, f"Mobile 375px horizontal overflow detected: {overflow_mobile}px"

        # V4.2-03: Mobile wrapped scenario pill grid — ZERO clipped scenario pills (every pill fully inside viewport)!
        all_pills_vis = mpage.evaluate(
            """() => {
              const pills = Array.from(document.querySelectorAll('#regime-tabs .seg-btn'));
              if (pills.length !== 5) return { ok: false, reason: 'expected 5 pills', count: pills.length };
              const clipped = [];
              for (const p of pills) {
                const r = p.getBoundingClientRect();
                if (r.left < -1 || r.right > window.innerWidth + 1 || p.scrollWidth > p.clientWidth + 1) {
                  clipped.push({ text: p.innerText, left: r.left, right: r.right, sw: p.scrollWidth, cw: p.clientWidth });
                }
              }
              return { ok: clipped.length === 0, count: pills.length, clipped };
            }"""
        )
        assert all_pills_vis["ok"], f"Mobile regime pills clipped! {all_pills_vis}"

        # V4.2-04: Promoted 10s Guided Story CTA MUST be immediately visible near top of 375x812 mobile fold!
        guided_mobile_top = mpage.evaluate(
            "() => document.getElementById('btn-guided-story').getBoundingClientRect().bottom"
        )
        assert guided_mobile_top < 320, f"Promoted 10s tour CTA too low on mobile fold: bottom={guided_mobile_top}px"

        mpage.evaluate("""() => {
          window.RadixPulseApp.setPlaying(false);
          window.RadixPulseApp.setFrame(92);
          for (let i = 0; i < 5; i++) window.RadixPulseApp.stepVisualClock(33.333);
          document.activeElement && document.activeElement.blur();
          window.scrollTo(0, 0);
        }""")
        time.sleep(0.15)
        mpage.screenshot(path=str(out_dir / f"{prefix}_mobile_fold.png"), full_page=False)
        mpage.screenshot(path=str(out_dir / f"{prefix}_mobile_full.png"), full_page=True)
        mctx.close()

        # 3. Seat 1B Automated Edge-Case Regression Suite
        regressions = run_edge_case_regressions(browser, url)
        browser.close()

    assert not console_errors, f"Console errors detected: {console_errors}"
    assert not page_errors, f"Page errors detected: {page_errors}"

    report = {
        "url": url,
        "prefix": prefix,
        "environment_note": "Headless Google Chrome via Playwright; desktop 1440x900 DPR 2 and mobile 375x812 DPR 2 viewport emulation (not physical mobile GPU hardware).",
        "overflow_desktop_px": overflow_desktop,
        "overflow_mobile_px": overflow_mobile,
        "console_errors": len(console_errors),
        "page_errors": len(page_errors),
        "header_pills": {"sanity": meta_sanity, "landing_frame": initial_frame},
        "modal_focus_and_key_isolation": "PASS (Shift+Tab, Tab, Escape, Space, ArrowRight verified)",
        "desktop_raf_telemetry": desktop_fps,
        "mobile_raf_telemetry": mobile_fps,
        "regressions_count": len(regressions),
        "regressions": regressions,
    }
    report_path = out_dir / f"{prefix}_e2e_telemetry.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(
        f"[PASS] E2E verified {url}: desktop(1440px) overflow={overflow_desktop}px, "
        f"mobile(375px) overflow={overflow_mobile}px, console_errors=0, page_errors=0"
    )
    print(f"  Header pills : {report['header_pills']}")
    print(f"  Desktop RAF ({fps_seconds:.0f}s): {desktop_fps}")
    print(f"  Mobile  RAF ({fps_seconds:.0f}s): {mobile_fps}")
    for k, v in regressions.items():
        print(f"  Regression {k}: {v}")
    print(f"  Telemetry saved -> {report_path}")
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", type=str, default=None, help="Live URL to verify (default: serve work/web locally)")
    parser.add_argument("--web-dir", type=pathlib.Path, default=pathlib.Path("web"))
    parser.add_argument(
        "--out-dir",
        type=pathlib.Path,
        default=pathlib.Path("../qc_evidence"),
        help="Output directory outside work/ to keep work/ lightweight",
    )
    parser.add_argument("--prefix", type=str, default="local")
    parser.add_argument("--fps-seconds", type=float, default=30.0, help="Continuous RAF measurement window (seconds)")
    args = parser.parse_args()

    srv = None
    try:
        if args.url:
            target = args.url
        else:
            srv, port = start_static_server(args.web_dir.resolve())
            target = f"http://127.0.0.1:{port}/index.html"
        verify_url(target, args.out_dir.resolve(), args.prefix, args.fps_seconds)
    finally:
        if srv is not None:
            srv.shutdown()
            srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
