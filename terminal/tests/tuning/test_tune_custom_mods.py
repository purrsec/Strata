"""Tests for PR #7180 (elastic batch slots / batch PCIe / coalesced prefill) and Inkling-2-Mini
(BF16C, TideCache, FreeKV, DFlash2, hybrid cold experts) tuning & calibration adaptations."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from strata_control import autotune, calibration, profiles, tune_knobs, tune_session
from tests.tuning.stub_session import FakeClock, StubSession, flag
from tools import calibrate as CAL

INKLING_LOG_SAMPLE = """
[strata] 2026-12-08 15:38:30 engine started: /opt/strata/bin/strata-inkling --serve --native /iscsi/Inkling-2-Mini-SQ-20.strata --max-context 1048576 --kv bf16c --chunk 2048 --draft auto --vram-experts-gb 17.2 --vram-reserve-mib 768 --parallel 10
[InkCUDA] Loaded /iscsi/Inkling-2-Mini-SQ-20.strata (SQ-20): trunk=3.67 GB (4.06s), experts=2904 VRAM / 168 host (22.31s, hyb=1, promo=0, pf_buf=64MB), sm120_tc=0, screen=0
[InkPagedKV] Unified Paged Global KV ON (kv_fmt=4, max_ctx=1048576, slots=10, max_batch=2048): shared VRAM pool = 361 blocks (92416 tokens, 2.16 GiB) + on-demand 64K-token host RAM slabs (0 GiB at startup, 169.7 GiB RAM avail)
[InkDFlash2] Ready (mode=hybrid, pack=q4_0, vram=257.8 MiB, emb_norm=1)
[InkPagedKV] Allocated on-demand host slab #1 (+65536 tokens, 1.53 GiB pinned RAM; pool total = 92416 VRAM + 65536 host tokens)
[InkTideCache] Layer-Wise Async PCIe Gen4 DMA Streamer ON (kv_fmt=4): 2 x 48 blocks (12288 tok/tile, 73.5 MiB VRAM)
"""


class FakeCalEngine:
    """Stand-in engine supporting both solo, concurrent batch, and Inkling long-context calibration."""

    def __init__(self, args, env, rate_fn, *, info=None, pp_fn=None, long_decode_fn=None):
        self.args = list(args)
        self.env = dict(env or {})
        self.rate_fn = rate_fn
        self.pp_fn = pp_fn
        self.long_decode_fn = long_decode_fn
        self.info = dict(info or {"pool_workers": 6, "pcie_frac": 0.55, "spec_min_p": 0.5})
        self.last = {}
        self.proc = None

    def generate(self, ids, max_new, sampling, cancel):
        tune = sampling.get("strata_tune") or {}
        if len(ids) >= 4096 and (self.long_decode_fn is not None or self.pp_fn is not None):
            d_rate = self.long_decode_fn(self.args, self.env, len(ids)) if self.long_decode_fn else self.rate_fn(self.args, self.env, tune)
            p_rate = self.pp_fn(self.args, self.env, len(ids)) if self.pp_fn else 1200.0
            for _ in range(max_new):
                yield 1
            self.last = {
                "generated": max_new,
                "decode_ms": max_new / max(1.0, d_rate) * 1000.0,
                "prompt_tokens": len(ids),
                "prompt_read": len(ids),
                "prompt_ms": len(ids) / max(1.0, p_rate) * 1000.0,
            }
            return
        rate = self.rate_fn(self.args, self.env, tune)
        for _ in range(max_new):
            yield 1
        self.last = {"generated": max_new, "decode_ms": max_new / max(1.0, rate) * 1000.0}


class TuneKnobsCustomModsTest(unittest.TestCase):
    def test_flash_next_batch_arms_only_activate_in_batch_mode(self):
        base_solo = ["--pack", "P", "--native", "m.gguf", "--kv-resident", "4096", "--mtp", "D", "--max-context", "262144"]
        solo_ctx = tune_knobs.Context(
            backend="cuda", family="flash-next", gpu_count=1, vram_mib=24564, ram_gib=188,
            context_tokens=262144, base_args=base_solo, allow_placement=True, allow_nonrepeatable=True,
        )
        solo_ids = [p.arm.id for p in tune_knobs.plan_arms(solo_ctx, mode="thorough")[0]]
        self.assertNotIn("elastic_slots", solo_ids)
        self.assertNotIn("batch_pcie_035", solo_ids)
        self.assertNotIn("coalesce_prefill", solo_ids)

        batch_ctx = tune_knobs.Context(
            backend="cuda", family="flash-next", gpu_count=1, vram_mib=24564, ram_gib=188,
            context_tokens=262144, base_args=base_solo + ["--batch", "8"], concurrency=8,
            allow_placement=True, allow_nonrepeatable=True,
        )
        batch_ids = [p.arm.id for p in tune_knobs.plan_arms(batch_ctx, mode="thorough")[0]]
        for expected in ("elastic_slots", "batch_qsa_side_mixer", "batch_pcie_035", "batch_pcie_020",
                         "batch_graph_limit_16", "mtp_kv_int8", "coalesce_prefill", "adapt_overlap"):
            self.assertIn(expected, batch_ids)

    def test_already_set_env_arm_is_skipped(self):
        ctx = tune_knobs.Context(
            backend="cuda", family="flash-next", gpu_count=1, vram_mib=24564, ram_gib=188,
            context_tokens=262144, base_args=["--kv-resident", "4096", "--batch", "8"],
            base_env={"STRATA_ELASTIC_SLOTS": "1"}, concurrency=8,
        )
        planned, skipped = tune_knobs.plan_arms(ctx, mode="quick")
        self.assertNotIn("elastic_slots", [p.arm.id for p in planned])
        self.assertTrue(any(s["id"] == "elastic_slots" and "already" in s["reason"] for s in skipped))

    def test_inkling_family_detection_and_facts_parsing(self):
        self.assertEqual(autotune.detect_family(["--native", "/models/Inkling-2-Mini-SQ-20.strata"]), "inkling-2-mini")
        self.assertEqual(autotune.detect_family(["--native", "/m.bin"], {"arch": "inkling2_loop"}), "inkling-2-mini")
        self.assertEqual(autotune.detect_family(["--native", "/m.bin"], {"exe": "/opt/strata/bin/strata-inkling"}), "inkling-2-mini")

        facts = tune_session.parse_facts(INKLING_LOG_SAMPLE)
        self.assertEqual(facts["inkling_host_experts"], 168)
        self.assertTrue(facts["hybrid_experts"])
        self.assertTrue(facts["inkling_paged_kv"])
        self.assertTrue(facts["inkling_host_slabs"])
        self.assertTrue(facts["inkling_tide"])
        self.assertEqual(facts["inkling_kv_vram_tokens"], 92416)
        self.assertEqual(facts["inkling_dflash2"], "hybrid")
        self.assertEqual(facts["batch_slots"], 10)

    def test_inkling_plan_arms_and_dynamic_host_kv_threads(self):
        ctx = tune_knobs.Context(
            backend="cuda", family="inkling-2-mini", gpu_count=1, vram_mib=24564, ram_gib=188,
            logical_threads=20, context_tokens=1048576,
            base_args=["--native", "/iscsi/Inkling-2-Mini-SQ-20.strata", "--max-context", "1048576", "--kv", "fp16", "--parallel", "10"],
            base_env={"STRATA_INK_DFLASH_PACK": "/data/dflash2.pack", "STRATA_INK_DFLASH_FIXED": "1", "STRATA_INK_SPEC_KV": "1"},
            allow_placement=True,
        )
        ctx.facts = tune_session.parse_facts(INKLING_LOG_SAMPLE)
        planned, _skipped = tune_knobs.plan_arms(ctx, mode="thorough")
        by_id = {p.arm.id: p for p in planned}
        for want in ("ink_kv_bf16c", "ink_df2_adaptive", "ink_df2_cost_15", "ink_verify_fast_x",
                     "ink_tide_gpu_pct_25", "ink_host_kv_threads", "ink_spec_kv_top_24", "ink_spec_kv_tau_72",
                     "ink_exact_lane_gpu", "ink_dec_pcie_05", "ink_tier_fast", "ink_chunk_4096"):
            self.assertIn(want, by_id)
        self.assertEqual(by_id["ink_host_kv_threads"].env, {"STRATA_INK_HOST_KV_THREADS": "20"})
        self.assertEqual(by_id["ink_host_kv_threads"].args, {})
        self.assertEqual(tune_knobs.answer_class({"--kv": "bf16c"}), ("placement", ["--kv"]))
        self.assertEqual(tune_knobs.answer_class({}, {"STRATA_BATCH_PCIE_FRAC": "0.35"}), ("placement", ["STRATA_BATCH_PCIE_FRAC"]))

    def test_autotune_inkling_skips_per_request_and_picks_winner(self):
        base_args = ["--native", "/models/Inkling-2-Mini-SQ-20.strata", "--max-context", "262144", "--kv", "bf16c", "--parallel", "4"]
        base_env = {"STRATA_INK_DFLASH_PACK": "/models/df2.pack", "STRATA_INK_DFLASH_FIXED": "1"}
        ctx = tune_knobs.Context(
            backend="cuda", family="inkling-2-mini", gpu_count=1, vram_mib=24564, ram_gib=188,
            logical_threads=20, context_tokens=262144, base_args=base_args, base_env=base_env,
        )

        def model(args, env, tune=None):
            rate = 24.0
            if env.get("STRATA_INK_DFLASH_FIXED") == "0":
                rate *= 1.25
            return rate

        clock = FakeClock()
        session = StubSession(model=model, clock=clock, facts=tune_session.parse_facts(INKLING_LOG_SAMPLE))
        tuner = autotune.Tuner(
            session, base_args, base_env, ctx, autotune.Options(mode="quick", budget_s=3600.0),
            clock=clock, sleep=clock.sleep, system=session.system, total_ram_mib=188000, total_vram_mib=24564,
            quiet=lambda: None,
        )
        res = tuner.run()
        self.assertEqual(res.per_request, [])
        self.assertEqual(res.outcome, "improved")
        self.assertEqual(res.settings["env"].get("STRATA_INK_DFLASH_FIXED"), "0")
        self.assertGreater(res.gain_pct, 15.0)

    def test_autotune_flash_next_batch_selects_elastic_slots_and_batch_pcie(self):
        base_args = ["--pack", "P", "--native", "m.gguf", "--kv-resident", "4096", "--max-context", "262144", "--batch", "8"]
        ctx = tune_knobs.Context(
            backend="cuda", family="flash-next", gpu_count=1, vram_mib=24564, ram_gib=188,
            context_tokens=262144, base_args=base_args, concurrency=8, allow_placement=True,
        )
        ctx.facts = {"workers": 16, "slots": 6000, "batch_slots": 8}

        def solo(args, env, tune=None):
            return 100.0 * (1.15 if env.get("STRATA_ELASTIC_SLOTS") == "1" else 1.0)

        def load(args, env):
            r = 150.0
            if env.get("STRATA_ELASTIC_SLOTS") == "1":
                r *= 1.25
            if env.get("STRATA_BATCH_PCIE_FRAC") == "0.35":
                r *= 1.15
            return r

        clock = FakeClock()
        session = StubSession(model=solo, load=load, clock=clock, facts=ctx.facts)
        tuner = autotune.Tuner(
            session, base_args, {}, ctx, autotune.Options(mode="quick", concurrency=8, budget_s=7200.0, allow_placement=True),
            clock=clock, sleep=clock.sleep, system=session.system, total_ram_mib=188000, total_vram_mib=24564,
            quiet=lambda: None,
        )
        res = tuner.run()
        self.assertEqual(res.outcome, "improved")
        won_ids = {a["id"] for a in res.arms if a.get("won")}
        self.assertIn("elastic_slots", won_ids)
        self.assertIn("batch_pcie_035", won_ids)
        self.assertEqual(res.settings["env"].get("STRATA_ELASTIC_SLOTS"), "1")


class CalibrateCustomModsTest(unittest.TestCase):
    def test_flash_next_batch_calibration_selects_pr7180_env_vars(self):
        base = ["--pack", "p", "--spec", "4", "--spec-min-p", "0.5", "--max-context", "262144",
                "--kv-resident", "4096", "--mtp", "D", "--batch", "8"]

        def rate_fn(args, env, tune):
            r = 50.0
            if env.get("STRATA_ELASTIC_SLOTS") == "1":
                r *= 1.25
            if env.get("STRATA_BATCH_QSA_STREAM_OPT") == "1" and env.get("STRATA_BATCH_SIDE_MIXER") == "1":
                r *= 1.10
            if env.get("STRATA_BATCH_PCIE_FRAC") == "0.35":
                r *= 1.15
            if env.get("STRATA_MTP_KV_INT8") == "1":
                r *= 1.08
            if env.get("STRATA_BATCH_GRAPH_LIMIT") == "16":
                r *= 1.06
            if env.get("STRATA_COALESCE_PREFILL") == "8" and env.get("STRATA_PF_FUSED_KERNELS_ONLY") == "1":
                r *= 1.20
            return r

        res = CAL.measure(
            base, [[1, 2, 3]] * 3,
            lambda a, env=None: FakeCalEngine(a, env, rate_fn, info={"pool_workers": 6, "pcie_frac": 0.55, "spec_min_p": 0.5, "batch_slots": 8}),
            say=lambda *_: None, long_prompt=lambda i, n: [1] * n,
        )
        env = res["env"]
        self.assertEqual(env.get("STRATA_ELASTIC_SLOTS"), "1")
        self.assertEqual(env.get("STRATA_BATCH_QSA_STREAM_OPT"), "1")
        self.assertEqual(env.get("STRATA_BATCH_SIDE_MIXER"), "1")
        self.assertEqual(env.get("STRATA_BATCH_PCIE_FRAC"), "0.35")
        self.assertEqual(env.get("STRATA_MTP_KV_INT8"), "1")
        self.assertEqual(env.get("STRATA_BATCH_GRAPH_LIMIT"), "16")
        self.assertEqual(env.get("STRATA_COALESCE_PREFILL"), "8")
        self.assertEqual(env.get("STRATA_PF_FUSED_KERNELS_ONLY"), "1")
        self.assertIn("batch", res["report"])

    def test_inkling_calibration_measures_bf16c_dflash2_hybrid_and_tidecache(self):
        base = ["--native", "/models/Inkling-2-Mini-SQ-20.strata", "--max-context", "262144",
                "--kv", "fp16", "--chunk", "2048", "--parallel", "4"]
        base_env = {"STRATA_INK_DFLASH_PACK": "/models/df2.pack", "STRATA_INK_DFLASH_FIXED": "1"}

        def short_rate(args, env, tune):
            r = 40.0
            if CAL.arg_value(args, "--kv") == "bf16c":
                r *= 1.05
            if env.get("STRATA_INK_DFLASH_FIXED") == "0":
                r *= 1.15
            if env.get("STRATA_INK_DFLASH_COST") == "1.5":
                r *= 1.08
            if env.get("STRATA_INK_VERIFY_FAST_X") == "1":
                r *= 1.06
            if env.get("STRATA_INK_DEC_PCIE_SHARE") == "0.50":
                r *= 1.10
            return r

        def long_rate(args, env, n_tok):
            r = 12.0
            if CAL.arg_value(args, "--kv") == "bf16c":
                r *= 1.40
            if env.get("STRATA_INK_TIDE_GPU_PCT") == "55":
                r *= 1.20
            if env.get("STRATA_INK_HOST_KV_THREADS") == "20":
                r *= 1.12
            return r

        def pp_rate(args, env, n_tok):
            return 2400.0 if CAL.arg_value(args, "--chunk") == "4096" else 1800.0

        info = {"max_context": 262144, "inkling_kv_vram_tokens": 92416, "inkling_host_experts": 168, "inkling_dflash2": "hybrid"}
        res = CAL.measure_inkling(
            base, [[1, 2, 3]] * 3,
            lambda a, env=None: FakeCalEngine(a, env, short_rate, info=info, pp_fn=pp_rate, long_decode_fn=long_rate),
            say=lambda *_: None, base_env=base_env, long_prompt=lambda i, n: [1] * min(n, 8192), host_cpus=20,
        )
        self.assertEqual(res["settings"].get("--kv"), "bf16c")
        self.assertEqual(res["settings"].get("--chunk"), "4096")
        self.assertEqual(res["env"].get("STRATA_INK_DFLASH_FIXED"), "0")
        self.assertEqual(res["env"].get("STRATA_INK_DFLASH_COST"), "1.5")
        self.assertEqual(res["env"].get("STRATA_INK_VERIFY_FAST_X"), "1")
        self.assertEqual(res["env"].get("STRATA_INK_DEC_PCIE_SHARE"), "0.50")
        self.assertEqual(res["env"].get("STRATA_INK_TIDE_GPU_PCT"), "55")
        self.assertEqual(res["env"].get("STRATA_INK_HOST_KV_THREADS"), "20")
        self.assertIn("confirm", res["report"])

        # apply(inkling=True) must never inject Qwen's --spec-min-p
        applied = CAL.apply(base, res["settings"], inkling=True)
        self.assertIsNone(CAL.arg_value(applied, "--spec-min-p"))
        self.assertEqual(CAL.arg_value(applied, "--kv"), "bf16c")
        self.assertEqual(CAL.arg_value(applied, "--chunk"), "4096")

        # apply_env must keep user-owned STRATA_INK_DFLASH_PACK and STRATA_API_KEY intact
        merged_env = CAL.apply_env({"STRATA_API_KEY": "secret", "STRATA_INK_DFLASH_PACK": "/p.pack", "STRATA_INK_DFLASH_FIXED": "1"}, res["env"])
        self.assertEqual(merged_env["STRATA_API_KEY"], "secret")
        self.assertEqual(merged_env["STRATA_INK_DFLASH_PACK"], "/p.pack")
        self.assertEqual(merged_env["STRATA_INK_DFLASH_FIXED"], "0")

    def test_inkling_calibration_freekv_sparse_branch(self):
        base = ["--native", "/models/Inkling-2-Mini-SQ-20.strata", "--max-context", "524288", "--kv", "bf16c"]
        base_env = {"STRATA_INK_SPEC_KV": "1"}

        def long_rate(args, env, n_tok):
            r = 24.0
            if env.get("STRATA_INK_SPEC_KV_TOP") == "24":
                r *= 1.18
            if env.get("STRATA_INK_SPEC_KV_TAU") == "0.72":
                r *= 1.10
            return r

        info = {"max_context": 524288, "inkling_kv_vram_tokens": 92416, "inkling_host_experts": 0}
        res = CAL.measure_inkling(
            base, [[1, 2, 3]] * 3,
            lambda a, env=None: FakeCalEngine(a, env, lambda *_: 80.0, info=info, long_decode_fn=long_rate),
            say=lambda *_: None, base_env=base_env, long_prompt=lambda i, n: [1] * min(n, 8192), host_cpus=16,
        )
        self.assertEqual(res["env"].get("STRATA_INK_SPEC_KV_TOP"), "24")
        self.assertEqual(res["env"].get("STRATA_INK_SPEC_KV_TAU"), "0.72")
        self.assertNotIn("STRATA_INK_TIDE_GPU_PCT", res["env"])
        # STRATA_INK_SPEC_KV itself is user opt-in and preserved by apply_env
        self.assertEqual(CAL.apply_env({"STRATA_INK_SPEC_KV": "1"}, res["env"])["STRATA_INK_SPEC_KV"], "1")

    def test_calibration_control_validates_and_applies_inkling_settings_and_env(self):
        self.assertEqual(calibration._validate_settings({"--kv": "bf16c", "--chunk": "4096"}), {"--kv": "bf16c", "--chunk": "4096"})
        with self.assertRaises(profiles.ProfileError):
            calibration._validate_settings({"--kv": "bogus"})
        self.assertEqual(
            calibration._validate_env({"STRATA_ELASTIC_SLOTS": "1", "STRATA_INK_TIDE_GPU_PCT": "55"}),
            {"STRATA_ELASTIC_SLOTS": "1", "STRATA_INK_TIDE_GPU_PCT": "55"},
        )
        with self.assertRaises(profiles.ProfileError):
            calibration._validate_env({"STRATA_API_KEY": "nope"})

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            with mock.patch.dict(os.environ, {
                "STRATA_PROFILE_DIR": str(root / "profiles"),
                "STRATA_RUNTIME_DIR": str(root / "runtime"),
                "XDG_CONFIG_HOME": str(root / "settings"),
                "APPDATA": str(root / "settings"),
                "STRATA_API_KEY": "",
            }):
                exe = root / "strata-inkling"
                exe.write_bytes(b"fake inkling")
                exe.chmod(0o700)
                tok = root / "tokenizer"
                tok.mkdir()
                for fn in ("vocab.json", "merges.txt", "token_type.json"):
                    (tok / fn).write_text("{}", encoding="utf-8")
                model = root / "Inkling-2-Mini-SQ-20.strata"
                model.write_bytes(b"fake strata")
                cfg_path = root / "strata-inkling.json"
                cfg_path.write_text(json.dumps({
                    "exe": str(exe), "tokenizer": str(tok), "arch": "inkling2_loop",
                    "model_name": "inkling-2-mini-sq-20", "port": 8096, "cwd": str(root),
                    "args": ["--native", str(model), "--max-context", "262144", "--kv", "fp16"],
                    "env": {"STRATA_INK_DFLASH_PACK": "/data/df2.pack"},
                }), encoding="utf-8")
                profiles.create("ink", str(cfg_path))
                report_path = root / "cal-report.json"

                def fake_run(cfg, say, **_):
                    return {
                        "settings": {"--kv": "bf16c", "--chunk": "4096"},
                        "env": {"STRATA_INK_DFLASH_FIXED": "0", "STRATA_INK_TIDE_GPU_PCT": "55"},
                        "report": {"family": "inkling-2-mini", "tok_s": 38.4, "seconds": 12},
                    }

                with mock.patch("strata_control.calibration._hardware_key", return_value="3090ti|24GB|epyc"), \
                        mock.patch("strata_control.calibration._port_active", return_value=False), \
                        mock.patch("tools.calibrate.run", side_effect=fake_run), \
                        mock.patch("strata_control.calibration._smoke", return_value=4):
                    prev = calibration.preview("ink")
                    self.assertIn("--kv", prev["settings_measured"])
                    self.assertIn("STRATA_INK_TIDE_GPU_PCT", prev["settings_measured"])
                    rep = calibration.measure("ink", report_path, exclusive_ack=True, say=lambda *_: None)
                    self.assertEqual(rep["env"]["STRATA_INK_TIDE_GPU_PCT"], "55")
                    rev = calibration.review("ink", report_path)
                    self.assertTrue(rev["applicable"])
                    self.assertNotIn("--spec-min-p", rev["after_args"])
                    self.assertEqual(rev["after_env"]["STRATA_INK_DFLASH_PACK"], "/data/df2.pack")
                    self.assertEqual(rev["after_env"]["STRATA_INK_TIDE_GPU_PCT"], "55")
                    calibration.apply_result("ink", report_path, exclusive_ack=True)
                    updated = json.loads(cfg_path.read_text(encoding="utf-8"))
                    self.assertEqual(CAL.arg_value(updated["args"], "--kv"), "bf16c")
                    self.assertEqual(CAL.arg_value(updated["args"], "--chunk"), "4096")
                    self.assertIsNone(CAL.arg_value(updated["args"], "--spec-min-p"))
                    self.assertEqual(updated["env"]["STRATA_INK_TIDE_GPU_PCT"], "55")
                    self.assertEqual(updated["env"]["STRATA_INK_DFLASH_PACK"], "/data/df2.pack")


if __name__ == "__main__":
    unittest.main()
