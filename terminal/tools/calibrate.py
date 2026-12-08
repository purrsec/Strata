"""Tune the engine's hardware-dependent settings on this PC (setup's --calibrate).

Three settings depend on the machine more than on the model, and the defaults are right for the PC they were
measured on (a Ryzen 5 7600 + RTX 5070 on PCIe 5):
  --pcie-frac     the share of the experts missing from VRAM that are copied over PCIe and run on the GPU instead of
                  on the CPU.  A fast PCIe link and a slow CPU want more; a laptop's x8 link or a fast CPU want less.
  --spec-min-p    how sure the draft layer must be to extend a verify window by another guess.  A slower CPU pays more
                  per extra window row (more experts per window), so it wants a higher floor.
  --pool-workers  the CPU threads that compute experts.  Every physical core is not always best: on hybrid CPUs the
                  efficiency cores can make the whole window wait for them.
  --adapt-every / --adapt-swaps / --adapt-decay
                  how the VRAM expert tier follows the conversation: how often, how many experts it swaps in, how fast
                  its use counts fade.  A PC whose CPU reads the missed experts slowly (DDR3, ~24 GB/s) gains from
                  swapping more: 160 swaps every window measured +7.9% over the default tier on a Xeon E5-2673 v3 (DDR3) with an
                  RTX 4060 Ti on PCIe 3.0 x8 (Q2_0; with the swaps taking effect a window later, #764).
  --prefill-pipe  a layer split only: the prompt chunks that keep the stages reading at once.  The best chunk count
                  depends on b/a, the fixed cost of a chunk over that of a token, which differs by an order of
                  magnitude between rigs (about 700 tokens on four GP100 dies, 5000 on two RTX 3090 Ti) and costs
                  when it is wrong (a fixed 1024 read 22-36% slower on two RTX 4090) - so it is measured here, once,
                  as the prompt read speed of fresh prompts, rather than guessed or learned while the PC serves.
  STRATA_SH_STREAM (AMD only)
                  the shared expert on its own stream.  Off by default on HIP (#816: an RX 6800 on Windows and 4x R9700
                  decode 12-45% faster without it), but the same card family on another PC goes the other way (#1272:
                  2x RX 6900 XT on Linux, 6-11% faster with it), so it is measured here, per PC, and written into the
                  config's "env" only when it wins.  The output is identical either way (same token ids).

The first two and the prompt chunks are measured through one engine (per-request `strata_tune` keys); the worker
count, the adaptive tier and the shared-expert stream need a restart per value.  Those are decode speed: the prompt
path streams every expert whatever they say.

A setting is kept only when it beats the default by more than MIN_GAIN in an interleaved re-measurement - the
adaptive expert tier and the OS make single measurements noisy by a few percent.

    python tools/calibrate.py strata-q2_0.json        # measure and print; setup.py --calibrate also saves it
"""
from __future__ import annotations
import sys
if sys.platform == "win32":
    # CPython 3.12's WMI helper (_wmi, behind platform.system() / uname()) takes an access violation in a worker thread when WMI refuses the
    # account (0x80041003) and the caller has already gone (DIAG-WINHOST-0216). Without _wmi, platform uses the registry and the environment.
    sys.modules["_wmi"] = None

import contextlib
import json
import os
import statistics
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))

MIN_GAIN = 0.03                    # a setting must beat the default by this much to be kept
PCIE_FRACS = (0.0, 0.2, 0.35, 0.55, 0.75, 0.9, 1.0)   # 1.0: every miss over PCIe, the CPU pool gets no expert
SPEC_MIN_PS = (0.3, 0.5, 0.7)
SWEEP_ROUNDS = 3                   # how many times the sweep visits each value (see `sweep`)
# the adaptive tier's candidates (every, swaps, decay) against the engine's own (None): swapping more and remembering
# longer, the rest of the set as the engine has it
# HIP: the shared-expert stream fork, off (the HIP default) against on; an engine environment variable, not an argument
SH_STREAM = "STRATA_SH_STREAM"
ADAPT_CANDIDATES = (None, ("1", "80", "0.97"), ("1", "160", "0.97"))
ADAPT_FLAGS = ("--adapt-every", "--adapt-swaps", "--adapt-decay")
# PR #7180 single-GPU multi-slot batch calibration knobs (flash-next with --batch >= 2)
BATCH_PCIE_FRACS = ("0.00", "0.20", "0.35", "0.55")
BATCH_ENV_KEYS = (
    "STRATA_ELASTIC_SLOTS",
    "STRATA_BATCH_PCIE_FRAC",
    "STRATA_BATCH_QSA_STREAM_OPT",
    "STRATA_BATCH_SIDE_MIXER",
    "STRATA_ADAPT_OVERLAP",
    "STRATA_BATCH_GRAPH_LIMIT",
    "STRATA_MTP_KV_INT8",
    "STRATA_PF_FUSED_KERNELS_ONLY",
    "STRATA_COALESCE_PREFILL",
    "STRATA_COALESCE_TOKENS",
    "STRATA_COALESCE_MAX_EFF",
    "STRATA_COALESCE_WAIT_MS",
    "STRATA_BATCH_MTP_WIDE",
)
# Inkling-2-Mini calibration candidates (feat/inkling-dflash2)
INK_DFLASH_COSTS = ("1.5", "2.0", "2.5", "3.5", "4.5")
INK_DFLASH_MAX_DRAFTS = ("4", "5", "6", "7")
INK_DFLASH_MODES = ("hybrid", "gpu", "stream")
INK_DEC_PCIE_SHARES = ("0.0", "0.25", "0.50", "0.75", "1.0")
INK_TIER_CANDIDATES = (None, ("2", "32"), ("1", "32"))
INK_TIDE_GPU_PCTS = ("20", "35", "42", "55", "70", "85")
INK_SPEC_KV_TOPS = ("24", "32", "36", "48")
INK_SPEC_KV_TAUS = ("0.72", "0.78", "0.85")
INK_CHUNKS = ("1024", "2048", "4096")
INK_GGUF_TCS = ("16", "24", "32")
INK_ENV_KEYS = (
    "STRATA_INK_DFLASH_FIXED",
    "STRATA_INK_DFLASH_COST",
    "STRATA_INK_DFLASH_MAX_DRAFT",
    "STRATA_INK_DFLASH_MODE",
    "STRATA_INK_SPEC",
    "STRATA_INK_VERIFY_FAST_X",
    "STRATA_INK_EXACT",
    "STRATA_INK_DEC_PCIE_SHARE",
    "STRATA_INK_THREADS",
    "STRATA_INK_TIER_ROWS",
    "STRATA_INK_TIER_SWAPS",
    "STRATA_INK_TIDE_GPU_PCT",
    "STRATA_INK_HOST_KV_THREADS",
    "STRATA_INK_SPEC_KV_TOP",
    "STRATA_INK_SPEC_KV_TAU",
    "STRATA_INK_GGUF_TC",
)
MAX_NEW = 128
# the expert tier follows a text over some windows: 128-token answers end before it shows (on a Xeon E5-2673 v3 with
# DDR3, every 1 / 160 / 0.97 measured +0.7% with 128 tokens and +7.9% with 512-token answers), so its step uses these
TIER_MAX_NEW = 512
# --prefill-pipe's values: 0 the buffers' chunks (the engine default), 1 their count evened out, then b/a in tokens
PIPE_VALUES = (0, 1, 768, 1536, 3072, 6144)
PIPE_TOKENS = (2048, 8192)        # fresh prompts read per value (their text: the install's docs/*.md)
PROMPTS = (
    "Write a Python function that merges two sorted lists into one sorted list, with a docstring and two tests.",
    "Explain in two paragraphs how a refrigerator moves heat from inside to outside.",
    "List twelve European capitals with one sentence about each.",
)


class CalibrationCancelled(RuntimeError):
    """An operator requested a stop; no partial sample may enter the report."""


def _check_cancel(cancel_event):
    if cancel_event is not None and cancel_event.is_set():
        raise CalibrationCancelled("calibration cancelled")


def _progress(callback, stage: str, completed: int, total: int):
    if callback is not None:
        callback(stage, completed, total)


def chat_ids(tok, text: str) -> list[int]:
    return tok.encode(f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
                      parse_special=True)


def inkling_chat_ids(tok, text: str) -> list[int]:
    """Encode a calibration prompt for Inkling-2-Mini (o200k channel tokens, falling back to plain encode)."""
    ids = tok.encode(
        f"<|begin_of_text|><|message_user|><|content_text|>{text}<|end_message|>"
        f"<|message_model|><|content_text|>",
        parse_special=True,
    )
    return ids or tok.encode(text, parse_special=False) or [0]


def is_inkling_cfg(cfg: dict) -> bool:
    arch = str(cfg.get("arch") or "").lower()
    exe = str(cfg.get("exe") or "").lower()
    mname = str(cfg.get("model_name") or "").lower()
    if arch in ("inkling2", "inkling2_loop") or "strata-inkling" in exe or "inkling" in mname:
        return True
    args = [str(a) for a in (cfg.get("args") or [])]
    native = arg_value(args, "--native") or arg_value(args, "--model") or ""
    return "inkling" in native.lower()


def load_tokenizer(tpath: Path):
    """Load a Strata tokenizer directory identically to serve/server.py (supports Qwen and Inkling o200k)."""
    import strata_tokenizer as ST
    vocab = json.loads((tpath / "vocab.json").read_text(encoding="utf-8"))
    toks = [None] * len(vocab)
    for t, i in vocab.items():
        toks[i] = t
    merges = (tpath / "merges.txt").read_text(encoding="utf-8").split("\n")
    types = json.loads((tpath / "token_type.json").read_text(encoding="utf-8"))
    tcfg = {}
    try:
        tcfg = json.loads((tpath / "tokenizer.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pass
    if tcfg.get("pre") or tcfg.get("special_ids"):
        return ST.Tokenizer(toks, merges, types, tcfg.get("pre") or "qwen35", tcfg.get("special_ids") or None)
    return ST.Tokenizer(toks, merges, types)


def arg_value(args: list[str], flag: str) -> str | None:
    return args[args.index(flag) + 1] if flag in args and args.index(flag) + 1 < len(args) else None


def with_arg(args: list[str], flag: str, value: str | None) -> list[str]:
    """`args` with `flag value` set (replaced if present), or removed when value is None."""
    out = list(args)
    if flag in out:
        i = out.index(flag)
        del out[i:i + 2]
    if value is not None:
        out += [flag, value]
    return out


def worker_candidates(default: int, extra=()) -> list[int]:
    """The engine's own count, and fewer: two thirds, a half and a quarter (at least 2), plus `extra` (the P-cores
    minus one on a hybrid CPU, one socket's cores minus one on a 2-socket PC), without repeats.  Bench #780 #815
    #707 #674: 4 beat 15 by 28.7% on 8P + 16E; 17-18 beat 35 by ~20% on 2-socket Xeons."""
    c = [default]
    for w in (round(default * 2 / 3), round(default / 2), round(default / 4), *extra):
        if 2 <= w < default and w not in c:
            c.append(w)
    return c


def host_worker_extras() -> list[int]:
    """P-cores - 1 (hybrid CPU) and one socket's cores - 1 (several sockets) of this PC: more counts to try."""
    try:
        import setup
        out = []
        cores, sockets = setup.cpu_cores(), setup.cpu_sockets()
        if cores:
            out.append(cores[0] - 1)
        if sockets and sockets[0] >= 2:
            out.append(sockets[1] - 1)
        return out
    except Exception:
        return []


def doc_prompt(tok, *, inkling: bool = False):
    """`make(i, n)`: a fresh prompt of about n tokens - the same stretch of the docs' text for every i, after a header
    that differs for every i, so no read reuses an earlier one's cache and the reads differ only in their chunks (where
    experts are streamed, the read speed depends on the text: a different stretch per read measured the text)."""
    docs_dir = ROOT / "docs" if (ROOT / "docs").is_dir() else ROOT.parent / "docs"
    text = "\n\n".join(p.read_text(encoding="utf-8", errors="replace") for p in sorted(docs_dir.glob("*.md"))) if docs_dir.is_dir() else ""
    if not text.strip():
        text = "\n\n".join(PROMPTS) * 16
    body = tok.encode(text, parse_special=False) or [0]
    if inkling:
        tail = tok.encode("<|end_message|><|message_model|><|content_text|>", parse_special=True)

        def make(i: int, n: int) -> list[int]:
            head = tok.encode(f"<|begin_of_text|><|message_user|><|content_text|>[calibration read {i}] Summarize:\n",
                              parse_special=True)
            return head + (body * (n // len(body) + 1))[:n] + tail
        return make
    tail = tok.encode("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", parse_special=True)

    def make(i: int, n: int) -> list[int]:
        head = tok.encode(f"<|im_start|>user\n[calibration read {i}] Summarize:\n", parse_special=True)
        return head + (body * (n // len(body) + 1))[:n] + tail
    return make


def measure_pipe(eng, make, say=print) -> tuple[float, dict]:
    """--prefill-pipe on one running engine (a layer split): the prompt read speed of fresh prompts per value, then the
    best against the default (0) in SWEEP_ROUNDS paired rounds (back to back, the order alternating).  It is kept only
    when it is faster in every round and by more than MIN_GAIN in the median: on two RTX 3090 Ti one read can be 20%
    off, and a b/a too small for the rig reads 19-24% slower there.  One pass over the values, not `sweep`'s rounds:
    every value reads the same text (`doc_prompt`), and on four GP100 dies one pass already takes about 4 minutes."""
    reads = [0]

    def rate(v: float) -> float:
        ms = toks = 0.0
        for n in PIPE_TOKENS:
            reads[0] += 1
            sampling = {"temperature": 0, "strata_checkpoint": False, "strata_tune": {"prefill_pipe": v}}
            for _ in eng.generate(make(reads[0], n), 1, sampling, threading.Event()):
                pass
            last = eng.last or {}
            ms += float(last.get("prompt_ms") or 0.0)
            toks += float(last.get("prompt_read") or (last.get("prompt_tokens") or 0) - (last.get("reused") or 0))
        return toks / (ms / 1000.0) if ms > 0 and toks > 0 else 0.0

    rate(0)                                            # the first long read after a start faults the weights in
    by_value = {}
    for v in PIPE_VALUES:
        by_value[v] = [rate(v)]
        say(f"    prompt chunks {'off' if v == 0 else 'evened out' if v == 1 else f'b/a {v}'}: {by_value[v][0]:.0f} tok/s")
    best = max(by_value, key=lambda k: by_value[k][0])
    confirm = {0: [], best: []}
    chosen = 0
    if best != 0:
        for r in range(SWEEP_ROUNDS):
            for k in ((0, best) if r % 2 == 0 else (best, 0)):
                confirm[k].append(rate(k))
        gains = [c / d - 1.0 for d, c in zip(confirm[0], confirm[best]) if d > 0]
        if len(gains) == SWEEP_ROUNDS and min(gains) > 0.0 and statistics.median(gains) > MIN_GAIN:
            chosen = best
    return chosen, {"pipe_sweep": {str(k): v for k, v in by_value.items()},
                    "pipe_confirm": {str(k): v for k, v in confirm.items()}}


def pick(measured: dict, default_key, min_gain: float = MIN_GAIN):
    """The key with the best median tok/s, or `default_key` unless the best beats it by more than min_gain."""
    med = {k: statistics.median(v) for k, v in measured.items() if v}
    if not med or default_key not in med:
        return default_key
    best = max(med, key=med.get)
    return best if med[best] > med[default_key] * (1.0 + min_gain) else default_key


class Session:
    """One running engine: measure decode tok/s for a setting (the median of the prompts' rates)."""

    def __init__(self, engine, ids_list, cancel_event=None):
        self.engine = engine
        self.ids_list = ids_list
        self.cancel_event = cancel_event

    def rate(self, tune: dict | None = None, max_new: int | None = None) -> float:
        rates = []
        for ids in self.ids_list:
            _check_cancel(self.cancel_event)
            sampling = {"temperature": 0}
            if tune:
                sampling["strata_tune"] = tune
            n = sum(1 for t in self.engine.generate(ids, max_new or MAX_NEW, sampling,
                                                   self.cancel_event or threading.Event())
                    if t is not None)
            _check_cancel(self.cancel_event)
            ms = (self.engine.last or {}).get("decode_ms") or 0.0
            if n > 8 and ms > 0:
                rates.append(n / (ms / 1000.0))
        return statistics.median(rates) if rates else 0.0

    def warm_up(self, rounds: int = 2):
        for _ in range(rounds):
            self.rate()

    def batch_rate(self, concurrency: int, max_new: int | None = None,
                   prompts: list[list[int]] | None = None) -> float:
        """Aggregate decode tok/s across `concurrency` simultaneous requests (exercises multi-slot batching)."""
        n_req = max(2, int(concurrency))
        gen_n = max_new or MAX_NEW
        req_ids = prompts if prompts and len(prompts) >= n_req else [
            self.ids_list[i % len(self.ids_list)] for i in range(n_req)
        ]
        counts = [0] * n_req
        rates = [0.0] * n_req
        errors: list[BaseException] = []
        cancel = self.cancel_event or threading.Event()

        def worker(i: int) -> None:
            try:
                sampling = {"temperature": 0}
                n = sum(1 for t in self.engine.generate(req_ids[i], gen_n, sampling, cancel) if t is not None)
                counts[i] = n
                last = getattr(self.engine, "last", None) or {}
                ms = float(last.get("decode_ms") or 0.0)
                if n > 8 and ms > 0:
                    rates[i] = n / (ms / 1000.0)
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        _check_cancel(self.cancel_event)
        threads = [threading.Thread(target=worker, args=(i,), daemon=True) for i in range(n_req)]
        t0 = time.monotonic()
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        wall = time.monotonic() - t0
        _check_cancel(self.cancel_event)
        if errors:
            raise errors[0]
        if min(counts) <= 8:
            return 0.0
        # Prefer engine-reported decode rates when wall-clock is near-instant (unit test fakes);
        # otherwise use real aggregate tokens / wall time.
        if wall < 0.005 and all(r > 0 for r in rates):
            return sum(rates)
        return sum(counts) / wall if wall > 0 else 0.0

    def prompt_decode_rate(self, ids: list[int], max_new: int = 64) -> tuple[float, float]:
        """Measure (prompt_tok_s, decode_tok_s) on one prompt (used for Inkling long-context Host-KV & chunk tuning)."""
        _check_cancel(self.cancel_event)
        sampling = {"temperature": 0, "strata_checkpoint": False}
        n = sum(1 for t in self.engine.generate(ids, max_new, sampling,
                                                self.cancel_event or threading.Event())
                if t is not None)
        _check_cancel(self.cancel_event)
        last = getattr(self.engine, "last", None) or {}
        p_ms = float(last.get("prompt_ms") or 0.0)
        p_tok = float(last.get("prompt_read") or (last.get("prompt_tokens") or len(ids)) - (last.get("reused") or 0))
        d_ms = float(last.get("decode_ms") or 0.0)
        p_rate = p_tok / (p_ms / 1000.0) if p_ms > 0 and p_tok > 0 else 0.0
        d_rate = n / (d_ms / 1000.0) if n > 8 and d_ms > 0 else 0.0
        return p_rate, d_rate


def _call_start(start_engine, args: list[str], env: dict[str, str] | None = None):
    """Invoke `start_engine(args, env)` when `env` is given, keeping 1-arg test factories working."""
    if not env:
        return start_engine(args)
    try:
        return start_engine(args, env)
    except TypeError:
        return start_engine(args)


def run(cfg: dict, say=print, start_engine=None, *, progress=None, cancel_event=None) -> dict:
    """Measure on the engine `cfg` describes; returns {"settings": {flag: value}, "env": {...}, "report": {...}}.
    `start_engine(args)` returns a started engine (serve.server.StrataEngine or a stand-in in tests).
    A supplied factory manages its own auxiliary resources."""
    with contextlib.ExitStack() as resources:
        if start_engine is None:
            from serve.server import StrataEngine, Vision, child_env, vision_env
            env = child_env(cfg)
            if cfg.get("vision"):
                vcfg = {k: (os.path.abspath(os.path.join(cfg.get("cwd") or ".", v))
                            if k in ("exe", "mmproj", "model") and isinstance(v, str) and not os.path.isabs(v) else v)
                        for k, v in cfg["vision"].items()}
                if vcfg.get("elastic") is True and cfg.get("vram_elastic") is not True:
                    vcfg["elastic"] = False     # as serving: without "vram_elastic" the encoder starts with the model
                log = resources.enter_context(open(cfg["log"], "a", encoding="utf-8")) if cfg.get("log") else None
                vision = Vision(vcfg, log=log, env=vision_env(cfg, env))
                resources.callback(vision.shutdown)

            def start_engine(args, env=None):
                e = child_env(cfg)
                for k, v in (env or {}).items():
                    if v is None:
                        e.pop(k, None)
                    else:
                        e[k] = str(v)
                return StrataEngine(cfg["exe"], args, cwd=cfg.get("cwd"), log=cfg.get("log"), env=e)
        tok = load_tokenizer(Path(cfg["tokenizer"]))
        if is_inkling_cfg(cfg):
            ids_list = [inkling_chat_ids(tok, p) for p in PROMPTS]
            base_env = {k: v for k, v in os.environ.items() if k.startswith(("STRATA_INK_", "STRATA_INKLING_"))}
            for k, v in (cfg.get("env") or {}).items():
                if v is not None:
                    base_env[str(k)] = str(v)
            return measure_inkling(
                engine_args(cfg), ids_list, start_engine, say,
                base_env=base_env, long_prompt=doc_prompt(tok, inkling=True),
                progress=progress, cancel_event=cancel_event,
            )
        ids_list = [chat_ids(tok, p) for p in PROMPTS]
        if progress is None and cancel_event is None:
            return measure(engine_args(cfg), ids_list, start_engine, say, host_worker_extras(), doc_prompt(tok),
                           hip=cfg.get("backend") == "hip")
        return measure(engine_args(cfg), ids_list, start_engine, say, host_worker_extras(), doc_prompt(tok),
                       hip=cfg.get("backend") == "hip", progress=progress, cancel_event=cancel_event)


def engine_args(cfg: dict) -> list[str]:
    """The arguments the server starts this config's engine with (serve.server.engine_args), so the tuning measures
    the engine as it runs.  #447: this used to read any "gpu" list as a layer split and add --layer-split auto, which
    broke a one-card config with a helper card for the expert tier ("gpu": [0] + --expert-cache-device1: the engine
    refuses a split that leaves no card without a stage), missed the "0,2" spelling, and ignored split_skip_if_fits.
    #5720: with the engine program, as the server passes it: the drafter pack follows the program (a selector-Q4 pack
    only for one that reads it), so without it the sweep engines started with another pack than the server's."""
    from serve.server import engine_args as server_args
    return server_args(cfg, cfg.get("exe"))


def engine_error(log: str | None, since: int = 0) -> str | None:
    """#447: the engine's own reason for a failed start - the last line of its log written after byte `since` that is
    its own ("strata ..." or "ERR ..."), else the last line there; None without a log or a new line."""
    if not log:
        return None
    try:
        with open(log, "rb") as f:
            f.seek(since)
            lines = [x.strip() for x in f.read()[-16384:].decode("utf-8", "replace").splitlines() if x.strip()]
    except OSError:
        return None
    return next((x for x in reversed(lines) if x.startswith(("strata", "ERR"))), lines[-1] if lines else None)


def sweep(s, values: list, base_tune: dict, key: str, label: str, say,
          progress=None, stage: str | None = None) -> dict:
    """Every value, `SWEEP_ROUNDS` times, one round visiting all of them and every other round in reverse order.

    A single rate per value cannot order neighbours.  #1332 has 0.75 to 0.95 inside each other's noise at 72.7,
    69.0, 71.0 and 71.9, and that box moved 8-28% between engine starts at an unchanged setting; a 5080/Xeon box
    reports +9.57 tok/s between two blocks at an unchanged setting (p = 0.00004), larger than the effect being
    hunted.  Rotating the values inside one engine start puts that drift on every value the same number of times,
    and the median over the rounds keeps a single bad sample from deciding.  The caller takes the winner from the
    medians, so every value keeps the same chance the others had.
    """
    out = {v: [] for v in values}
    if stage is not None:
        _progress(progress, stage, 0, len(values) * SWEEP_ROUNDS)
    completed = 0
    for r in range(SWEEP_ROUNDS):
        for v in (values if r % 2 == 0 else values[::-1]):
            out[v].append(s.rate({**base_tune, key: v}))
            completed += 1
            if stage is not None:
                _progress(progress, stage, completed, len(values) * SWEEP_ROUNDS)
        say(f"    round {r + 1}/{SWEEP_ROUNDS} {label}: " +
            "  ".join(f"{v:g} {out[v][-1]:.1f}" for v in values))
    med = {v: statistics.median(out[v]) for v in values}
    say(f"    {label}, median of {SWEEP_ROUNDS}: " +
        ", ".join(f"{v:g}: {med[v]:.1f} ({min(out[v]):.1f}-{max(out[v]):.1f})" for v in values) +
        f" -> best {max(med, key=lambda k: med[k]):g}")
    return out


def measure(base_args: list[str], ids_list, start_engine, say=print, extra_workers=(), long_prompt=None, hip: bool = False,
            *, progress=None, cancel_event=None) -> dict:
    t0 = time.time()
    report: dict = {}
    _check_cancel(cancel_event)
    _progress(progress, "loading", 0, 1)
    say("  Loading the model for the measurements ...")
    base_args = apply(base_args, {})                   # the product defaults: what the measurements must beat
    eng = start_engine(base_args)
    try:
        info = dict(getattr(eng, "info", {}) or {})
        d_pcie = float(info.get("pcie_frac", 0.55))
        d_minp = float(info.get("spec_min_p", 0.5))
        d_workers = int(info.get("pool_workers", 0)) or None
        s = Session(eng, ids_list, cancel_event)
        s.warm_up()
        _progress(progress, "loading", 1, 1)
        # 0. a layer split's prompt chunks (prompt read speed; independent of the decode settings below)
        pipe = 0
        # the engine's own count of prompt stages where it reports one (a split can leave one, e.g.
        # --split-skip-if-fits), else the flag
        stages = info.get("prefill_stages")
        split = stages > 1 if isinstance(stages, int) else "--layer-split" in base_args
        if long_prompt is not None and split:
            say("  Measuring the prompt chunks of the layer split ...")
            pipe, rep_pipe = measure_pipe(eng, long_prompt, say)
            report.update(rep_pipe)
        # 1. the PCIe share, at the default draft floor
        by_pcie = sweep(s, sorted(set(PCIE_FRACS) | {round(d_pcie, 2)}), {"spec_min_p": d_minp}, "pcie_frac",
                        "PCIe share", say, progress, "pcie_share")
        best_pcie = max(by_pcie, key=lambda k: statistics.median(by_pcie[k]))
        # 2. the draft floor, at that share
        by_minp = sweep(s, sorted(set(SPEC_MIN_PS) | {round(d_minp, 2)}), {"pcie_frac": best_pcie}, "spec_min_p",
                        "draft floor", say, progress, "draft_floor")
        best_minp = max(by_minp, key=lambda k: statistics.median(by_minp[k]))
        # 3. the winner against the default, interleaved, the same number of rounds
        dflt, cand = (round(d_pcie, 2), round(d_minp, 2)), (best_pcie, best_minp)
        confirm = {dflt: [], cand: []}
        confirm_total = SWEEP_ROUNDS * 2 if cand != dflt else 1
        _progress(progress, "confirmation", 0, confirm_total)
        if cand != dflt:
            for _ in range(SWEEP_ROUNDS):
                for k in (dflt, cand):
                    confirm[k].append(s.rate({"pcie_frac": k[0], "spec_min_p": k[1]}))
                    _progress(progress, "confirmation", sum(map(len, confirm.values())), confirm_total)
        else:
            _progress(progress, "confirmation", 1, 1)
        chosen = pick(confirm, dflt) if cand != dflt else dflt
        report.update(default={"pcie_frac": dflt[0], "spec_min_p": dflt[1], "pool_workers": d_workers},
                      pcie_sweep={str(k): v for k, v in by_pcie.items()},
                      min_p_sweep={str(k): v for k, v in by_minp.items()},
                      confirm={f"{k[0]}/{k[1]}": v for k, v in confirm.items()})
    finally:
        close(eng)
    settings = {}
    if pipe:
        settings["--prefill-pipe"] = str(int(pipe))
    if chosen != dflt:
        settings["--pcie-frac"] = f"{chosen[0]:.2f}"
        settings["--spec-min-p"] = f"{chosen[1]:.2f}"
    base_rate = statistics.median(confirm[chosen]) if confirm.get(chosen) else None
    # 4. fewer CPU workers (a restart each), with the chosen settings.  #1337's rule covers a death during a
    # measurement too: an engine that exits mid-rate is that candidate losing; the measurements so far stay.
    if d_workers and len(worker_candidates(d_workers, extra_workers)) > 1:
        tuned = with_arg(with_arg(base_args, "--pcie-frac", f"{chosen[0]:.2f}"), "--spec-min-p", f"{chosen[1]:.2f}")
        by_workers = {}
        workers = worker_candidates(d_workers, extra_workers)
        _progress(progress, "cpu_workers", 0, len(workers))
        for index, w in enumerate(workers, 1):
            _check_cancel(cancel_event)
            say(f"  Measuring with {w} CPU workers (restarts the engine) ...")
            measure_candidate(start_engine, with_arg(tuned, "--pool-workers", None if w == d_workers else str(w)),
                              f"{w} workers", say, report, by_workers, w, ids_list, cancel_event=cancel_event)
            _progress(progress, "cpu_workers", index, len(workers))
        report["workers"] = {str(k): v for k, v in by_workers.items()}
        w_best = pick(by_workers, d_workers) if by_workers else d_workers
        if w_best != d_workers:
            settings["--pool-workers"] = str(w_best)
            base_rate = statistics.median(by_workers[w_best])
        elif by_workers.get(d_workers):
            base_rate = statistics.median(by_workers[d_workers])
    else:
        _progress(progress, "cpu_workers", 1, 1)
    # 5. the adaptive expert tier (a restart each), with everything chosen so far.  A candidate whose engine dies
    # during its own measurement is dropped like a failed start (#1337); the other candidates and every earlier
    # result survive.
    tuned = apply(base_args, settings)
    by_adapt = {}
    _progress(progress, "expert_tier", 0, len(ADAPT_CANDIDATES))
    for index, cand in enumerate(ADAPT_CANDIDATES, 1):
        _check_cancel(cancel_event)
        key = "default" if cand is None else "/".join(cand)
        args = tuned
        for flag, v in zip(ADAPT_FLAGS, cand or (None,) * len(ADAPT_FLAGS)):
            args = with_arg(args, flag, v)
        say(f"  Measuring the expert tier {'(the engine default)' if cand is None else 'every ' + cand[0] + ', ' + cand[1] + ' swaps, decay ' + cand[2]} (restarts the engine) ...")
        measure_candidate(start_engine, args, "the expert tier " + key, say, report, by_adapt, key, ids_list,
                          TIER_MAX_NEW, cancel_event=cancel_event)
        _progress(progress, "expert_tier", index, len(ADAPT_CANDIDATES))
    a_best = pick(by_adapt, "default") if by_adapt else "default"
    report["adapt"] = by_adapt
    if a_best != "default":
        for flag, v in zip(ADAPT_FLAGS, a_best.split("/")):
            settings[flag] = v
        base_rate = statistics.median(by_adapt[a_best])
    elif by_adapt.get("default"):
        base_rate = statistics.median(by_adapt["default"])
    # 6. HIP: the shared-expert stream fork (a restart each), with everything chosen so far.  Both values are set
    # explicitly, so a value the config carried before does not decide the baseline.
    env = {}
    tuned = apply(base_args, settings)
    if hip and fork_is_unsafe(tuned):
        # #3895: one Windows RX 6000 PC faulted the engine on the first request with the fork and KV streaming together. The fork is off by
        # default on AMD, so skipping the measurement changes nothing; whoever wants it sets the variable by hand.
        say("  Not measuring the shared expert on its own stream: on Windows with KV streaming (--kv-resident) it made the engine fail on the first "
            f"request on one PC (#3895). To try it anyway, put {SH_STREAM}=1 in the config's env.")
        report["sh_stream_skipped"] = "windows with --kv-resident"
    elif hip:
        by_fork = {}
        for v in ("0", "1"):
            _check_cancel(cancel_event)
            say(f"  Measuring the shared expert {'on its own stream' if v == '1' else 'on the main stream (the AMD default)'}"
                " (restarts the engine) ...")
            measure_candidate(lambda a: start_engine(a, {SH_STREAM: v}), tuned, f"{SH_STREAM}={v}", say, report,
                              by_fork, v, ids_list, cancel_event=cancel_event)
        report["sh_stream"] = by_fork
        if pick(by_fork, "0") == "1":
            env[SH_STREAM] = "1"
            base_rate = statistics.median(by_fork["1"])
        elif by_fork.get("0"):
            base_rate = statistics.median(by_fork["0"])
    report["sh_stream_chosen"] = env.get(SH_STREAM)
    # 7. Single-GPU multi-slot batch optimizations (PR #7180): elastic VMM slots, per-window batch PCIe split,
    # companion batch flags, MTP INT8 KV, graph LRU cap, and shared-prefix coalesced prefill.
    # Skipped completely on solo (1-slot) configs and layer splits so solo calibration is untouched.
    batch_arg = arg_value(tuned, "--batch")
    batch_n = int(batch_arg) if (batch_arg and batch_arg.isdigit()) else int(info.get("batch_slots") or 0)
    if batch_n >= 2 and not split:
        conc = min(batch_n, 8)
        say(f"  Measuring multi-slot batch settings ({conc} concurrent slots, single GPU) ...")
        _calibrate_flash_batch(
            start_engine, tuned, env, ids_list, conc, batch_n, say, report,
            long_prompt=long_prompt, hip=hip, progress=progress, cancel_event=cancel_event,
        )
        if report.get("batch_tok_s"):
            base_rate = report["batch_tok_s"]
    report["seconds"] = round(time.time() - t0)
    report["tok_s"] = round(base_rate, 1) if base_rate else None
    _check_cancel(cancel_event)
    return {"settings": settings, "env": env, "report": report}


def _measure_batch_cand(start_engine, args: list[str], env_ov: dict[str, str], what: str, say, report: dict,
                        by_batch: dict, by_solo: dict, key, ids_list, concurrency: int,
                        prompts: list[list[int]] | None = None, max_new: int | None = None, cancel_event=None):
    """Restart with `(args, env_ov)` and measure both solo and `concurrency`-slot batch rates."""
    e = restart(lambda a: _call_start(start_engine, a, env_ov), args, what, say, report)
    if e is None:
        return
    try:
        s = Session(e, ids_list, cancel_event)
        s.warm_up(1)
        solo_r = s.rate(max_new=max_new)
        b1 = s.batch_rate(concurrency, max_new=max_new, prompts=prompts)
        b2 = s.batch_rate(concurrency, max_new=max_new, prompts=prompts)
        by_solo[key] = [solo_r]
        by_batch[key] = [b1, b2]
        say(f"    {what}: solo {solo_r:.1f} tok/s, {concurrency}x batch {statistics.median(by_batch[key]):.1f} tok/s")
    except CalibrationCancelled:
        raise
    except Exception as exc:  # noqa: BLE001
        why = first_line(exc)
        say(f"    the engine died while measuring {what}: {why} - this candidate is dropped, "
            "the earlier results are kept")
        report.setdefault("failed_starts", {})[what] = why
    finally:
        close(e)


def _calibrate_flash_batch(start_engine, tuned: list[str], env: dict[str, str], ids_list, conc: int, batch_n: int,
                           say, report: dict, *, long_prompt=None, hip: bool = False,
                           progress=None, cancel_event=None) -> None:
    """PR #7180 single-GPU multi-slot calibration: elastic slots, batch QSA/mixer, batch PCIe split,
    MTP INT8 KV, CUDA graph LRU limit, and shared-prefix coalesced prefill."""
    cur_env = dict(env)
    batch_report: dict = {"concurrency": conc, "batch_slots": batch_n}
    best_batch_rate = None

    # 7a. On-demand VMM elastic batch slots (CUDA single-GPU with --kv-resident)
    if not hip and arg_value(tuned, "--kv-resident") is not None:
        _progress(progress, "batch_elastic_slots", 0, 2)
        by_b: dict = {}
        by_s: dict = {}
        for idx, val in enumerate(("0", "1"), 1):
            _check_cancel(cancel_event)
            _measure_batch_cand(start_engine, tuned, {**cur_env, "STRATA_ELASTIC_SLOTS": val},
                                f"STRATA_ELASTIC_SLOTS={val}", say, report, by_b, by_s, val,
                                ids_list, conc, cancel_event=cancel_event)
            _progress(progress, "batch_elastic_slots", idx, 2)
        batch_report["elastic_slots"] = {"batch": by_b, "solo": by_s}
        b0 = statistics.median(by_b["0"]) if by_b.get("0") else 0.0
        b1 = statistics.median(by_b["1"]) if by_b.get("1") else 0.0
        s0 = statistics.median(by_s["0"]) if by_s.get("0") else 0.0
        s1 = statistics.median(by_s["1"]) if by_s.get("1") else 0.0
        batch_wins = b0 > 0 and b1 > b0 * (1.0 + MIN_GAIN) and (s0 <= 0 or s1 >= s0 * 0.98)
        solo_wins = s0 > 0 and s1 > s0 * (1.0 + MIN_GAIN) and (b0 <= 0 or b1 >= b0 * 0.98)
        if batch_wins or solo_wins:
            cur_env["STRATA_ELASTIC_SLOTS"] = "1"
            env["STRATA_ELASTIC_SLOTS"] = "1"
            best_batch_rate = b1
        elif b0 > 0:
            best_batch_rate = b0

    # 7b. Companion batch optimizations: QSA stream opt + side mixer
    by_b, by_s = {}, {}
    for val in ("0", "1"):
        _check_cancel(cancel_event)
        ov = {**cur_env, "STRATA_BATCH_QSA_STREAM_OPT": val, "STRATA_BATCH_SIDE_MIXER": val}
        _measure_batch_cand(start_engine, tuned, ov, f"batch_qsa_side_mixer={val}", say, report,
                            by_b, by_s, val, ids_list, conc, cancel_event=cancel_event)
    batch_report["qsa_side_mixer"] = by_b
    if pick(by_b, "0") == "1":
        cur_env["STRATA_BATCH_QSA_STREAM_OPT"] = "1"
        cur_env["STRATA_BATCH_SIDE_MIXER"] = "1"
        env["STRATA_BATCH_QSA_STREAM_OPT"] = "1"
        env["STRATA_BATCH_SIDE_MIXER"] = "1"
        best_batch_rate = statistics.median(by_b["1"])

    # 7c. Per-window batch PCIe split (S >= 2 only, preserves solo fast path)
    _progress(progress, "batch_pcie_frac", 0, len(BATCH_PCIE_FRACS))
    by_b, by_s = {}, {}
    for idx, val in enumerate(BATCH_PCIE_FRACS, 1):
        _check_cancel(cancel_event)
        _measure_batch_cand(start_engine, tuned, {**cur_env, "STRATA_BATCH_PCIE_FRAC": val},
                            f"STRATA_BATCH_PCIE_FRAC={val}", say, report, by_b, by_s, val,
                            ids_list, conc, cancel_event=cancel_event)
        _progress(progress, "batch_pcie_frac", idx, len(BATCH_PCIE_FRACS))
    batch_report["batch_pcie_frac"] = by_b
    best_bp = pick(by_b, "0.00") if by_b else "0.00"
    if best_bp != "0.00":
        cur_env["STRATA_BATCH_PCIE_FRAC"] = best_bp
        env["STRATA_BATCH_PCIE_FRAC"] = best_bp
        best_batch_rate = statistics.median(by_b[best_bp])

    # 7d. MTP INT8 KV ring (when --mtp is configured)
    if arg_value(tuned, "--mtp") is not None:
        by_b, by_s = {}, {}
        for val in ("0", "1"):
            _check_cancel(cancel_event)
            _measure_batch_cand(start_engine, tuned, {**cur_env, "STRATA_MTP_KV_INT8": val},
                                f"STRATA_MTP_KV_INT8={val}", say, report, by_b, by_s, val,
                                ids_list, conc, cancel_event=cancel_event)
        batch_report["mtp_kv_int8"] = by_b
        if pick(by_b, "0") == "1":
            cur_env["STRATA_MTP_KV_INT8"] = "1"
            env["STRATA_MTP_KV_INT8"] = "1"
            best_batch_rate = statistics.median(by_b["1"])

    # 7e. CUDA batch graph LRU bound (useful at >= 8 slots to prevent graph VRAM bloat)
    if not hip and batch_n >= 8:
        by_b, by_s = {}, {}
        for val in ("0", "16"):
            _check_cancel(cancel_event)
            _measure_batch_cand(start_engine, tuned, {**cur_env, "STRATA_BATCH_GRAPH_LIMIT": val},
                                f"STRATA_BATCH_GRAPH_LIMIT={val}", say, report, by_b, by_s, val,
                                ids_list, conc, cancel_event=cancel_event)
        batch_report["batch_graph_limit"] = by_b
        if (not by_b.get("0") and by_b.get("16")) or pick(by_b, "0") == "16":
            cur_env["STRATA_BATCH_GRAPH_LIMIT"] = "16"
            env["STRATA_BATCH_GRAPH_LIMIT"] = "16"
            best_batch_rate = statistics.median(by_b["16"])

    # 7f. Shared-prefix coalesced prefill (when >= 4 slots and long_prompt available)
    if batch_n >= 4 and long_prompt is not None:
        shared = long_prompt(900, 4096)
        shared_prompts = [shared + ids_list[i % len(ids_list)] for i in range(conc)]
        by_b, by_s = {}, {}
        co_n = str(min(batch_n, 12))
        for label, ov_extra in (
            ("off", {"STRATA_COALESCE_PREFILL": "0", "STRATA_PF_FUSED_KERNELS_ONLY": "0"}),
            ("on", {"STRATA_PF_FUSED_KERNELS_ONLY": "1", "STRATA_COALESCE_PREFILL": co_n,
                    "STRATA_COALESCE_TOKENS": "32768", "STRATA_COALESCE_MAX_EFF": "2500",
                    "STRATA_COALESCE_WAIT_MS": "50"}),
        ):
            _check_cancel(cancel_event)
            _measure_batch_cand(start_engine, tuned, {**cur_env, **ov_extra},
                                f"coalesce_prefill={label}", say, report, by_b, by_s, label,
                                ids_list, conc, prompts=shared_prompts, cancel_event=cancel_event)
        batch_report["coalesce_prefill"] = by_b
        if pick(by_b, "off") == "on":
            for k, v in (
                ("STRATA_PF_FUSED_KERNELS_ONLY", "1"),
                ("STRATA_COALESCE_PREFILL", co_n),
                ("STRATA_COALESCE_TOKENS", "32768"),
                ("STRATA_COALESCE_MAX_EFF", "2500"),
                ("STRATA_COALESCE_WAIT_MS", "50"),
            ):
                cur_env[k] = v
                env[k] = v

    report["batch"] = batch_report
    if best_batch_rate:
        report["batch_tok_s"] = round(best_batch_rate, 1)


def _inkling_host_thread_candidates(host_cpus: int) -> list[int]:
    """Candidate CPU thread counts for Inkling Host-KV AVX2 attention (including >16 cores on EPYC/Xeon)."""
    cap = max(4, min(32, int(host_cpus)))
    raw = [8, 12, 16, round(cap * 3 / 4), cap]
    out: list[int] = []
    for n in raw:
        if 4 <= n <= cap and n not in out:
            out.append(n)
    return sorted(out)


def _measure_inkling_cand(start_engine, args: list[str], env_ov: dict[str, str], what: str, say, report: dict,
                          by: dict, key, ids_list, *, long_ids: list[int] | None = None,
                          metric_kind: str = "decode", max_new: int | None = None, cancel_event=None):
    """Restart Inkling with `(args, env_ov)` and measure short decode, long-context decode, or prompt speed."""
    e = restart(lambda a: _call_start(start_engine, a, env_ov), args, what, say, report)
    if e is None:
        return
    try:
        s = Session(e, ids_list, cancel_event)
        s.warm_up(1)
        if metric_kind == "long_decode" and long_ids is not None:
            _p1, d1 = s.prompt_decode_rate(long_ids, max_new=max_new or 64)
            _p2, d2 = s.prompt_decode_rate(long_ids, max_new=max_new or 64)
            vals = [v for v in (d1, d2) if v > 0]
            if vals:
                by[key] = vals
                say(f"    {what} (long-ctx decode): {statistics.median(vals):.1f} tok/s")
        elif metric_kind == "prompt" and long_ids is not None:
            p1, d1 = s.prompt_decode_rate(long_ids, max_new=16)
            p2, d2 = s.prompt_decode_rate(long_ids, max_new=16)
            vals = [v for v in (p1, p2) if v > 0]
            if vals:
                by[key] = vals
                say(f"    {what} (prompt): {statistics.median(vals):.1f} tok/s (decode {max(d1, d2):.1f})")
        else:
            by[key] = [s.rate(max_new=max_new), s.rate(max_new=max_new)]
            say(f"    {what}: {statistics.median(by[key]):.1f} tok/s")
    except CalibrationCancelled:
        raise
    except Exception as exc:  # noqa: BLE001
        why = first_line(exc)
        say(f"    the engine died while measuring {what}: {why} - this candidate is dropped, "
            "the earlier results are kept")
        report.setdefault("failed_starts", {})[what] = why
    finally:
        close(e)


def _inkling_log_facts(eng) -> dict:
    """Read Inkling engine startup facts (host experts, VRAM KV pool tokens, DFlash2 mode) from the engine's log."""
    import re
    log_path = getattr(eng, "log_path", None)
    if not log_path:
        return {}
    try:
        with open(log_path, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - 65536))
            text = f.read().decode("utf-8", "replace")
    except OSError:
        return {}
    out: dict = {}
    m = re.findall(r"experts=\d+[^\n/]*/\s*(\d+)\s+host", text)
    if m:
        out["inkling_host_experts"] = int(m[-1])
    m = re.findall(r"shared VRAM pool = \d+ blocks \((\d+) tokens", text)
    if m:
        out["inkling_kv_vram_tokens"] = int(m[-1])
    m = re.findall(r"\[InkDFlash2\]\s+Ready\s+\(mode=(\w+)", text)
    if m:
        out["inkling_dflash2"] = m[-1]
    return out


def measure_inkling(base_args: list[str], ids_list, start_engine, say=print, *,
                    base_env: dict[str, str] | None = None, long_prompt=None,
                    host_cpus: int | None = None, progress=None, cancel_event=None) -> dict:
    """Thorough calibration for Inkling-2-Mini (feat/inkling-dflash2):
    - --kv bf16c lossless BF16 exponent-packed KV cache (+69% VRAM pool)
    - DFlash2 speculative drafter governor (adaptive vs fixed, cost, max_draft, mode, verify_fast_x)
    - Hybrid cold-expert lane, PCIe share, CPU threads, and adaptive expert tier
    - Long-context Host-KV: TideCache PCIe/CPU split (STRATA_INK_TIDE_GPU_PCT), AVX2 threads, FreeKV Top-K/Tau
    - Prefill chunk size (--chunk) and GGUF Tensor Core threshold (STRATA_INK_GGUF_TC)
    - Final interleaved confirmation against the baseline.
    """
    t0 = time.time()
    report: dict = {"family": "inkling-2-mini"}
    settings: dict[str, str] = {}
    env: dict[str, str] = {}
    cur_args = list(base_args)
    cur_env = dict(base_env or {})
    cpus = int(host_cpus or os.cpu_count() or 16)

    _check_cancel(cancel_event)
    _progress(progress, "loading", 0, 1)
    say("  Loading Inkling-2-Mini for baseline measurement ...")
    eng = _call_start(start_engine, cur_args, cur_env)
    try:
        info = _inkling_log_facts(eng)
        info.update(dict(getattr(eng, "info", {}) or {}))
        s = Session(eng, ids_list, cancel_event)
        s.warm_up(1)
        base_short = [s.rate(), s.rate()]
        _progress(progress, "loading", 1, 1)
    finally:
        close(eng)

    max_ctx_raw = arg_value(cur_args, "--max-context")
    max_ctx = int(max_ctx_raw) if (max_ctx_raw and max_ctx_raw.isdigit()) else int(info.get("max_context") or 32768)
    kv_cur = (arg_value(cur_args, "--kv") or "fp16").lower()
    kv_vram_tok = int(info.get("inkling_kv_vram_tokens") or 0)
    host_experts = int(info.get("inkling_host_experts") or 0)
    has_dflash2 = bool(cur_env.get("STRATA_INK_DFLASH_PACK") or info.get("inkling_dflash2"))
    spec_kv_on = cur_env.get("STRATA_INK_SPEC_KV") == "1"
    is_gguf = any(str(a).lower().endswith(".gguf") for a in cur_args)

    long_ids = None
    if long_prompt is not None and max_ctx >= 131072:
        # Fill past the VRAM KV pool so Host-KV slabs + TideCache / FreeKV genuinely engage!
        target_ctx = min(max_ctx - 1024, max(kv_vram_tok + 32768, 131072))
        if target_ctx >= 32768:
            long_ids = long_prompt(100, target_ctx)
            report["long_context_tokens"] = target_ctx

    base_rate = statistics.median(base_short) if base_short else 0.0
    report["default"] = {
        "kv": kv_cur, "max_context": max_ctx, "host_experts": host_experts,
        "dflash2": has_dflash2, "spec_kv": spec_kv_on, "short_tok_s": base_short,
    }
    say(f"  Baseline Inkling-2-Mini decode: {base_rate:.1f} tok/s (kv={kv_cur}, ctx={max_ctx}, host_experts={host_experts}, dflash2={has_dflash2})")

    # Stage 1: --kv bf16c lossless exponent-packed KV cache
    if kv_cur != "bf16c" and (max_ctx > 32768 or int(arg_value(cur_args, "--parallel") or 1) >= 2):
        _progress(progress, "inkling_kv", 0, 2)
        by_kv: dict = {}
        mk = "long_decode" if long_ids is not None else "decode"
        for idx, kfmt in enumerate((kv_cur, "bf16c"), 1):
            _check_cancel(cancel_event)
            _measure_inkling_cand(start_engine, with_arg(cur_args, "--kv", kfmt), cur_env,
                                  f"--kv {kfmt}", say, report, by_kv, kfmt, ids_list,
                                  long_ids=long_ids, metric_kind=mk, cancel_event=cancel_event)
            _progress(progress, "inkling_kv", idx, 2)
        report["kv"] = by_kv
        if pick(by_kv, kv_cur) == "bf16c":
            settings["--kv"] = "bf16c"
            cur_args = with_arg(cur_args, "--kv", "bf16c")
            kv_cur = "bf16c"

    # Stage 2: DFlash2 speculative drafter governor & mode
    if has_dflash2:
        # 2a. Adaptive vs fixed draft length
        by_df_gov: dict = {}
        cur_fixed = cur_env.get("STRATA_INK_DFLASH_FIXED", "0")
        _progress(progress, "inkling_dflash2", 0, 2)
        for idx, (label, ov) in enumerate((
            ("fixed", {**cur_env, "STRATA_INK_DFLASH_FIXED": "1"}),
            ("adaptive", {**cur_env, "STRATA_INK_DFLASH_FIXED": "0", "STRATA_INK_SPEC": "adapt"}),
        ), 1):
            _check_cancel(cancel_event)
            _measure_inkling_cand(start_engine, cur_args, ov, f"DFlash2 {label}", say, report,
                                  by_df_gov, label, ids_list, cancel_event=cancel_event)
            _progress(progress, "inkling_dflash2", idx, 2)
        report["dflash2_governor"] = by_df_gov
        dflt_gov = "fixed" if cur_fixed == "1" else "adaptive"
        win_gov = pick(by_df_gov, dflt_gov)
        if win_gov != dflt_gov:
            if win_gov == "adaptive":
                cur_env["STRATA_INK_DFLASH_FIXED"] = "0"
                cur_env["STRATA_INK_SPEC"] = "adapt"
                env["STRATA_INK_DFLASH_FIXED"] = "0"
                env["STRATA_INK_SPEC"] = "adapt"
            else:
                cur_env["STRATA_INK_DFLASH_FIXED"] = "1"
                env["STRATA_INK_DFLASH_FIXED"] = "1"

        # 2b. Adaptive draft cost sweep (when adaptive is active)
        if cur_env.get("STRATA_INK_DFLASH_FIXED", "0") != "1":
            dflt_cost = cur_env.get("STRATA_INK_DFLASH_COST", "2.5")
            costs = sorted(set(INK_DFLASH_COSTS) | {dflt_cost}, key=float)
            by_cost: dict = {}
            for cval in costs:
                _check_cancel(cancel_event)
                _measure_inkling_cand(start_engine, cur_args, {**cur_env, "STRATA_INK_DFLASH_FIXED": "0", "STRATA_INK_DFLASH_COST": cval},
                                      f"STRATA_INK_DFLASH_COST={cval}", say, report, by_cost, cval,
                                      ids_list, cancel_event=cancel_event)
            report["dflash2_cost"] = by_cost
            best_cost = pick(by_cost, dflt_cost)
            if best_cost != dflt_cost:
                cur_env["STRATA_INK_DFLASH_COST"] = best_cost
                env["STRATA_INK_DFLASH_COST"] = best_cost

        # 2c. Max draft cap sweep
        dflt_md = cur_env.get("STRATA_INK_DFLASH_MAX_DRAFT", "7")
        by_md: dict = {}
        for md in INK_DFLASH_MAX_DRAFTS:
            _check_cancel(cancel_event)
            _measure_inkling_cand(start_engine, cur_args, {**cur_env, "STRATA_INK_DFLASH_MAX_DRAFT": md},
                                  f"STRATA_INK_DFLASH_MAX_DRAFT={md}", say, report, by_md, md,
                                  ids_list, cancel_event=cancel_event)
        report["dflash2_max_draft"] = by_md
        best_md = pick(by_md, dflt_md)
        if best_md != dflt_md:
            cur_env["STRATA_INK_DFLASH_MAX_DRAFT"] = best_md
            env["STRATA_INK_DFLASH_MAX_DRAFT"] = best_md

        # 2d. DFlash2 execution mode (hybrid / gpu / stream)
        dflt_mode = (cur_env.get("STRATA_INK_DFLASH_MODE") or "hybrid").lower()
        by_mode: dict = {}
        for mode in INK_DFLASH_MODES:
            _check_cancel(cancel_event)
            _measure_inkling_cand(start_engine, cur_args, {**cur_env, "STRATA_INK_DFLASH_MODE": mode},
                                  f"STRATA_INK_DFLASH_MODE={mode}", say, report, by_mode, mode,
                                  ids_list, cancel_event=cancel_event)
        report["dflash2_mode"] = by_mode
        best_mode = pick(by_mode, dflt_mode)
        if best_mode != dflt_mode:
            cur_env["STRATA_INK_DFLASH_MODE"] = best_mode
            env["STRATA_INK_DFLASH_MODE"] = best_mode

        # 2e. Fast verify projection path
        dflt_vfx = "1" if cur_env.get("STRATA_INK_VERIFY_FAST_X") == "1" else "0"
        by_vfx: dict = {}
        for val in ("0", "1"):
            _check_cancel(cancel_event)
            _measure_inkling_cand(start_engine, cur_args, {**cur_env, "STRATA_INK_VERIFY_FAST_X": val},
                                  f"STRATA_INK_VERIFY_FAST_X={val}", say, report, by_vfx, val,
                                  ids_list, cancel_event=cancel_event)
        report["verify_fast_x"] = by_vfx
        best_vfx = pick(by_vfx, dflt_vfx)
        if best_vfx != dflt_vfx:
            cur_env["STRATA_INK_VERIFY_FAST_X"] = best_vfx
            env["STRATA_INK_VERIFY_FAST_X"] = best_vfx

    # Stage 3: Hybrid cold-expert tuning (when experts spill into host RAM, e.g. SQ-20 on 24 GB)
    if host_experts > 0:
        _progress(progress, "inkling_hybrid_experts", 0, 4)
        # 3a. Cold expert lane (CPU vs GPU copy-in)
        by_lane: dict = {}
        for val in ("0", "1"):
            _check_cancel(cancel_event)
            _measure_inkling_cand(start_engine, cur_args, {**cur_env, "STRATA_INK_EXACT": val},
                                  f"STRATA_INK_EXACT={val}", say, report, by_lane, val,
                                  ids_list, cancel_event=cancel_event)
        report["cold_lane"] = by_lane
        dflt_lane = "1" if cur_env.get("STRATA_INK_EXACT") == "1" else "0"
        best_lane = pick(by_lane, dflt_lane)
        if best_lane != dflt_lane:
            cur_env["STRATA_INK_EXACT"] = best_lane
            env["STRATA_INK_EXACT"] = best_lane
        _progress(progress, "inkling_hybrid_experts", 1, 4)

        # 3b. Cold expert PCIe vs CPU share
        by_share: dict = {}
        dflt_share = cur_env.get("STRATA_INK_DEC_PCIE_SHARE", "0.0")
        shares = sorted(set(INK_DEC_PCIE_SHARES) | {dflt_share}, key=float)
        for sh in shares:
            _check_cancel(cancel_event)
            _measure_inkling_cand(start_engine, cur_args, {**cur_env, "STRATA_INK_DEC_PCIE_SHARE": sh},
                                  f"STRATA_INK_DEC_PCIE_SHARE={sh}", say, report, by_share, sh,
                                  ids_list, cancel_event=cancel_event)
        report["dec_pcie_share"] = by_share
        best_sh = pick(by_share, dflt_share)
        if best_sh != dflt_share:
            cur_env["STRATA_INK_DEC_PCIE_SHARE"] = best_sh
            env["STRATA_INK_DEC_PCIE_SHARE"] = best_sh
        _progress(progress, "inkling_hybrid_experts", 2, 4)

        # 3c. CPU expert worker thread count
        t_cands = worker_candidates(cpus)
        if len(t_cands) > 1:
            by_thr: dict = {}
            for nt in t_cands:
                _check_cancel(cancel_event)
                _measure_inkling_cand(start_engine, cur_args, {**cur_env, "STRATA_INK_THREADS": str(nt)},
                                      f"STRATA_INK_THREADS={nt}", say, report, by_thr, nt,
                                      ids_list, cancel_event=cancel_event)
            report["ink_threads"] = {str(k): v for k, v in by_thr.items()}
            best_nt = pick(by_thr, cpus)
            if best_nt != cpus:
                cur_env["STRATA_INK_THREADS"] = str(best_nt)
                env["STRATA_INK_THREADS"] = str(best_nt)
        _progress(progress, "inkling_hybrid_experts", 3, 4)

        # 3d. Adaptive expert tier cadence
        by_tier: dict = {}
        for tc in INK_TIER_CANDIDATES:
            _check_cancel(cancel_event)
            key = "default" if tc is None else "/".join(tc)
            ov = dict(cur_env)
            if tc is None:
                ov["STRATA_INK_TIER_ROWS"] = None
                ov["STRATA_INK_TIER_SWAPS"] = None
            else:
                ov["STRATA_INK_TIER_ROWS"] = tc[0]
                ov["STRATA_INK_TIER_SWAPS"] = tc[1]
            _measure_inkling_cand(start_engine, cur_args, ov, f"ink_tier={key}", say, report,
                                  by_tier, key, ids_list, max_new=TIER_MAX_NEW, cancel_event=cancel_event)
        report["ink_tier"] = by_tier
        best_tier = pick(by_tier, "default")
        if best_tier != "default":
            rows_v, swaps_v = best_tier.split("/")
            cur_env["STRATA_INK_TIER_ROWS"] = rows_v
            cur_env["STRATA_INK_TIER_SWAPS"] = swaps_v
            env["STRATA_INK_TIER_ROWS"] = rows_v
            env["STRATA_INK_TIER_SWAPS"] = swaps_v
        _progress(progress, "inkling_hybrid_experts", 4, 4)

    # Stage 4: Long-context Host-KV (TideCache PCIe/CPU split, AVX2 threads, FreeKV Top-K/Tau)
    if long_ids is not None and kv_cur in ("fp16", "bf16c"):
        if not spec_kv_on:
            # 4a. TideCache PCIe DMA vs CPU AVX2 split (replaces hardcoded 192.168.7.90 split with measured optimum!)
            _progress(progress, "inkling_tide_split", 0, len(INK_TIDE_GPU_PCTS))
            dflt_pct = cur_env.get("STRATA_INK_TIDE_GPU_PCT", "42")
            pcts = sorted(set(INK_TIDE_GPU_PCTS) | {dflt_pct}, key=int)
            by_pct: dict = {}
            for idx, pct in enumerate(pcts, 1):
                _check_cancel(cancel_event)
                _measure_inkling_cand(start_engine, cur_args, {**cur_env, "STRATA_INK_TIDE_GPU_PCT": pct},
                                      f"STRATA_INK_TIDE_GPU_PCT={pct}", say, report, by_pct, pct,
                                      ids_list, long_ids=long_ids, metric_kind="long_decode", cancel_event=cancel_event)
                _progress(progress, "inkling_tide_split", idx, len(pcts))
            report["tide_gpu_pct"] = by_pct
            best_pct = pick(by_pct, dflt_pct)
            if best_pct != dflt_pct:
                cur_env["STRATA_INK_TIDE_GPU_PCT"] = best_pct
                env["STRATA_INK_TIDE_GPU_PCT"] = best_pct
        else:
            # 4c. FreeKV sparse long-context Top-K and cosine threshold (when user already enabled STRATA_INK_SPEC_KV=1)
            dflt_top = cur_env.get("STRATA_INK_SPEC_KV_TOP", "36")
            by_top: dict = {}
            for top_v in INK_SPEC_KV_TOPS:
                _check_cancel(cancel_event)
                _measure_inkling_cand(start_engine, cur_args, {**cur_env, "STRATA_INK_SPEC_KV_TOP": top_v},
                                      f"STRATA_INK_SPEC_KV_TOP={top_v}", say, report, by_top, top_v,
                                      ids_list, long_ids=long_ids, metric_kind="long_decode", cancel_event=cancel_event)
            report["spec_kv_top"] = by_top
            best_top = pick(by_top, dflt_top)
            if best_top != dflt_top:
                cur_env["STRATA_INK_SPEC_KV_TOP"] = best_top
                env["STRATA_INK_SPEC_KV_TOP"] = best_top

            dflt_tau = cur_env.get("STRATA_INK_SPEC_KV_TAU", "0.78")
            by_tau: dict = {}
            for tau_v in INK_SPEC_KV_TAUS:
                _check_cancel(cancel_event)
                _measure_inkling_cand(start_engine, cur_args, {**cur_env, "STRATA_INK_SPEC_KV_TAU": tau_v},
                                      f"STRATA_INK_SPEC_KV_TAU={tau_v}", say, report, by_tau, tau_v,
                                      ids_list, long_ids=long_ids, metric_kind="long_decode", cancel_event=cancel_event)
            report["spec_kv_tau"] = by_tau
            best_tau = pick(by_tau, dflt_tau)
            if best_tau != dflt_tau:
                cur_env["STRATA_INK_SPEC_KV_TAU"] = best_tau
                env["STRATA_INK_SPEC_KV_TAU"] = best_tau

        # 4b. Host-KV AVX2 CPU threads (unlocks >16 cores on EPYC / Xeon!)
        h_cands = _inkling_host_thread_candidates(cpus)
        if len(h_cands) > 1:
            dflt_ht = int(cur_env.get("STRATA_INK_HOST_KV_THREADS") or min(cpus, 16))
            if dflt_ht not in h_cands:
                h_cands = sorted(set(h_cands) | {dflt_ht})
            by_ht: dict = {}
            for ht in h_cands:
                _check_cancel(cancel_event)
                _measure_inkling_cand(start_engine, cur_args, {**cur_env, "STRATA_INK_HOST_KV_THREADS": str(ht)},
                                      f"STRATA_INK_HOST_KV_THREADS={ht}", say, report, by_ht, ht,
                                      ids_list, long_ids=long_ids, metric_kind="long_decode", cancel_event=cancel_event)
            report["host_kv_threads"] = {str(k): v for k, v in by_ht.items()}
            best_ht = pick(by_ht, dflt_ht)
            if best_ht != dflt_ht:
                cur_env["STRATA_INK_HOST_KV_THREADS"] = str(best_ht)
                env["STRATA_INK_HOST_KV_THREADS"] = str(best_ht)

    # Stage 5: Prefill chunk size (--chunk) and GGUF Tensor Core threshold
    if long_prompt is not None:
        pf_ids = long_prompt(200, 8192)
        dflt_ch = arg_value(cur_args, "--chunk") or "2048"
        chunks = sorted(set(INK_CHUNKS) | {dflt_ch}, key=int)
        by_ch: dict = {}
        for ch in chunks:
            _check_cancel(cancel_event)
            _measure_inkling_cand(start_engine, with_arg(cur_args, "--chunk", ch), cur_env,
                                  f"--chunk {ch}", say, report, by_ch, ch,
                                  ids_list, long_ids=pf_ids, metric_kind="prompt", cancel_event=cancel_event)
        report["chunk"] = by_ch
        best_ch = pick(by_ch, dflt_ch)
        if best_ch != dflt_ch:
            settings["--chunk"] = best_ch
            cur_args = with_arg(cur_args, "--chunk", best_ch)

    if is_gguf:
        dflt_tc = cur_env.get("STRATA_INK_GGUF_TC", "24")
        by_tc: dict = {}
        for tc in INK_GGUF_TCS:
            _check_cancel(cancel_event)
            _measure_inkling_cand(start_engine, cur_args, {**cur_env, "STRATA_INK_GGUF_TC": tc},
                                  f"STRATA_INK_GGUF_TC={tc}", say, report, by_tc, tc,
                                  ids_list, cancel_event=cancel_event)
        report["gguf_tc"] = by_tc
        best_tc = pick(by_tc, dflt_tc)
        if best_tc != dflt_tc:
            cur_env["STRATA_INK_GGUF_TC"] = best_tc
            env["STRATA_INK_GGUF_TC"] = best_tc

    # Stage 6: Final interleaved confirmation against original baseline
    if settings or env:
        confirm: dict = {"default": [], "tuned": []}
        _progress(progress, "confirmation", 0, SWEEP_ROUNDS * 2)
        mk_final = "long_decode" if (long_ids is not None and any(k in env for k in (
            "STRATA_INK_TIDE_GPU_PCT", "STRATA_INK_HOST_KV_THREADS", "STRATA_INK_SPEC_KV_TOP", "STRATA_INK_SPEC_KV_TAU"
        )) or settings.get("--kv") == "bf16c") else "decode"
        done_c = 0
        for r in range(SWEEP_ROUNDS):
            for who in (("default", "tuned") if r % 2 == 0 else ("tuned", "default")):
                _check_cancel(cancel_event)
                a_run = base_args if who == "default" else cur_args
                e_run = dict(base_env or {}) if who == "default" else cur_env
                tmp: dict = {}
                _measure_inkling_cand(start_engine, a_run, e_run, f"confirm {who} r{r + 1}", say, report,
                                      tmp, who, ids_list, long_ids=long_ids if mk_final == "long_decode" else None,
                                      metric_kind=mk_final, cancel_event=cancel_event)
                if tmp.get(who):
                    confirm[who].append(statistics.median(tmp[who]))
                done_c += 1
                _progress(progress, "confirmation", done_c, SWEEP_ROUNDS * 2)
        report["confirm"] = confirm
        if pick(confirm, "default") != "tuned" and list(settings.keys()) != ["--chunk"]:
            # If the decode-oriented changes did not hold up in interleaved confirmation, revert them
            if "--chunk" in settings:
                settings = {"--chunk": settings["--chunk"]}
            else:
                settings = {}
            env = {}
        elif confirm.get("tuned"):
            base_rate = statistics.median(confirm["tuned"])

    report["seconds"] = round(time.time() - t0)
    report["tok_s"] = round(base_rate, 1) if base_rate else None
    _check_cancel(cancel_event)
    return {"settings": settings, "env": env, "report": report}


def first_line(exc: Exception) -> str:
    return str(exc).strip().splitlines()[0][:300] if str(exc).strip() else type(exc).__name__

def fork_is_unsafe(args) -> bool:
    """The shared-expert fork (STRATA_SH_STREAM) with KV streaming on Windows: the one combination that has made an engine fail on its first
    request (#3895, an RX 6900 XT). Not measured there; a person can still set the variable."""
    return sys.platform == "win32" and arg_value(args, "--kv-resident") is not None


def restart(start_engine, args, what, say, report):
    """#1337: a later step's engine start that fails is a candidate that loses, not a failed run: what the earlier
    steps measured (and the settings they chose) must survive it.  Returns the engine, or None after saying why and
    noting it in report["failed_starts"].  (The first start, for steps 1-3, is not covered: with no engine there is
    nothing measured.)"""
    try:
        return start_engine(args)
    except Exception as e:  # noqa: BLE001 - whatever the start raised (RuntimeError, EngineDied, OSError ...)
        why = first_line(e)
        say(f"    the engine did not start for {what}: {why} - this candidate is dropped, the earlier results are kept")
        report.setdefault("failed_starts", {})[what] = why
        return None


def measure_candidate(start_engine, args, what, say, report, by: dict, key, ids_list, max_new: int | None = None,
                      cancel_event=None):
    """One restart-and-measure candidate (#1337): a start that fails and an engine that exits mid-measurement are
    both that candidate losing - `by[key]` gets its two rates, or report["failed_starts"] its reason.  Everything
    measured earlier and the other candidates survive.  An operator cancel is not a candidate death: it raises."""
    e = restart(start_engine, args, what, say, report)
    if e is None:
        return
    try:
        s = Session(e, ids_list, cancel_event)
        s.warm_up(1)
        by[key] = [s.rate(max_new=max_new), s.rate(max_new=max_new)]
        say(f"    {what}: {statistics.median(by[key]):.1f} tok/s")
    except CalibrationCancelled:
        raise
    except Exception as exc:  # noqa: BLE001 - the engine died mid-measurement: this candidate loses (#1337)
        why = first_line(exc)
        say(f"    the engine died while measuring {what}: {why} - this candidate is dropped, "
            "the earlier results are kept")
        report.setdefault("failed_starts", {})[what] = why
    finally:
        close(e)


def close(eng):
    proc = getattr(eng, "proc", None)
    if proc is None:
        return
    try:
        proc.stdin.write("QUIT\n")
        proc.stdin.flush()
        proc.stdin.close()
        proc.wait(60)
    except Exception:
        proc.kill()


DEFAULTS = {"--pcie-frac": None, "--spec-min-p": "0.5", "--pool-workers": None,   # None: the engine's own choice
            "--adapt-every": None, "--adapt-swaps": None, "--adapt-decay": None, "--prefill-pipe": None}


def apply(args: list[str], settings: dict, *, inkling: bool = False) -> list[str]:
    """`args` with the calibrated settings; a setting the calibration did not change goes back to the product
    default (setup's --spec-min-p 0.5, the engine's own PCIe share and worker count), so an older calibration's
    values never linger. For Inkling configs (`inkling=True`), Qwen-only flags are never injected."""
    out = list(args)
    if not inkling:
        for flag, default in DEFAULTS.items():
            out = with_arg(out, flag, settings.get(flag, default))
    for flag, val in settings.items():
        if inkling or flag not in DEFAULTS:
            out = with_arg(out, flag, val)
    return out


ENV_KEYS = (SH_STREAM, *BATCH_ENV_KEYS, *INK_ENV_KEYS)


def apply_env(env: dict | None, calibrated: dict | None) -> dict:
    """The config's "env" with a calibration's engine variables: the ones it chose are set, the others in ENV_KEYS are
    removed (back to the engine's default), so an older calibration's choice never lingers."""
    out = {k: v for k, v in (env or {}).items() if k not in ENV_KEYS}
    out.update(calibrated or {})
    return out


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: calibrate.py <strata-*.json>")
    res = run(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8-sig")))
    print(json.dumps(res, indent=1))
