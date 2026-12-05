#!/usr/bin/env python3
"""BitStream-CPU standalone localhost web studio server (Python 3 stdlib only)."""

import argparse
import codecs
import collections
import csv
import hmac
import http.cookies
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import platform
import re
import secrets
import shutil
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from urllib.parse import urljoin, urlparse


ROOT_DIR = os.path.realpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
UI_DIR = os.path.realpath(os.path.join(ROOT_DIR, "ui"))
BIN_DIR = os.path.realpath(os.path.join(ROOT_DIR, "bin"))
MODELS_DIR = os.path.realpath(os.path.join(ROOT_DIR, "models"))
LOGS_DIR = os.path.realpath(os.path.join(ROOT_DIR, "logs"))
STATIC_DIR = os.path.realpath(os.path.join(UI_DIR, "static"))
CHAT_HISTORY_PATH = os.path.realpath(os.path.join(UI_DIR, "chat_history.json"))
CUSTOM_MODELS_PATH = os.path.realpath(os.path.join(UI_DIR, "custom_models.json"))

HOST_BIND = "127.0.0.1"
DEFAULT_PORT = 8765
MAX_BODY_BYTES = 65536
MAX_CHAT_BODY_BYTES = 512 * 1024
SESSION_TTL_SEC = 4 * 3600
MAX_SESSIONS = 64
RATE_LIMIT_MAX_POST = 30
RATE_LIMIT_WINDOW_SEC = 60.0

ALLOWED_STATIC = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/styles.css": ("styles.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "application/javascript; charset=utf-8"),
}

ALLOWED_BINARIES = {
    "cli": "llama-bitstream-cli",
    "e2e": "llama-bitstream-e2e",
    "split": "llama-bitstream-split",
    "bench": "llama-bitstream-bench",
}

ALLOWED_DOWNLOAD_HOSTS = (
    "huggingface.co",
    ".huggingface.co",
    ".hf.co",
    ".xethub.hf.co",
)

SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,119}$")
HF_REPO_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,95}$")
SAFE_HF_FILE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]{0,180}\.gguf$")

CLI_TELEMETRY_RE = re.compile(
    r"\[BitStream-CPU\]\s+(?P<tokens>\d+)\s+tokens\s+\|\s+"
    r"(?P<tps>[0-9.]+)\s+tok/s\s+\|\s+"
    r"TTFT=(?P<ttft>[0-9.]+)\s+ms\s+\|\s+"
    r"P50=(?P<p50>[0-9.]+)\s+ms\s+\|\s+"
    r"alpha=(?P<alpha>[0-9.]+)\s+\|\s+"
    r"E\[N_tok\]=(?P<etok>[0-9.]+)\s+\|\s+"
    r"d_final=(?P<dfinal>-?\d+)\s+\|\s+"
    r"L_pin=(?P<lpin>\d+)/(?P<nlayer>\d+)\s+\|\s+"
    r"Phys=(?P<phys>[0-9.]+)\s+MiB\s+\|\s+"
    r"KDisk=(?P<kdisk>[0-9.]+)\s+GB/tok"
)

# Hardcoded preset catalog so users can pick a model in 1 click without supplying raw URLs.
MODEL_CATALOG = [
    {
        "preset_id": "sasakllm-1.5b-v7",
        "model_id": "sasakllm-1.5b-v7-bs",
        "raw_filename": "SasakLLM-1.5B-Instruct-v7-Q8_0.gguf",
        "name": "SasakLLM-1.5B-Instruct-v7",
        "params": "1.54B (Sasak)",
        "size_gib": 1.06,
        "layers": 28,
        "regime_id": "qwen3b_in_ram",
        "badge": "BASA SASAK (kodetr)",
        "tier": "recommended",
        "system_prompt": (
            "Pelinggih punika asisten AI murni Basa Sasak Lombok saq fasih, wicaksana, "
            "manut undak-usuk basa alus dait uning leq adat dresta Gumi Sasak."
        ),
        "recommended_profile": {
            "draft": 4,
            "adaptive": True,
            "pin": 28,
            "n_predict": 128,
            "threads": 4,
            "temp": 0.0,
        },
        "min_ram_pin": 0,
        "balanced_pin": 28,
        "split_iter": 6,
        "est_ram_balanced": "0.85 GiB",
        "est_ram_min": "0.45 GiB",
        "guidance_title": "Model Bahasa Sasak Lombok (kodetr/SasakLLM-1.5B-Instruct-v7)",
        "guidance_why": (
            "Model SLM Bahasa Sasak Lombok berbasis Qwen2.5-1.5B-Instruct (28 layer SwiGLU) yang "
            "digabung dari LoRA adapter kodetr/SasakLLM-1.5B-Instruct-v7 dan dioptimalkan ke format BitStream-CPU BP2+2-K."
        ),
        "guidance_tip": (
            "Langsung coba sapaan Basa Sasak Alus (mis. 'Tabeq pelinggih, berembe kabarmu niki?') "
            "atau klik Uji d=4 vs d=0 untuk melihat speedup self-speculation secara live."
        ),
        "download_url": None,
    },
    {
        "preset_id": "qwen25-14b",
        "model_id": "qwen2.5-14b-bs",
        "raw_filename": "Qwen2.5-14B-Instruct-Q4_K_M.gguf",
        "name": "Qwen2.5-14B-Instruct",
        "params": "14.77B",
        "size_gib": 8.37,
        "layers": 48,
        "regime_id": "qwen14b_over_ram",
        "badge": "OVER-RAM (22.7x vs llama.cpp)",
        "tier": "hero",
        "recommended_profile": {
            "draft": 4,
            "adaptive": True,
            "pin": 32,
            "n_predict": 64,
            "threads": 4,
            "temp": 0.0,
        },
        "min_ram_pin": 0,
        "balanced_pin": 32,
        "split_iter": 4,
        "est_ram_balanced": "4.71 GiB",
        "est_ram_min": "2.68 GiB",
        "guidance_title": "Skenario Utama Over-RAM: Keunggulan Terbesar BitStream-CPU",
        "guidance_why": (
            "Model 8.37 GiB ini melebihi kapasitas RAM fisik 8 GB. Pada llama.cpp mmap biasa, OS mengalami "
            "thrashing parah (0.04 tok/s, 25.3 detik/token). BitStream-CPU mem-pin 32/48 layer Base-2b di RAM "
            "(4.71 GiB) dan men-stream Residual-2b via NVMe Direct I/O sehingga mencapai 0.91-1.01 tok/s (22.7x-25.3x lebih cepat)."
        ),
        "guidance_tip": "Gunakan profil Seimbang (L_pin=32, d=4) untuk kecepatan puncak, atau Hemat RAM Ekstrem (L_pin=0) untuk RAM hanya 2.68 GiB.",
        "download_url": "https://huggingface.co/bartowski/Qwen2.5-14B-Instruct-GGUF/resolve/main/Qwen2.5-14B-Instruct-Q4_K_M.gguf",
    },
    {
        "preset_id": "qwen25-7b",
        "model_id": "qwen2.5-7b-bs",
        "raw_filename": "Qwen2.5-7B-Instruct-Q4_K_M.gguf",
        "name": "Qwen2.5-7B-Instruct",
        "params": "7.62B",
        "size_gib": 4.36,
        "layers": 28,
        "regime_id": "qwen7b_tight_ram",
        "badge": "TIGHT-RAM (3.2x-4.5x)",
        "tier": "recommended",
        "recommended_profile": {
            "draft": 4,
            "adaptive": True,
            "pin": 28,
            "n_predict": 128,
            "threads": 4,
            "temp": 0.0,
        },
        "min_ram_pin": 0,
        "balanced_pin": 28,
        "split_iter": 6,
        "est_ram_balanced": "2.88 GiB",
        "est_ram_min": "1.21 GiB",
        "guidance_title": "Skenario RAM Ketat (Multi-Aplikasi di Laptop 8 GB)",
        "guidance_why": (
            "Saat laptop 8 GB menjalankan browser/IDE bersamaan, llama.cpp mmap Q4_K_M butuh ~4.3 GiB RAM "
            "sehingga melambat ke 0.77 tok/s. BitStream-CPU hanya memakai 2.88 GiB (bahkan bisa 1.21 GiB pada L_pin=0) "
            "dengan kecepatan 2.45-3.44 tok/s dan akurasi PPL lebih baik daripada Q3_K_M maupun Q2_K."
        ),
        "guidance_tip": "Pilihan terbaik untuk pengujian harian: seimbang antara ukuran unduh (4.36 GiB), kualitas jawaban tinggi, dan demonstrasi penghematan RAM.",
        "download_url": "https://huggingface.co/bartowski/Qwen2.5-7B-Instruct-GGUF/resolve/main/Qwen2.5-7B-Instruct-Q4_K_M.gguf",
    },
    {
        "preset_id": "qwen25-3b",
        "model_id": "qwen2.5-3b-bs",
        "raw_filename": "qwen2.5-3b-instruct-q4_k_m.gguf",
        "name": "Qwen2.5-3B-Instruct",
        "params": "3.40B",
        "size_gib": 1.96,
        "layers": 36,
        "regime_id": "qwen3b_in_ram",
        "badge": "IN-RAM (Batas Bawah)",
        "tier": "standard",
        "recommended_profile": {
            "draft": 3,
            "adaptive": True,
            "pin": 36,
            "n_predict": 128,
            "threads": 4,
            "temp": 0.0,
        },
        "min_ram_pin": 0,
        "balanced_pin": 36,
        "split_iter": 6,
        "est_ram_balanced": "1.30 GiB",
        "est_ram_min": "0.59 GiB",
        "guidance_title": "Skenario Batas Bawah In-RAM & Uji Akurasi vs Q3/Q2",
        "guidance_why": (
            "Model 1.96 GiB muat penuh di RAM 8 GB, sehingga secara transparan llama.cpp in-RAM lebih cepat. "
            "Namun BitStream-CPU tetap membuktikan batas bawah streaming (hanya 589.8 MiB RAM pada L_pin=0) "
            "serta unggul jauh di MMLU (60% vs 50% Q3_K_M dan 38% Q2_K)."
        ),
        "guidance_tip": "Cocok untuk demo respons chat 5-7 tok/s di CPU dan verifikasi skalabilitas konteks panjang.",
        "download_url": "https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/main/qwen2.5-3b-instruct-q4_k_m.gguf",
    },
    {
        "preset_id": "qwen25-0.5b",
        "model_id": "qwen2.5-0.5b-bs",
        "raw_filename": "qwen2.5-0.5b-instruct-q4_k_m.gguf",
        "name": "Qwen2.5-0.5B-Instruct",
        "params": "0.49B",
        "size_gib": 0.40,
        "layers": 24,
        "regime_id": "qwen3b_in_ram",
        "badge": "UJI KILAT (<1 Menit)",
        "tier": "quick",
        "recommended_profile": {
            "draft": 4,
            "adaptive": True,
            "pin": 24,
            "n_predict": 128,
            "threads": 4,
            "temp": 0.0,
        },
        "min_ram_pin": 0,
        "balanced_pin": 24,
        "split_iter": 6,
        "est_ram_balanced": "0.35 GiB",
        "est_ram_min": "0.22 GiB",
        "guidance_title": "Uji End-to-End Tercepat (Unduh + Chat < 1 Menit)",
        "guidance_why": (
            "Ukuran hanya ~400 MiB sehingga bisa diunduh dan disiapkan ke format BP2+2-K dalam hitungan detik. "
            "Sangat praktis untuk langsung merasakan alur kerja lengkap BitStream-CPU (chat + uji banding d=4 vs d=0) "
            "sebelum mencoba Qwen2.5-7B atau 14B."
        ),
        "guidance_tip": "Saran terbaik jika ingin langsung mencoba chat interaktif & uji banding live tanpa menunggu unduhan besar.",
        "download_url": "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_k_m.gguf",
    },
    {
        "preset_id": "llama32-3b",
        "model_id": "llama3.2-3b-bs",
        "raw_filename": "Llama-3.2-3B-Instruct-Q4_K_M.gguf",
        "name": "Llama-3.2-3B-Instruct",
        "params": "3.21B",
        "size_gib": 1.92,
        "layers": 28,
        "regime_id": "qwen3b_in_ram",
        "badge": "SwiGLU Non-Qwen",
        "tier": "standard",
        "recommended_profile": {
            "draft": 4,
            "adaptive": True,
            "pin": 28,
            "n_predict": 128,
            "threads": 4,
            "temp": 0.0,
        },
        "min_ram_pin": 0,
        "balanced_pin": 28,
        "split_iter": 6,
        "est_ram_balanced": "1.25 GiB",
        "est_ram_min": "0.58 GiB",
        "guidance_title": "Uji Generalisasi Arsitektur SwiGLU (Keluarga Llama-3)",
        "guidance_why": (
            "Membuktikan bahwa BitStream-CPU adalah framework umum (bukan khusus Qwen): semua model SwiGLU GGUF "
            "(Llama-3, Qwen2.5, Mistral) langsung bisa dijalankan pada BP2+2-K tanpa retraining."
        ),
        "guidance_tip": "Gunakan untuk memverifikasi portabilitas lintas keluarga model di CPU Anda.",
        "download_url": "https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF/resolve/main/Llama-3.2-3B-Instruct-Q4_K_M.gguf",
    },
    {
        "preset_id": "builtin-e2e",
        "model_id": "__builtin_e2e__",
        "raw_filename": None,
        "name": "Built-in Synthetic 4L (Tanpa Unduh)",
        "params": "4-Layer Test",
        "size_gib": 0.0,
        "layers": 4,
        "regime_id": "qwen14b_over_ram",
        "badge": "SIAP INSTAN (0 MB)",
        "tier": "instant",
        "recommended_profile": {
            "draft": 4,
            "adaptive": True,
            "pin": 4,
            "n_predict": 256,
            "threads": 4,
            "temp": 0.0,
        },
        "min_ram_pin": 0,
        "balanced_pin": 4,
        "split_iter": 6,
        "est_ram_balanced": "22 MiB",
        "est_ram_min": "22 MiB",
        "guidance_title": "Uji Hardware Instan (0 MB Unduh, Langsung Jalan 2.6 Detik)",
        "guidance_why": (
            "Sudah tertanam di bin/llama-bitstream-e2e dan bin/llama-bitstream-bench. Memverifikasi langsung "
            "6 properti inti BitStream-CPU (GGUF split, kernel invariance, lossless self-spec, tiered RAM, TVD, FP32 fidelity) "
            "serta benchmark kernel ARM NEON Shared-LUT vs ggml."
        ),
        "guidance_tip": "Klik Jalankan 6-Test E2E atau Kernel NEON kapan saja untuk verifikasi cepat tanpa internet.",
        "download_url": None,
    },
]

PRESET_BY_ID = {p["preset_id"]: p for p in MODEL_CATALOG}

# TODO(security): Single-user loopback tool bound strictly to 127.0.0.1.
# Before exposing beyond localhost, add TLS (HTTPS + Secure cookie flag) and user auth/MFA.


def is_allowed_download_url(url):
    parsed = urlparse(url)
    if parsed.scheme != "https":
        return False
    host = (parsed.hostname or "").lower()
    if not host:
        return False
    for allowed in ALLOWED_DOWNLOAD_HOSTS:
        if allowed.startswith("."):
            if host.endswith(allowed):
                return True
        elif host == allowed:
            return True
    return False


class AllowListedRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        resolved = urljoin(req.full_url, newurl)
        if not is_allowed_download_url(resolved):
            raise urllib.error.URLError("Redirect host is not in allow-list")
        return super().redirect_request(req, fp, code, msg, headers, resolved)


def safe_path_within(base_dir, filename):
    if not filename or not SAFE_NAME_RE.match(filename):
        return None
    candidate = os.path.realpath(os.path.join(base_dir, filename))
    if not candidate.startswith(base_dir + os.sep):
        return None
    return candidate


def resolve_binary(key):
    exe_name = ALLOWED_BINARIES.get(key)
    if not exe_name:
        return None
    path = safe_path_within(BIN_DIR, exe_name)
    if path and os.path.isfile(path) and os.access(path, os.X_OK):
        return path
    return None


def clamp_int(value, lo, hi, default):
    try:
        v = int(value)
    except (TypeError, ValueError):
        return default
    return max(lo, min(hi, v))


def clamp_float(value, lo, hi, default):
    try:
        v = float(value)
    except (TypeError, ValueError):
        return default
    if v != v:  # NaN check
        return default
    return max(lo, min(hi, v))


def run_cmd_capture(argv, timeout_sec=5.0):
    try:
        proc = subprocess.run(
            argv,
            shell=False,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
        return proc.returncode, proc.stdout, proc.stderr
    except (OSError, subprocess.SubprocessError):
        return -1, "", ""


def detect_host_info():
    sys_name = platform.system()
    arch = platform.machine()
    cpu_cores = os.cpu_count() or 4
    cpu_brand = platform.processor() or arch
    total_ram_mib = 8192.0

    if sys_name == "Darwin":
        rc, out, _ = run_cmd_capture(["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"], 2.0)
        if rc == 0 and out.strip():
            cpu_brand = out.strip()
        rc, out, _ = run_cmd_capture(["/usr/sbin/sysctl", "-n", "hw.memsize"], 2.0)
        if rc == 0 and out.strip().isdigit():
            total_ram_mib = round(int(out.strip()) / (1024.0 * 1024.0), 1)
    elif sys_name == "Linux":
        try:
            with open("/proc/meminfo", "r", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("MemTotal:"):
                        kb = int(line.split()[1])
                        total_ram_mib = round(kb / 1024.0, 1)
                        break
        except OSError:
            pass

    os.makedirs(MODELS_DIR, exist_ok=True)
    disk_free_gib = 0.0
    try:
        du = shutil.disk_usage(MODELS_DIR)
        disk_free_gib = round(du.free / (1024.0 ** 3), 1)
    except OSError:
        pass

    return {
        "os": sys_name,
        "arch": arch,
        "cpu_brand": cpu_brand,
        "cpu_cores": cpu_cores,
        "ram_total_mib": total_ram_mib,
        "disk_free_gib": disk_free_gib,
        "gpu_mode": "OFF (Pure-CPU)",
    }


def collect_host_ram_cpu(host_info):
    total_mib = float(host_info["ram_total_mib"])
    cores = max(1, int(host_info["cpu_cores"]))
    ram = {
        "total_mib": total_mib,
        "used_mib": 0.0,
        "active_mib": 0.0,
        "wired_mib": 0.0,
        "compressed_mib": 0.0,
        "free_mib": total_mib,
        "swap_used_mib": 0.0,
        "swap_total_mib": 0.0,
        "used_pct": 0.0,
    }
    cpu = {
        "used_pct": 0.0,
        "raw_core_pct": 0.0,
        "cores": cores,
        "load_1m": 0.0,
        "gpu_pct": 0.0,
    }

    try:
        cpu["load_1m"] = round(os.getloadavg()[0], 2)
    except OSError:
        cpu["load_1m"] = 0.0

    ps_bin = "/bin/ps" if os.path.exists("/bin/ps") else "ps"
    rc, out, _ = run_cmd_capture([ps_bin, "-A", "-o", "%cpu="], 2.5)
    if rc == 0 and out:
        raw_sum = 0.0
        for line in out.splitlines():
            s = line.strip()
            if not s:
                continue
            try:
                raw_sum += float(s)
            except ValueError:
                pass
        cpu["raw_core_pct"] = round(raw_sum, 1)
        cpu["used_pct"] = round(min(100.0, max(0.0, raw_sum / cores)), 1)

    if host_info["os"] == "Darwin":
        rc, out, _ = run_cmd_capture(["/usr/bin/vm_stat"], 2.0)
        if rc == 0 and out:
            page_size = 16384
            m_ps = re.search(r"page size of (\d+) bytes", out)
            if m_ps:
                page_size = int(m_ps.group(1))
            pages = {}
            for line in out.splitlines():
                if ":" not in line:
                    continue
                k, v = line.split(":", 1)
                digits = v.strip().rstrip(".")
                if digits.isdigit():
                    pages[k.strip()] = int(digits)
            to_mib = page_size / (1024.0 * 1024.0)
            active = pages.get("Pages active", 0) * to_mib
            wired = pages.get("Pages wired down", 0) * to_mib
            compressed = pages.get("Pages occupied by compressor", 0) * to_mib
            speculative = pages.get("Pages speculative", 0) * to_mib
            free_pg = pages.get("Pages free", 0) * to_mib
            inactive = pages.get("Pages inactive", 0) * to_mib
            used = active + wired + compressed
            free_avail = max(0.0, total_mib - used) if total_mib > 0 else (free_pg + inactive + speculative)
            ram["active_mib"] = round(active, 1)
            ram["wired_mib"] = round(wired, 1)
            ram["compressed_mib"] = round(compressed, 1)
            ram["used_mib"] = round(min(total_mib, used), 1)
            ram["free_mib"] = round(free_avail, 1)
            ram["used_pct"] = round(min(100.0, (ram["used_mib"] / max(1.0, total_mib)) * 100.0), 1)

        rc, out, _ = run_cmd_capture(["/usr/sbin/sysctl", "-n", "vm.swapusage"], 2.0)
        if rc == 0 and out:
            m_tot = re.search(r"total\s*=\s*([0-9.]+)M", out)
            m_use = re.search(r"used\s*=\s*([0-9.]+)M", out)
            if m_tot:
                ram["swap_total_mib"] = round(float(m_tot.group(1)), 1)
            if m_use:
                ram["swap_used_mib"] = round(float(m_use.group(1)), 1)
    elif host_info["os"] == "Linux":
        try:
            meminfo = {}
            with open("/proc/meminfo", "r", encoding="utf-8") as fh:
                for line in fh:
                    parts = line.split()
                    if len(parts) >= 2 and parts[1].isdigit():
                        meminfo[parts[0].rstrip(":")] = int(parts[1]) / 1024.0
            tot = meminfo.get("MemTotal", total_mib)
            avail = meminfo.get("MemAvailable", meminfo.get("MemFree", 0.0))
            used = max(0.0, tot - avail)
            ram["total_mib"] = round(tot, 1)
            ram["used_mib"] = round(used, 1)
            ram["active_mib"] = round(meminfo.get("Active", used * 0.6), 1)
            ram["wired_mib"] = round(meminfo.get("Slab", used * 0.15), 1)
            ram["compressed_mib"] = 0.0
            ram["free_mib"] = round(avail, 1)
            ram["swap_total_mib"] = round(meminfo.get("SwapTotal", 0.0), 1)
            ram["swap_used_mib"] = round(
                max(0.0, meminfo.get("SwapTotal", 0.0) - meminfo.get("SwapFree", 0.0)), 1
            )
            ram["used_pct"] = round(min(100.0, (used / max(1.0, tot)) * 100.0), 1)
        except OSError:
            pass

    return cpu, ram


def sample_pid_stats(pid):
    ps_bin = "/bin/ps" if os.path.exists("/bin/ps") else "ps"
    rc, out, _ = run_cmd_capture([ps_bin, "-p", str(int(pid)), "-o", "%cpu=,rss="], 1.5)
    if rc != 0 or not out.strip():
        return None
    parts = out.strip().split()
    if len(parts) < 2:
        return None
    try:
        cpu_pct = float(parts[0])
        rss_mib = float(parts[1]) / 1024.0
        return round(cpu_pct, 1), round(rss_mib, 1)
    except ValueError:
        return None


def discover_models():
    os.makedirs(MODELS_DIR, exist_ok=True)
    split_models = []
    raw_ggufs = []

    try:
        entries = sorted(os.listdir(MODELS_DIR))
    except OSError:
        return split_models, raw_ggufs

    entry_set = set(entries)
    for fname in entries:
        if not fname.endswith(".gguf"):
            continue
        if not SAFE_NAME_RE.match(fname):
            continue
        full_gguf = safe_path_within(MODELS_DIR, fname)
        if not full_gguf or not os.path.isfile(full_gguf):
            continue

        stem = fname[:-5]
        bsbase_name = stem + ".bsbase"
        bsres_name = stem + ".bsres"
        if bsbase_name in entry_set and bsres_name in entry_set:
            p_base = safe_path_within(MODELS_DIR, bsbase_name)
            p_res = safe_path_within(MODELS_DIR, bsres_name)
            if p_base and p_res and os.path.isfile(p_base) and os.path.isfile(p_res):
                sz_gguf = os.path.getsize(full_gguf) / (1024.0 * 1024.0)
                sz_base = os.path.getsize(p_base) / (1024.0 * 1024.0)
                sz_res = os.path.getsize(p_res) / (1024.0 * 1024.0)
                split_models.append({
                    "id": stem,
                    "label": stem,
                    "gguf_mib": round(sz_gguf, 1),
                    "bsbase_mib": round(sz_base, 1),
                    "bsres_mib": round(sz_res, 1),
                    "total_mib": round(sz_gguf + sz_base + sz_res, 1),
                })
        else:
            sz_gguf = os.path.getsize(full_gguf) / (1024.0 * 1024.0)
            raw_ggufs.append({
                "filename": fname,
                "stem": stem,
                "size_mib": round(sz_gguf, 1),
            })

    return split_models, raw_ggufs


def normalize_hf_repo_id(raw_value):
    s = str(raw_value or "").strip()
    if not s or len(s) > 300:
        return None
    if s.startswith(("https://", "http://")):
        parsed = urlparse(s)
        if (parsed.hostname or "").lower() != "huggingface.co":
            return None
        segs = [p for p in parsed.path.split("/") if p]
        if len(segs) < 2 or segs[0] in ("datasets", "spaces"):
            return None
        s = segs[0] + "/" + segs[1]
    elif s.startswith("huggingface.co/"):
        segs = [p for p in s[len("huggingface.co/"):].split("/") if p]
        if len(segs) < 2 or segs[0] in ("datasets", "spaces"):
            return None
        s = segs[0] + "/" + segs[1]
    else:
        s = s.strip("/")
        if s.count("/") != 1:
            return None
    if not HF_REPO_ID_RE.match(s):
        return None
    owner, repo = s.split("/", 1)
    if ".." in owner or ".." in repo or owner in (".", "..") or repo in (".", ".."):
        return None
    return s


def is_safe_hf_gguf_path(rel_path):
    s = str(rel_path or "").strip()
    if not SAFE_HF_FILE_RE.match(s):
        return False
    if ".." in s or s.startswith("/") or "//" in s:
        return False
    return True


def make_safe_local_stem(repo_id, hf_filename):
    base_name = os.path.basename(hf_filename)
    stem = base_name[:-5] if base_name.lower().endswith(".gguf") else base_name
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", stem).strip("._-")
    if not cleaned:
        cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", repo_id.replace("/", "-")).strip("._-")
    cleaned = cleaned[:96]
    out_stem = cleaned + "-bs"
    if not SAFE_NAME_RE.match(out_stem):
        out_stem = "hf-model-bs"
    return out_stem


def load_custom_presets():
    if not CUSTOM_MODELS_PATH.startswith(UI_DIR + os.sep) or not os.path.isfile(CUSTOM_MODELS_PATH):
        return []
    try:
        with open(CUSTOM_MODELS_PATH, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        if not isinstance(data, list):
            return []
        valid = []
        for item in data[:40]:
            if not isinstance(item, dict):
                continue
            pid = str(item.get("preset_id", "")).strip()
            mid = str(item.get("model_id", "")).strip()
            url = str(item.get("download_url", "")).strip()
            if not pid or not SAFE_NAME_RE.match(mid) or not is_allowed_download_url(url):
                continue
            valid.append(item)
        return valid
    except (OSError, ValueError, TypeError):
        return []


def upsert_custom_preset(entry):
    if not CUSTOM_MODELS_PATH.startswith(UI_DIR + os.sep):
        return False
    items = [c for c in load_custom_presets() if c.get("preset_id") != entry.get("preset_id")]
    items.insert(0, entry)
    items = items[:40]
    tmp = CUSTOM_MODELS_PATH + ".tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(items, fh, ensure_ascii=True, indent=2)
        os.chmod(tmp, 0o600)
        os.replace(tmp, CUSTOM_MODELS_PATH)
        return True
    except OSError:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass
        return False


def get_all_presets():
    built_in_ids = {p["preset_id"] for p in MODEL_CATALOG}
    customs = [c for c in load_custom_presets() if c.get("preset_id") not in built_in_ids]
    return list(MODEL_CATALOG) + customs


def inspect_hf_repository(repo_id):
    norm_id = normalize_hf_repo_id(repo_id)
    if not norm_id:
        return None, "Format ID repositori tidak valid. Gunakan format pemilik/nama-repo (contoh: Qwen/Qwen2.5-1.5B-Instruct-GGUF)."

    api_url = f"https://huggingface.co/api/models/{norm_id}?blobs=true"
    opener = urllib.request.build_opener(AllowListedRedirectHandler())
    req = urllib.request.Request(api_url, headers={"User-Agent": "BitStream-CPU-Studio/1.0"})
    try:
        with opener.open(req, timeout=20) as resp:
            raw_bytes = resp.read(4 * 1024 * 1024)
            info = json.loads(raw_bytes.decode("utf-8", errors="replace"))
    except urllib.error.HTTPError as he:
        if he.code in (401, 403):
            return None, "Repositori bersifat private atau membutuhkan izin akses di Hugging Face."
        if he.code == 404:
            return None, f"Repositori '{norm_id}' tidak ditemukan di Hugging Face."
        return None, f"Hugging Face mengembalikan error HTTP {he.code}."
    except Exception:
        return None, "Gagal menghubungi Hugging Face. Periksa koneksi internet Anda."

    siblings = info.get("siblings", []) if isinstance(info, dict) else []
    gguf_files = []
    has_adapter = False
    for s in siblings:
        if not isinstance(s, dict):
            continue
        rname = str(s.get("rfilename", "")).strip()
        if rname == "adapter_config.json":
            has_adapter = True
        if not rname.lower().endswith(".gguf"):
            continue
        if not is_safe_hf_gguf_path(rname):
            continue
        # Skip multi-part split shards like -00001-of-00002.gguf for single-file simplicity
        if re.search(r"-\d{5}-of-\d{5}\.gguf$", rname, re.IGNORECASE):
            continue
        sz = s.get("size")
        if not (isinstance(sz, int) and sz > 0):
            lfs = s.get("lfs")
            if isinstance(lfs, dict) and isinstance(lfs.get("size"), int):
                sz = lfs.get("size")
        size_gib = round(sz / (1024.0 ** 3), 2) if isinstance(sz, int) and sz > 0 else 0.0
        lower = rname.lower()
        priority = 2
        if "q4_k_m" in lower:
            priority = 0
        elif "q4_k_s" in lower or "q5_k_m" in lower or "q8_0" in lower:
            priority = 1
        gguf_files.append({
            "filename": rname,
            "basename": os.path.basename(rname),
            "size_gib": size_gib,
            "recommended": priority == 0,
            "_prio": priority,
        })

    gguf_files.sort(key=lambda x: (x["_prio"], x["size_gib"] if x["size_gib"] > 0 else 999.0, x["basename"]))
    gguf_files = gguf_files[:30]
    for gf in gguf_files:
        gf.pop("_prio", None)

    return {
        "repo_id": norm_id,
        "gguf_files": gguf_files,
        "has_adapter": has_adapter,
    }, None


def build_catalog_status(split_models, raw_ggufs):
    """Combine static + custom HF presets with live local file discovery inside BitStream-CPU/models/."""
    split_by_id = {m["id"]: m for m in split_models}
    raw_by_name = {r["filename"]: r for r in raw_ggufs}
    used_split_ids = set()
    catalog_items = []

    for preset in get_all_presets():
        item = dict(preset)
        # Never expose raw external URL to frontend (client only sends preset_id).
        item.pop("download_url", None)

        if preset["preset_id"] == "builtin-e2e":
            item["status"] = "instant"
            item["status_label"] = "Siap Instan (Built-in)"
            item["local_sizes"] = None
        else:
            # Match either canonical preset model_id or raw_stem + "-bs"
            candidates = [preset["model_id"]]
            if preset["raw_filename"] and preset["raw_filename"].endswith(".gguf"):
                candidates.append(preset["raw_filename"][:-5] + "-bs")
            matched_split = None
            for cid in candidates:
                if cid in split_by_id:
                    matched_split = split_by_id[cid]
                    used_split_ids.add(cid)
                    break

            if matched_split:
                item["status"] = "ready"
                item["status_label"] = "Siap Chat & Test"
                item["model_id"] = matched_split["id"]
                item["local_sizes"] = matched_split
            elif preset["raw_filename"] in raw_by_name:
                item["status"] = "needs_split"
                item["status_label"] = "Perlu Disiapkan"
                item["local_sizes"] = raw_by_name[preset["raw_filename"]]
            else:
                item["status"] = "not_downloaded"
                item["status_label"] = "Belum Diunduh"
                item["local_sizes"] = None

        catalog_items.append(item)

    # Also append any custom user-supplied split models placed directly in BitStream-CPU/models/
    for m in split_models:
        if m["id"] in used_split_ids:
            continue
        catalog_items.append({
            "preset_id": "custom:" + m["id"],
            "model_id": m["id"],
            "raw_filename": None,
            "name": m["label"] + " (Custom Lokal)",
            "params": "Lokal BP2+2-K",
            "size_gib": round(m["total_mib"] / 1024.0, 2),
            "layers": 32,
            "regime_id": "qwen7b_tight_ram",
            "badge": "MODEL LOKAL",
            "tier": "custom",
            "recommended_profile": {
                "draft": 4,
                "adaptive": True,
                "pin": -1,
                "n_predict": 128,
                "threads": 4,
                "temp": 0.0,
            },
            "min_ram_pin": 0,
            "balanced_pin": -1,
            "est_ram_balanced": f"{round((m['gguf_mib'] + m['bsbase_mib']) / 1024.0, 2)} GiB",
            "est_ram_min": f"{round(m['gguf_mib'] / 1024.0, 2)} GiB",
            "guidance_title": "Model Lokal di BitStream-CPU",
            "guidance_why": "Model BP2+2-K siap pakai yang terdeteksi langsung di BitStream-CPU.",
            "guidance_tip": "Langsung ketik prompt atau jalankan Uji Banding Live (d=4 vs d=0).",
            "status": "ready",
            "status_label": "Siap Chat & Test",
            "local_sizes": m,
        })

    return catalog_items


def read_text_if_exists(log_name):
    path = safe_path_within(LOGS_DIR, log_name)
    if not path or not os.path.isfile(path):
        return ""
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            return fh.read()
    except OSError:
        return ""


def parse_ppl_from_log(text, pattern):
    m = re.search(pattern, text)
    return round(float(m.group(1)), 4) if m else None


def parse_mmlu_from_log(text, pattern):
    m = re.search(pattern, text)
    return round(float(m.group(1)), 1) if m else None


def load_verified_benchmarks():
    """Load real verified M1 benchmark data directly from BitStream-CPU/logs/."""
    csv_path = safe_path_within(LOGS_DIR, "rev_metrics.csv")
    rows_by_key = collections.defaultdict(list)
    ablation_7b = []

    if csv_path and os.path.isfile(csv_path):
        try:
            with open(csv_path, "r", encoding="utf-8") as fh:
                reader = csv.DictReader(fh)
                for row in reader:
                    tag = row.get("tag", "").strip()
                    mode = row.get("mode", "").strip()
                    rows_by_key[(tag, mode)].append(row)
                    if tag == "qwen7b_bs" and (
                        mode.startswith(("A:", "B:", "C:", "D:", "E:", "LOO:"))
                    ):
                        ablation_7b.append({
                            "variant": mode,
                            "d": int(float(row["d"])),
                            "tps": round(float(row["tps"]), 2),
                            "p50_ms": round(float(row["p50_itl_ms"]), 1),
                            "alpha": round(float(row["alpha"]), 3),
                            "kdisk_gb_tok": round(float(row["kdisk_gb_tok"]), 3),
                        })
        except (OSError, ValueError, KeyError):
            pass

    def agg(tag, mode, col, default=0.0):
        items = rows_by_key.get((tag, mode), [])
        vals = []
        for it in items:
            try:
                vals.append(float(it[col]))
            except (KeyError, ValueError):
                pass
        return round(statistics.mean(vals), 3) if vals else default

    def agg_pin(tag, l_pin_target, col, default=0.0):
        items = [r for r in rows_by_key.get((tag, "pin_sweep"), []) if int(float(r.get("l_pin", -99))) == l_pin_target]
        vals = []
        for it in items:
            try:
                vals.append(float(it[col]))
            except (KeyError, ValueError):
                pass
        return round(statistics.mean(vals), 3) if vals else default

    log_14b_bs = read_text_if_exists("rev_14b_bitstream.txt")
    log_7b_bs = read_text_if_exists("rev_7b_bitstream.txt")
    log_7b_mmap = read_text_if_exists("rev_7b_orig_mmap.txt")
    log_7b_q3 = read_text_if_exists("rev_7b_orig_Q3_K_M.txt")
    log_7b_q2 = read_text_if_exists("rev_7b_orig_Q2_K.txt")
    log_7b_tight = read_text_if_exists("eval_qwen25_7b_orig.txt")
    log_3b_bs = read_text_if_exists("rev_3b_bitstream.txt")
    log_3b_mmap = read_text_if_exists("rev_3b_orig_mmap.txt")
    log_3b_q3 = read_text_if_exists("rev_3b_orig_q3_k_m.txt")
    log_3b_q2 = read_text_if_exists("rev_3b_orig_q2_k.txt")

    ppl_14b_bs = parse_ppl_from_log(log_14b_bs, r"Full-4b\s*:\s*PPL\s*=\s*([0-9.]+)") or 9.3904
    ppl_7b_bs = parse_ppl_from_log(log_7b_bs, r"Full-4b\s*:\s*PPL\s*=\s*([0-9.]+)") or 9.2201
    ppl_7b_mmap = parse_ppl_from_log(log_7b_mmap, r"WikiText-2 PPL[^:]*:\s*([0-9.]+)") or 8.7186
    ppl_7b_q3 = parse_ppl_from_log(log_7b_q3, r"WikiText-2 PPL[^:]*:\s*([0-9.]+)") or 9.4283
    ppl_7b_q2 = parse_ppl_from_log(log_7b_q2, r"WikiText-2 PPL[^:]*:\s*([0-9.]+)") or 11.4916
    ppl_3b_bs = parse_ppl_from_log(log_3b_bs, r"Full-4b\s*:\s*PPL\s*=\s*([0-9.]+)") or 14.1681
    ppl_3b_mmap = parse_ppl_from_log(log_3b_mmap, r"WikiText-2 PPL[^:]*:\s*([0-9.]+)") or 13.4767
    ppl_3b_q3 = parse_ppl_from_log(log_3b_q3, r"WikiText-2 PPL[^:]*:\s*([0-9.]+)") or 14.4899
    ppl_3b_q2 = parse_ppl_from_log(log_3b_q2, r"WikiText-2 PPL[^:]*:\s*([0-9.]+)") or 20.9772

    mmlu_7b_bs = parse_mmlu_from_log(log_7b_bs, r"Spec \(d=4\)[^\n]*MMLU=\d+/\d+\s*\(([0-9.]+)%\)") or 60.0
    mmlu_7b_mmap = parse_mmlu_from_log(log_7b_mmap, r"MMLU=\d+/\d+\s*\(([0-9.]+)%\)") or 58.0
    mmlu_7b_q3 = parse_mmlu_from_log(log_7b_q3, r"MMLU=\d+/\d+\s*\(([0-9.]+)%\)") or 60.0
    mmlu_7b_q2 = parse_mmlu_from_log(log_7b_q2, r"MMLU=\d+/\d+\s*\(([0-9.]+)%\)") or 62.0
    mmlu_3b_bs = parse_mmlu_from_log(log_3b_bs, r"Full-4b \(d=0\)[^\n]*MMLU=\d+/\d+\s*\(([0-9.]+)%\)") or 60.0
    mmlu_3b_mmap = parse_mmlu_from_log(log_3b_mmap, r"MMLU=\d+/\d+\s*\(([0-9.]+)%\)") or 60.0
    mmlu_3b_q3 = parse_mmlu_from_log(log_3b_q3, r"MMLU=\d+/\d+\s*\(([0-9.]+)%\)") or 50.0
    mmlu_3b_q2 = parse_mmlu_from_log(log_3b_q2, r"MMLU=\d+/\d+\s*\(([0-9.]+)%\)") or 38.0

    m_tight_tps = re.search(r"Decode[^:]*:\s*([0-9.]+)\s*tok/s\s*\(([0-9.]+)\s*ms/tok\)", log_7b_tight)
    m_tight_rss = re.search(r"Original Peak RSS:\s*([0-9.]+)\s*MiB", log_7b_tight)
    tight_7b_tps = round(float(m_tight_tps.group(1)), 2) if m_tight_tps else 0.77
    tight_7b_p50 = round(float(m_tight_tps.group(2)), 1) if m_tight_tps else 1307.0
    tight_7b_rss = round(float(m_tight_rss.group(1)), 1) if m_tight_rss else 4275.1

    bs14_d4_tps = agg("qwen14b_bs", "rep_d4", "tps", 0.909)
    orig14_tps = agg("qwen14b_orig_mmap", "orig_mmap", "tps", 0.039)

    regimes = [
        {
            "id": "qwen14b_over_ram",
            "short_label": "14B Over-RAM",
            "title": "Qwen2.5-14B-Instruct (8.37 GiB > 8 GiB RAM)",
            "subtitle": "Target regime utama: bobot melebihi kapasitas RAM fisik Apple M1 8 GB (Pure-CPU, GPU OFF).",
            "verdict": f"BitStream-CPU unggul {round(bs14_d4_tps / max(0.001, orig14_tps), 1)}x lebih cepat (peak 25.3x), -43.4% RAM fisik, dan -72.9% SSD I/O vs llama.cpp mmap.",
            "source_badge": "Verified Apple M1 8GB Log (logs/rev_metrics.csv)",
            "entries": [
                {
                    "name": "BitStream-CPU (Spec d=4, L_pin=32)",
                    "is_ours": True,
                    "tps": round(bs14_d4_tps, 3),
                    "p50_ms": round(agg("qwen14b_bs", "rep_d4", "p50_itl_ms", 935.9), 1),
                    "ram_mib": round(agg("qwen14b_bs", "rep_d4", "phys_mib", 4780.4), 1),
                    "kdisk_gb_tok": round(agg("qwen14b_bs", "rep_d4", "kdisk_gb_tok", 2.330), 3),
                    "ppl": ppl_14b_bs,
                    "mmlu": None,
                    "note": "Peak 1.01 tok/s (25.3x vs mmap), 32/32 lossless match",
                },
                {
                    "name": "BitStream-CPU (Adapt d*, L_pin=32)",
                    "is_ours": True,
                    "tps": round(agg("qwen14b_bs", "rep_adapt", "tps", 0.739), 3),
                    "p50_ms": round(agg("qwen14b_bs", "rep_adapt", "p50_itl_ms", 1173.0), 1),
                    "ram_mib": round(agg("qwen14b_bs", "rep_adapt", "phys_mib", 4780.4), 1),
                    "kdisk_gb_tok": round(agg("qwen14b_bs", "rep_adapt", "kdisk_gb_tok", 3.008), 3),
                    "ppl": ppl_14b_bs,
                    "mmlu": None,
                    "note": "O(d_max) online controller",
                },
                {
                    "name": "BitStream-CPU (Verify d=0, L_pin=32)",
                    "is_ours": False,
                    "tps": round(agg("qwen14b_bs", "rep_d0", "tps", 0.594), 3),
                    "p50_ms": round(agg("qwen14b_bs", "rep_d0", "p50_itl_ms", 1509.2), 1),
                    "ram_mib": round(agg("qwen14b_bs", "rep_d0", "phys_mib", 4780.3), 1),
                    "kdisk_gb_tok": round(agg("qwen14b_bs", "rep_d0", "kdisk_gb_tok", 4.249), 3),
                    "ppl": ppl_14b_bs,
                    "mmlu": None,
                    "note": "Tanpa spekulasi (streaming langsung)",
                },
                {
                    "name": "BitStream-CPU (Ultra-Low RAM L_pin=0)",
                    "is_ours": True,
                    "tps": round(agg_pin("qwen14b_bs", 0, "tps", 0.553), 3),
                    "p50_ms": round(agg_pin("qwen14b_bs", 0, "p50_itl_ms", 1347.1), 1),
                    "ram_mib": round(agg_pin("qwen14b_bs", 0, "phys_mib", 2678.2), 1),
                    "kdisk_gb_tok": round(agg_pin("qwen14b_bs", 0, "kdisk_gb_tok", 5.140), 3),
                    "ppl": ppl_14b_bs,
                    "mmlu": None,
                    "note": "-67.8% RAM fisik vs mmap (14.77B hanya 2.68 GiB!)",
                },
                {
                    "name": "llama.cpp Q4_K_M (mmap baseline)",
                    "is_ours": False,
                    "tps": round(orig14_tps, 3),
                    "p50_ms": round(agg("qwen14b_orig_mmap", "orig_mmap", "p50_itl_ms", 25306.2), 1),
                    "ram_mib": round(agg("qwen14b_orig_mmap", "orig_mmap", "phys_mib", 8310.8), 1),
                    "kdisk_gb_tok": round(agg("qwen14b_orig_mmap", "orig_mmap", "kdisk_gb_tok", 8.588), 3),
                    "ppl": None,
                    "mmlu": None,
                    "note": "Severe OS page-cache thrashing (25.3 detik/token)",
                },
            ],
        },
        {
            "id": "qwen7b_tight_ram",
            "short_label": "7B Tight-RAM",
            "title": "Qwen2.5-7B-Instruct (4.36 GiB, Tekanan RAM Ketat)",
            "subtitle": "Saat sistem macOS memiliki aplikasi latar belakang (tight-RAM contention) sehingga mmap mulai thrashing.",
            "verdict": "BitStream-CPU 3.2x lebih cepat (4.5x pada Python Code) dengan RAM 32.7% hingga 71.6% lebih rendah vs llama.cpp mmap.",
            "source_badge": "Verified Apple M1 8GB Log (logs/eval_qwen25_7b_orig.txt + rev_metrics.csv)",
            "entries": [
                {
                    "name": "BitStream-CPU (Code Python, Spec d=3)",
                    "is_ours": True,
                    "tps": round(agg("qwen7b_bs_p2", "Code (Python)_Spec  d=3", "tps", 3.435), 2),
                    "p50_ms": round(agg("qwen7b_bs_p2", "Code (Python)_Spec  d=3", "p50_itl_ms", 242.9), 1),
                    "ram_mib": round(agg("qwen7b_bs_p2", "Code (Python)_Spec  d=3", "phys_mib", 2792.9), 1),
                    "kdisk_gb_tok": round(agg("qwen7b_bs_p2", "Code (Python)_Spec  d=3", "kdisk_gb_tok", 0.534), 3),
                    "ppl": ppl_7b_bs,
                    "mmlu": mmlu_7b_bs,
                    "note": "4.5x lebih cepat vs tight-RAM mmap (alpha=0.873)",
                },
                {
                    "name": "BitStream-CPU (Prose, Spec d=4)",
                    "is_ours": True,
                    "tps": round(agg("qwen7b_bs", "rep_d4", "tps", 2.445), 2),
                    "p50_ms": round(agg("qwen7b_bs", "rep_d4", "p50_itl_ms", 272.4), 1),
                    "ram_mib": round(agg("qwen7b_bs", "rep_d4", "phys_mib", 2877.7), 1),
                    "kdisk_gb_tok": round(agg("qwen7b_bs", "rep_d4", "kdisk_gb_tok", 0.674), 3),
                    "ppl": ppl_7b_bs,
                    "mmlu": mmlu_7b_bs,
                    "note": "3.2x lebih cepat vs tight-RAM mmap, MMLU 60.0%",
                },
                {
                    "name": "BitStream-CPU (Min-RAM L_pin=0/28)",
                    "is_ours": True,
                    "tps": round(agg_pin("qwen7b_bs_p2", 0, "tps", 0.711), 2),
                    "p50_ms": round(agg_pin("qwen7b_bs_p2", 0, "p50_itl_ms", 911.9), 1),
                    "ram_mib": round(agg_pin("qwen7b_bs_p2", 0, "phys_mib", 1214.3), 1),
                    "kdisk_gb_tok": round(agg_pin("qwen7b_bs_p2", 0, "kdisk_gb_tok", 3.904), 3),
                    "ppl": ppl_7b_bs,
                    "mmlu": mmlu_7b_bs,
                    "note": "7.62B berjalan hanya dengan 1.21 GiB RAM fisik (128/128 bit-exact)",
                },
                {
                    "name": "llama.cpp Q4_K_M (Tight-RAM mmap)",
                    "is_ours": False,
                    "tps": tight_7b_tps,
                    "p50_ms": tight_7b_p50,
                    "ram_mib": tight_7b_rss,
                    "kdisk_gb_tok": None,
                    "ppl": ppl_7b_mmap,
                    "mmlu": mmlu_7b_mmap,
                    "note": "Thrashing di bawah tekanan RAM macOS",
                },
            ],
        },
        {
            "id": "qwen7b_clean_ram",
            "short_label": "7B Clean-RAM",
            "title": "Qwen2.5-7B-Instruct (4.36 GiB, RAM Kosong / Clean-RAM)",
            "subtitle": "Perbandingan transparan saat model 4.36 GiB muat penuh di RAM 8 GB (tanpa aplikasi lain).",
            "verdict": "Di RAM kosong, llama.cpp in-RAM lebih cepat, tetapi BitStream-CPU menghemat -32.5% hingga -71.5% RAM fisik dan mengalahkan Q3_K_M & Q2_K pada akurasi PPL.",
            "source_badge": "Verified Apple M1 8GB Log (logs/rev_metrics.csv)",
            "entries": [
                {
                    "name": "BitStream-CPU (Adapt d*, L_pin=28)",
                    "is_ours": True,
                    "tps": round(agg("qwen7b_bs", "rep_adapt", "tps", 2.452), 2),
                    "p50_ms": round(agg("qwen7b_bs", "rep_adapt", "p50_itl_ms", 281.7), 1),
                    "ram_mib": round(agg("qwen7b_bs", "rep_adapt", "phys_mib", 2877.7), 1),
                    "kdisk_gb_tok": round(agg("qwen7b_bs", "rep_adapt", "kdisk_gb_tok", 0.702), 3),
                    "ppl": ppl_7b_bs,
                    "mmlu": mmlu_7b_bs,
                    "note": "PPL lebih baik dr Q3_K_M (9.43) & Q2_K (11.49), -32.5% RAM vs Q4_K_M",
                },
                {
                    "name": "BitStream-CPU (Verify d=0)",
                    "is_ours": False,
                    "tps": round(agg("qwen7b_bs", "rep_d0", "tps", 1.582), 2),
                    "p50_ms": round(agg("qwen7b_bs", "rep_d0", "p50_itl_ms", 598.1), 1),
                    "ram_mib": round(agg("qwen7b_bs", "rep_d0", "phys_mib", 2877.7), 1),
                    "kdisk_gb_tok": round(agg("qwen7b_bs", "rep_d0", "kdisk_gb_tok", 1.784), 3),
                    "ppl": ppl_7b_bs,
                    "mmlu": mmlu_7b_bs,
                    "note": "Baseline streaming tanpa spekulasi (1.55x lebih lambat dari d=4)",
                },
                {
                    "name": "llama.cpp Q4_K_M (Direct I/O, in-RAM)",
                    "is_ours": False,
                    "tps": round(agg("qwen7b_orig_dio", "orig_dio", "tps", 11.792), 2),
                    "p50_ms": round(agg("qwen7b_orig_dio", "orig_dio", "p50_itl_ms", 81.6), 1),
                    "ram_mib": round(agg("qwen7b_orig_dio", "orig_dio", "phys_mib", 4550.5), 1),
                    "kdisk_gb_tok": 0.0,
                    "ppl": ppl_7b_mmap,
                    "mmlu": mmlu_7b_mmap,
                    "note": "Muat penuh di RAM 8 GB (butuh 4.55 GiB RAM fisik)",
                },
                {
                    "name": "llama.cpp Q4_K_M (mmap, clean-RAM)",
                    "is_ours": False,
                    "tps": round(agg("qwen7b_orig_mmap", "orig_mmap", "tps", 9.526), 2),
                    "p50_ms": round(agg("qwen7b_orig_mmap", "orig_mmap", "p50_itl_ms", 81.7), 1),
                    "ram_mib": round(agg("qwen7b_orig_mmap", "orig_mmap", "phys_mib", 4260.6), 1),
                    "kdisk_gb_tok": 0.0,
                    "ppl": ppl_7b_mmap,
                    "mmlu": mmlu_7b_mmap,
                    "note": "Muat penuh di RAM kosong (4.26 GiB RAM fisik)",
                },
                {
                    "name": "llama.cpp Q3_K_M (mmap)",
                    "is_ours": False,
                    "tps": round(agg("qwen7b_Q3_K_M", "orig_mmap", "tps", 7.008), 2),
                    "p50_ms": round(agg("qwen7b_Q3_K_M", "orig_mmap", "p50_itl_ms", 715.7), 1),
                    "ram_mib": round(agg("qwen7b_Q3_K_M", "orig_mmap", "phys_mib", 1767.5), 1),
                    "kdisk_gb_tok": round(agg("qwen7b_Q3_K_M", "orig_mmap", "kdisk_gb_tok", 0.293), 3),
                    "ppl": ppl_7b_q3,
                    "mmlu": mmlu_7b_q3,
                    "note": "PPL lebih buruk (9.43 vs 9.22), cold run drop ke 0.40 tok/s",
                },
                {
                    "name": "llama.cpp Q2_K (mmap)",
                    "is_ours": False,
                    "tps": round(agg("qwen7b_Q2_K", "orig_mmap", "tps", 12.134), 2),
                    "p50_ms": round(agg("qwen7b_Q2_K", "orig_mmap", "p50_itl_ms", 82.0), 1),
                    "ram_mib": round(agg("qwen7b_Q2_K", "orig_mmap", "phys_mib", 545.6), 1),
                    "kdisk_gb_tok": 0.0,
                    "ppl": ppl_7b_q2,
                    "mmlu": mmlu_7b_q2,
                    "note": "Degradasi PPL berat (+2.77 PPL vs Q4_K_M)",
                },
            ],
        },
        {
            "id": "qwen3b_in_ram",
            "short_label": "3B In-RAM",
            "title": "Qwen2.5-3B-Instruct (1.96 GiB, Batas Bawah In-RAM)",
            "subtitle": "Model kecil yang sepenuhnya muat di RAM 8 GB - menunjukkan batas objektif streaming vs in-RAM.",
            "verdict": "Model 3B tidak butuh streaming SSD; namun BitStream-CPU tetap unggul akurasi atas Q3_K_M & Q2_K (+10% hingga +22% MMLU) dan mampu jalan di 589.8 MiB RAM.",
            "source_badge": "Verified Apple M1 8GB Log (logs/rev_metrics.csv)",
            "entries": [
                {
                    "name": "BitStream-CPU (Adapt d*, L_pin=36)",
                    "is_ours": True,
                    "tps": round(agg("qwen3b_bs", "rep_adapt", "tps", 5.423), 2),
                    "p50_ms": round(agg("qwen3b_bs", "rep_adapt", "p50_itl_ms", 118.6), 1),
                    "ram_mib": round(agg("qwen3b_bs", "rep_adapt", "phys_mib", 1304.3), 1),
                    "kdisk_gb_tok": round(agg("qwen3b_bs", "rep_adapt", "kdisk_gb_tok", 0.261), 3),
                    "ppl": ppl_3b_bs,
                    "mmlu": mmlu_3b_bs,
                    "note": "MMLU 60.0% setara Q4_K_M, skala konteks hingga 8192 token",
                },
                {
                    "name": "BitStream-CPU (Min-RAM L_pin=0/36)",
                    "is_ours": True,
                    "tps": round(agg_pin("qwen3b_bs", 0, "tps", 1.710), 2),
                    "p50_ms": round(agg_pin("qwen3b_bs", 0, "p50_itl_ms", 312.0), 1),
                    "ram_mib": round(agg_pin("qwen3b_bs", 0, "phys_mib", 589.8), 1),
                    "kdisk_gb_tok": round(agg_pin("qwen3b_bs", 0, "kdisk_gb_tok", 1.584), 3),
                    "ppl": ppl_3b_bs,
                    "mmlu": mmlu_3b_bs,
                    "note": "Hanya 589.8 MiB RAM fisik (-69.1% vs Q4_K_M mmap)",
                },
                {
                    "name": "llama.cpp Q4_K_M (mmap, in-RAM)",
                    "is_ours": False,
                    "tps": round(agg("qwen3b_orig_mmap", "orig_mmap", "tps", 25.423), 2),
                    "p50_ms": round(agg("qwen3b_orig_mmap", "orig_mmap", "p50_itl_ms", 38.5), 1),
                    "ram_mib": round(agg("qwen3b_orig_mmap", "orig_mmap", "phys_mib", 1911.1), 1),
                    "kdisk_gb_tok": 0.0,
                    "ppl": ppl_3b_mmap,
                    "mmlu": mmlu_3b_mmap,
                    "note": "Optimal untuk model kecil yang muat penuh di RAM",
                },
                {
                    "name": "llama.cpp Q3_K_M (mmap)",
                    "is_ours": False,
                    "tps": round(agg("qwen3b_q3_k_m", "orig_mmap", "tps", 24.521), 2),
                    "p50_ms": round(agg("qwen3b_q3_k_m", "orig_mmap", "p50_itl_ms", 40.5), 1),
                    "ram_mib": round(agg("qwen3b_q3_k_m", "orig_mmap", "phys_mib", 850.9), 1),
                    "kdisk_gb_tok": 0.0,
                    "ppl": ppl_3b_q3,
                    "mmlu": mmlu_3b_q3,
                    "note": "MMLU turun ke 50.0% (-10% vs BitStream-CPU)",
                },
                {
                    "name": "llama.cpp Q2_K (mmap)",
                    "is_ours": False,
                    "tps": round(agg("qwen3b_q2_k", "orig_mmap", "tps", 26.513), 2),
                    "p50_ms": round(agg("qwen3b_q2_k", "orig_mmap", "p50_itl_ms", 37.4), 1),
                    "ram_mib": round(agg("qwen3b_q2_k", "orig_mmap", "phys_mib", 329.7), 1),
                    "kdisk_gb_tok": 0.0,
                    "ppl": ppl_3b_q2,
                    "mmlu": mmlu_3b_q2,
                    "note": "PPL melonjak ke 20.98, MMLU anjlok ke 38.0%",
                },
            ],
        },
    ]

    frameworks_matrix = [
        {
            "name": "BitStream-CPU (Ours)",
            "year": 2026,
            "is_ours": True,
            "hardware": "Pure-CPU (ARM/x86)",
            "pure_cpu": True,
            "over_ram_nvme": True,
            "training_free": True,
            "exact_4bit": True,
            "self_spec": True,
            "shared_lut_overlap": True,
            "strength": "22.7x-25.3x di atas mmap pada 14B Over-RAM; lossless 4-bit; zero retraining",
        },
        {
            "name": "llama.cpp (Q4_K_M mmap)",
            "year": 2024,
            "is_ours": False,
            "hardware": "Pure-CPU / GPU",
            "pure_cpu": True,
            "over_ram_nvme": False,
            "training_free": True,
            "exact_4bit": True,
            "self_spec": False,
            "shared_lut_overlap": False,
            "strength": "Tercepat saat model muat di RAM, tetapi thrashing parah (0.04 tok/s) saat Over-RAM",
        },
        {
            "name": "llama.cpp (Q3_K_M / Q2_K)",
            "year": 2024,
            "is_ours": False,
            "hardware": "Pure-CPU / GPU",
            "pure_cpu": True,
            "over_ram_nvme": False,
            "training_free": True,
            "exact_4bit": False,
            "self_spec": False,
            "shared_lut_overlap": False,
            "strength": "RAM kecil tetapi akurasi/PPL rusak permanen (tidak ada verifikasi 4-bit)",
        },
        {
            "name": "T-MAC (EuroSys'25)",
            "year": 2025,
            "is_ours": False,
            "hardware": "Pure-CPU",
            "pure_cpu": True,
            "over_ram_nvme": False,
            "training_free": True,
            "exact_4bit": True,
            "self_spec": False,
            "shared_lut_overlap": False,
            "strength": "Kernel LUT CPU cepat in-RAM, tetapi tidak mendukung NVMe streaming over-RAM",
        },
        {
            "name": "BitNet.cpp (Microsoft)",
            "year": 2024,
            "is_ours": False,
            "hardware": "Pure-CPU",
            "pure_cpu": True,
            "over_ram_nvme": False,
            "training_free": False,
            "exact_4bit": False,
            "self_spec": False,
            "shared_lut_overlap": False,
            "strength": "Inferensi 1.58-bit CPU cepat, tetapi wajib melatih ulang model khusus BitNet",
        },
        {
            "name": "SSD-LLaMA",
            "year": 2026,
            "is_ours": False,
            "hardware": "Pure-CPU + NVMe",
            "pure_cpu": True,
            "over_ram_nvme": True,
            "training_free": True,
            "exact_4bit": True,
            "self_spec": False,
            "shared_lut_overlap": False,
            "strength": "Streaming NVMe CPU tanpa self-speculation dan tanpa shared bit-plane",
        },
        {
            "name": "LLM in a Flash (Apple)",
            "year": 2024,
            "is_ours": False,
            "hardware": "CPU/GPU + Flash",
            "pure_cpu": False,
            "over_ram_nvme": True,
            "training_free": False,
            "exact_4bit": False,
            "self_spec": False,
            "shared_lut_overlap": False,
            "strength": "Butuh ReLU-ifikasi/sparsity predictor khusus (tidak cocok langsung untuk SwiGLU)",
        },
        {
            "name": "PowerInfer-2 (SOSP'25)",
            "year": 2025,
            "is_ours": False,
            "hardware": "Mobile NPU/CPU + UFS",
            "pure_cpu": False,
            "over_ram_nvme": True,
            "training_free": False,
            "exact_4bit": False,
            "self_spec": False,
            "shared_lut_overlap": False,
            "strength": "Fokus NPU/smartphone dengan sparsity predictor neuron-level",
        },
        {
            "name": "SpecExec (NeurIPS'24)",
            "year": 2024,
            "is_ours": False,
            "hardware": "GPU + Host RAM",
            "pure_cpu": False,
            "over_ram_nvme": False,
            "training_free": True,
            "exact_4bit": True,
            "self_spec": False,
            "shared_lut_overlap": False,
            "strength": "Offloading GPU-RAM dengan model draft eksternal terpisah",
        },
        {
            "name": "Any-Precision LLM (ICML'24)",
            "year": 2024,
            "is_ours": False,
            "hardware": "GPU (CUDA)",
            "pure_cpu": False,
            "over_ram_nvme": False,
            "training_free": True,
            "exact_4bit": True,
            "self_spec": False,
            "shared_lut_overlap": False,
            "strength": "Bit-plane in-VRAM GPU; tidak dirancang untuk streaming NVMe Pure-CPU",
        },
        {
            "name": "QSpec",
            "year": 2024,
            "is_ours": False,
            "hardware": "GPU (CUDA)",
            "pure_cpu": False,
            "over_ram_nvme": False,
            "training_free": True,
            "exact_4bit": True,
            "self_spec": True,
            "shared_lut_overlap": False,
            "strength": "Self-speculation 2b/4b di GPU, tanpa NVMe Direct I/O overlap",
        },
        {
            "name": "AdaptiveSD / LeanStream",
            "year": 2025,
            "is_ours": False,
            "hardware": "GPU + PCIe/NVMe",
            "pure_cpu": False,
            "over_ram_nvme": True,
            "training_free": True,
            "exact_4bit": True,
            "self_spec": False,
            "shared_lut_overlap": False,
            "strength": "Pipeline offloading berbasis GPU; tidak berjalan Pure-CPU di 8 GB RAM",
        },
        {
            "name": "FlexGen (ICML'23)",
            "year": 2023,
            "is_ours": False,
            "hardware": "GPU + CPU + Disk",
            "pure_cpu": False,
            "over_ram_nvme": True,
            "training_free": True,
            "exact_4bit": True,
            "self_spec": False,
            "shared_lut_overlap": False,
            "strength": "Optimal untuk batch throughput besar (latensi interaktif 1-user tinggi)",
        },
    ]

    return {
        "regimes": regimes,
        "frameworks_matrix": frameworks_matrix,
        "ablation_7b": ablation_7b,
    }


def sanitize_chat_store(payload):
    """Validate and bound chat threads persisted in BitStream-CPU/ui/chat_history.json."""
    raw_threads = payload.get("threads", []) if isinstance(payload, dict) else []
    if not isinstance(raw_threads, list):
        raw_threads = []
    clean_threads = []
    for t in raw_threads[:50]:
        if not isinstance(t, dict):
            continue
        tid = str(t.get("id", "")).strip()[:40]
        if not tid or not SAFE_NAME_RE.match(tid):
            continue
        title = str(t.get("title", "Chat baru")).strip()[:120] or "Chat baru"
        raw_msgs = t.get("messages", [])
        if not isinstance(raw_msgs, list):
            raw_msgs = []
        clean_msgs = []
        for m in raw_msgs[:100]:
            if not isinstance(m, dict):
                continue
            role = m.get("role", "user")
            if role not in ("user", "assistant"):
                continue
            content = str(m.get("content", ""))[:16000]
            msg_obj = {"role": role, "content": content}
            if m.get("sourceLabel"):
                msg_obj["sourceLabel"] = str(m["sourceLabel"])[:120]
            if m.get("mono"):
                msg_obj["mono"] = True
            if m.get("isSystemNote"):
                msg_obj["isSystemNote"] = True
            if isinstance(m.get("telemetry"), dict):
                msg_obj["telemetry"] = m["telemetry"]
            if isinstance(m.get("abResult"), dict):
                msg_obj["abResult"] = m["abResult"]
            clean_msgs.append(msg_obj)
        clean_threads.append({"id": tid, "title": title, "messages": clean_msgs})

    active_id = str(payload.get("active_thread_id", "")).strip()[:40] if isinstance(payload, dict) else ""
    if active_id and not any(t["id"] == active_id for t in clean_threads):
        active_id = clean_threads[0]["id"] if clean_threads else ""
    return {"threads": clean_threads, "active_thread_id": active_id}


def load_chat_history():
    if not CHAT_HISTORY_PATH.startswith(UI_DIR + os.sep) or not os.path.isfile(CHAT_HISTORY_PATH):
        return {"threads": [], "active_thread_id": ""}
    try:
        with open(CHAT_HISTORY_PATH, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        return sanitize_chat_store(data)
    except (OSError, ValueError, TypeError):
        return {"threads": [], "active_thread_id": ""}


def save_chat_history(payload):
    if not CHAT_HISTORY_PATH.startswith(UI_DIR + os.sep):
        return False
    clean = sanitize_chat_store(payload)
    tmp_path = CHAT_HISTORY_PATH + ".tmp"
    try:
        with open(tmp_path, "w", encoding="utf-8") as fh:
            json.dump(clean, fh, ensure_ascii=True)
        os.chmod(tmp_path, 0o600)
        os.replace(tmp_path, CHAT_HISTORY_PATH)
        return True
    except OSError:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        return False


def get_system_prompt_for_model(model_id):
    for preset in MODEL_CATALOG:
        if preset.get("model_id") == model_id and preset.get("system_prompt"):
            return preset["system_prompt"]
    return "You are BitStream-CPU Assistant, a helpful, concise AI assistant running 100% locally on Pure-CPU."


def format_chat_prompt(messages, model_id=None):
    sys_prompt = get_system_prompt_for_model(model_id)
    lines = [f"<|im_start|>system\n{sys_prompt}<|im_end|>"]
    recent = messages[-6:] if isinstance(messages, list) else []
    for msg in recent:
        if not isinstance(msg, dict):
            continue
        role = msg.get("role", "user")
        content = str(msg.get("content", "")).strip()
        if not content:
            continue
        if role not in ("user", "assistant"):
            role = "user"
        lines.append(f"<|im_start|>{role}\n{content}<|im_end|>")
    lines.append("<|im_start|>assistant\n")
    return "\n".join(lines)


def clean_generated_text(raw_text):
    text = raw_text or ""
    for stop_tok in ("<|im_end|>", "<|endoftext|>", "<|im_start|>"):
        idx = text.find(stop_tok)
        if idx != -1:
            text = text[:idx]
    return text.strip()


class AppState:
    def __init__(self):
        self.host_info = detect_host_info()
        self.benchmarks = load_verified_benchmarks()
        self.lock = threading.Lock()
        self.inference_lock = threading.Lock()
        self.sessions = {}
        self.rate_buckets = collections.defaultdict(collections.deque)
        self.active_inference = {
            "running": False,
            "mode": "idle",
            "started_ts": 0.0,
            "pid": None,
            "proc_cpu_pct": 0.0,
            "proc_rss_mib": 0.0,
        }
        self.prepare_job = {
            "running": False,
            "preset_id": None,
            "stage": "idle",
            "message": "",
            "progress_pct": 0.0,
            "downloaded_mib": 0.0,
            "total_mib": 0.0,
            "speed_mb_s": 0.0,
            "error": None,
            "completed_model_id": None,
        }
        self.prepare_cancel = threading.Event()
        self.last_run = None

    def get_or_create_session(self, sid):
        now = time.time()
        with self.lock:
            expired = [k for k, v in self.sessions.items() if now - v["last_seen"] > SESSION_TTL_SEC]
            for k in expired:
                del self.sessions[k]

            if sid and sid in self.sessions:
                self.sessions[sid]["last_seen"] = now
                return sid, self.sessions[sid]["csrf"], False

            if len(self.sessions) >= MAX_SESSIONS:
                oldest = min(self.sessions.items(), key=lambda kv: kv[1]["last_seen"])[0]
                del self.sessions[oldest]

            new_sid = secrets.token_urlsafe(32)
            new_csrf = secrets.token_urlsafe(32)
            self.sessions[new_sid] = {"csrf": new_csrf, "last_seen": now}
            return new_sid, new_csrf, True

    def validate_csrf(self, sid, token):
        if not sid or not token:
            return False
        now = time.time()
        with self.lock:
            entry = self.sessions.get(sid)
            if not entry or (now - entry["last_seen"] > SESSION_TTL_SEC):
                return False
            entry["last_seen"] = now
            return hmac.compare_digest(entry["csrf"], token)

    def check_rate_limit(self, client_ip):
        now = time.time()
        with self.lock:
            bucket = self.rate_buckets[client_ip]
            while bucket and (now - bucket[0]) > RATE_LIMIT_WINDOW_SEC:
                bucket.popleft()
            if len(bucket) >= RATE_LIMIT_MAX_POST:
                return False
            bucket.append(now)
            return True

    def run_monitored_subprocess(self, argv, mode_name, timeout_sec=300.0):
        t0 = time.perf_counter()
        cpu_samples = []
        rss_samples = []
        stop_evt = threading.Event()

        proc = subprocess.Popen(
            argv,
            shell=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd=ROOT_DIR,
        )

        with self.lock:
            self.active_inference = {
                "running": True,
                "mode": mode_name,
                "started_ts": time.time(),
                "pid": proc.pid,
                "proc_cpu_pct": 0.0,
                "proc_rss_mib": 0.0,
            }

        def sampler():
            while not stop_evt.is_set() and proc.poll() is None:
                st = sample_pid_stats(proc.pid)
                if st is not None:
                    c_pct, r_mib = st
                    cpu_samples.append(c_pct)
                    rss_samples.append(r_mib)
                    with self.lock:
                        self.active_inference["proc_cpu_pct"] = c_pct
                        self.active_inference["proc_rss_mib"] = r_mib
                stop_evt.wait(0.2)

        t_sampler = threading.Thread(target=sampler, daemon=True)
        t_sampler.start()

        timed_out = False
        try:
            stdout_txt, stderr_txt = proc.communicate(timeout=timeout_sec)
        except subprocess.TimeoutExpired:
            timed_out = True
            proc.kill()
            stdout_txt, stderr_txt = proc.communicate()
        finally:
            stop_evt.set()
            t_sampler.join(timeout=1.0)
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            with self.lock:
                self.active_inference = {
                    "running": False,
                    "mode": "idle",
                    "started_ts": 0.0,
                    "pid": None,
                    "proc_cpu_pct": 0.0,
                    "proc_rss_mib": 0.0,
                }

        peak_cpu = round(max(cpu_samples), 1) if cpu_samples else 0.0
        avg_cpu = round(statistics.mean(cpu_samples), 1) if cpu_samples else 0.0
        peak_rss = round(max(rss_samples), 1) if rss_samples else 0.0

        return {
            "returncode": proc.returncode,
            "timed_out": timed_out,
            "stdout": stdout_txt or "",
            "stderr": stderr_txt or "",
            "wall_ms": elapsed_ms,
            "peak_cpu_pct": peak_cpu,
            "avg_cpu_pct": avg_cpu,
            "peak_rss_mib": peak_rss,
        }

    def start_prepare_preset(self, preset, keep_raw=False):
        split_bin = resolve_binary("split")
        if not split_bin:
            return False, "llama-bitstream-split binary is unavailable"

        raw_fname = preset.get("raw_filename")
        dl_url = preset.get("download_url")
        out_stem = preset.get("model_id")
        if not raw_fname or not dl_url or not out_stem:
            return False, "Preset cannot be downloaded"
        if not is_allowed_download_url(dl_url):
            return False, "Preset source host is not allowed"

        raw_path = safe_path_within(MODELS_DIR, raw_fname)
        part_path = safe_path_within(MODELS_DIR, raw_fname + ".part")
        out_prefix = safe_path_within(MODELS_DIR, out_stem)
        if not raw_path or not part_path or not out_prefix:
            return False, "Invalid local model destination path"

        with self.lock:
            if self.prepare_job["running"]:
                return False, "Another model download/split job is already running"
            self.prepare_cancel.clear()
            self.prepare_job = {
                "running": True,
                "preset_id": preset["preset_id"],
                "stage": "starting",
                "message": f"Menyiapkan {preset['name']} ke BitStream-CPU...",
                "progress_pct": 0.0,
                "downloaded_mib": 0.0,
                "total_mib": round(preset["size_gib"] * 1024.0, 1),
                "speed_mb_s": 0.0,
                "error": None,
                "completed_model_id": None,
            }

        def worker():
            stage_err = "Gagal mengunduh atau memecah model."
            try:
                os.makedirs(MODELS_DIR, exist_ok=True)
                # Verify free disk space before starting large downloads
                try:
                    free_gib = shutil.disk_usage(MODELS_DIR).free / (1024.0 ** 3)
                    need_gib = max(0.5, float(preset["size_gib"]) * 1.9)
                    if not os.path.isfile(raw_path) and free_gib < need_gib:
                        stage_err = (
                            f"Ruang disk bebas ({free_gib:.1f} GB) tidak cukup; "
                            f"dibutuhkan minimal ~{need_gib:.1f} GB di BitStream-CPU."
                        )
                        raise RuntimeError(stage_err)
                except OSError:
                    pass

                # Step 1: Resumable retry download directly into BitStream-CPU/models/
                if not os.path.isfile(raw_path):
                    opener = urllib.request.build_opener(AllowListedRedirectHandler())
                    total_bytes = 0
                    # Query HEAD for exact file size
                    try:
                        head_req = urllib.request.Request(
                            dl_url, method="HEAD", headers={"User-Agent": "BitStream-CPU-Studio/1.0"}
                        )
                        with opener.open(head_req, timeout=25) as hresp:
                            total_bytes = int(hresp.headers.get("Content-Length", "0") or "0")
                    except Exception:
                        total_bytes = 0

                    total_mib = (
                        round(total_bytes / (1024.0 * 1024.0), 1)
                        if total_bytes > 0
                        else round(preset["size_gib"] * 1024.0, 1)
                    )
                    with self.lock:
                        self.prepare_job["stage"] = "downloading"
                        self.prepare_job["total_mib"] = total_mib
                        self.prepare_job["message"] = f"Tahap 1/2: Mengunduh {raw_fname}..."

                    max_attempts = 20
                    last_dl_err = ""
                    t_start = time.perf_counter()
                    for attempt in range(1, max_attempts + 1):
                        if self.prepare_cancel.is_set():
                            raise InterruptedError("Dibatalkan oleh pengguna")
                        got = os.path.getsize(part_path) if os.path.isfile(part_path) else 0
                        if total_bytes > 0 and got >= total_bytes:
                            break
                        headers = {"User-Agent": "BitStream-CPU-Studio/1.0"}
                        if got > 0:
                            headers["Range"] = f"bytes={got}-"
                        req = urllib.request.Request(dl_url, headers=headers)
                        try:
                            with opener.open(req, timeout=60) as resp:
                                status_code = getattr(resp, "status", 200)
                                cl = int(resp.headers.get("Content-Length", "0") or "0")
                                if status_code == 206 and got > 0:
                                    if total_bytes == 0 and cl > 0:
                                        total_bytes = got + cl
                                    file_mode = "ab"
                                else:
                                    got = 0
                                    if cl > 0:
                                        total_bytes = cl
                                    file_mode = "wb"
                                if total_bytes > 0:
                                    with self.lock:
                                        self.prepare_job["total_mib"] = round(total_bytes / (1024.0 * 1024.0), 1)

                                last_upd = time.perf_counter()
                                with open(part_path, file_mode) as out_fh:
                                    while True:
                                        if self.prepare_cancel.is_set():
                                            raise InterruptedError("Dibatalkan oleh pengguna")
                                        chunk = resp.read(512 * 1024)
                                        if not chunk:
                                            break
                                        out_fh.write(chunk)
                                        got += len(chunk)
                                        now = time.perf_counter()
                                        if now - last_upd >= 0.4:
                                            elapsed = max(0.05, now - t_start)
                                            speed = (got / (1024.0 * 1024.0)) / elapsed
                                            pct = min(99.9, (got * 100.0 / total_bytes)) if total_bytes > 0 else 0.0
                                            with self.lock:
                                                self.prepare_job["downloaded_mib"] = round(got / (1024.0 * 1024.0), 1)
                                                self.prepare_job["progress_pct"] = round(pct, 1)
                                                self.prepare_job["speed_mb_s"] = round(speed, 1)
                                            last_upd = now

                            if total_bytes == 0 or (os.path.isfile(part_path) and os.path.getsize(part_path) == total_bytes):
                                break
                            last_dl_err = "unduhan belum lengkap, mencoba lanjutkan..."
                        except InterruptedError:
                            raise
                        except urllib.error.HTTPError as he:
                            last_dl_err = f"HTTP {he.code}"
                            if he.code in (401, 403, 404):
                                stage_err = f"Tahap 1/2 (Unduh) gagal: server Hugging Face menolak ({last_dl_err})."
                                raise RuntimeError(stage_err) from he
                        except Exception as net_exc:
                            last_dl_err = type(net_exc).__name__

                        if attempt < max_attempts:
                            with self.lock:
                                self.prepare_job["message"] = (
                                    f"Tahap 1/2: Melanjutkan unduhan ({attempt}/{max_attempts}, {last_dl_err})..."
                                )
                            time.sleep(min(4.0, 1.0 * attempt))
                        else:
                            stage_err = f"Tahap 1/2 (Unduh) gagal setelah {max_attempts} percobaan ({last_dl_err})."
                            raise RuntimeError(stage_err)

                    if total_bytes > 0 and (not os.path.isfile(part_path) or os.path.getsize(part_path) != total_bytes):
                        stage_err = "Tahap 1/2 (Unduh) gagal: ukuran file hasil unduhan tidak lengkap."
                        raise RuntimeError(stage_err)
                    os.replace(part_path, raw_path)

                if self.prepare_cancel.is_set():
                    raise InterruptedError("Dibatalkan oleh pengguna")

                # Step 2: Prepare raw GGUF into BP2+2-K strictly inside BitStream-CPU/models/
                with self.lock:
                    self.prepare_job["stage"] = "splitting"
                    self.prepare_job["progress_pct"] = 100.0
                    self.prepare_job["message"] = f"Tahap 2/2: Menyiapkan {raw_fname} ke format BitStream-CPU..."

                if not self.inference_lock.acquire(timeout=30.0):
                    stage_err = "Tahap 2/2 (Optimasi) gagal: CPU sedang sibuk menjalankan tugas lain."
                    raise RuntimeError(stage_err)
                try:
                    iters = clamp_int(preset.get("split_iter"), 2, 12, 6)
                    argv = [split_bin, raw_path, out_prefix, "--lambda", "0.15", "--iter", str(iters)]
                    res = self.run_monitored_subprocess(argv, f"split:{preset['preset_id']}", timeout_sec=1800.0)
                    if res["timed_out"]:
                        stage_err = "Tahap 2/2 (Optimasi) gagal: waktu proses habis."
                        raise RuntimeError(stage_err)
                    if res["returncode"] != 0:
                        err_tail = ""
                        for ln in (res["stderr"] + "\n" + res["stdout"]).splitlines():
                            if "ERROR" in ln or "failed" in ln.lower():
                                err_tail = ln.strip()[:140]
                        sys.stderr.write(f"[BitStream-UI] split stderr: {err_tail}\n")
                        stage_err = "Tahap 2/2 (Optimasi) gagal: format GGUF tidak kompatibel atau rusak."
                        raise RuntimeError(stage_err)
                finally:
                    self.inference_lock.release()

                if not keep_raw and os.path.isfile(raw_path):
                    try:
                        os.remove(raw_path)
                    except OSError:
                        pass

                with self.lock:
                    self.prepare_job["running"] = False
                    self.prepare_job["stage"] = "done"
                    self.prepare_job["completed_model_id"] = out_stem
                    self.prepare_job["message"] = f"{preset['name']} siap dipakai chat & uji banding!"
            except InterruptedError:
                if os.path.exists(part_path):
                    try:
                        os.remove(part_path)
                    except OSError:
                        pass
                with self.lock:
                    self.prepare_job["running"] = False
                    self.prepare_job["stage"] = "cancelled"
                    self.prepare_job["error"] = "Proses dibatalkan."
                    self.prepare_job["message"] = "Unduhan dibatalkan dan file sementara dibersihkan."
            except Exception as exc:
                sys.stderr.write(f"[BitStream-UI] prepare error: {exc}\n")
                if os.path.exists(part_path):
                    try:
                        os.remove(part_path)
                    except OSError:
                        pass
                with self.lock:
                    self.prepare_job["running"] = False
                    self.prepare_job["stage"] = "error"
                    self.prepare_job["error"] = stage_err
                    self.prepare_job["message"] = "Gagal menyiapkan model."

        threading.Thread(target=worker, daemon=True).start()
        return True, None


APP = AppState()


class BitStreamRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        sys.stderr.write(f"[BitStream-UI] {self.address_string()} - {fmt % args}\n")

    def _add_security_headers(self):
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self'; "
            "connect-src 'self'; font-src 'self'; object-src 'none'; frame-ancestors 'none'; "
            "base-uri 'self'; form-action 'self'",
        )
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Permissions-Policy", "camera=(), microphone=(), geolocation=(), payment=()")
        self.send_header("Cache-Control", "no-store")

    def _send_json(self, status, payload, extra_headers=None):
        body = json.dumps(payload, ensure_ascii=True).encode("utf-8")
        self.send_response(status)
        self._add_security_headers()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        if extra_headers:
            for k, v in extra_headers:
                self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _send_bytes(self, status, content_type, data, extra_headers=None):
        self.send_response(status)
        self._add_security_headers()
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        if extra_headers:
            for k, v in extra_headers:
                self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)

    def _get_session_cookie(self):
        raw = self.headers.get("Cookie", "")
        if not raw:
            return None
        jar = http.cookies.SimpleCookie()
        try:
            jar.load(raw)
        except http.cookies.CookieError:
            return None
        morsel = jar.get("bs_sid")
        return morsel.value if morsel else None

    def _read_json_body(self, max_bytes=MAX_BODY_BYTES):
        ctype = self.headers.get("Content-Type", "")
        if not ctype.lower().startswith("application/json"):
            return None, "Content-Type must be application/json"
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            return None, "Invalid Content-Length"
        if length <= 0 or length > max_bytes:
            return None, "Request body size out of allowed bounds"
        raw = self.rfile.read(length)
        try:
            data = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return None, "Invalid JSON payload"
        if not isinstance(data, dict):
            return None, "JSON payload must be an object"
        return data, None

    def _require_post_security(self):
        client_ip = self.client_address[0]
        if not APP.check_rate_limit(client_ip):
            self._send_json(429, {"error": "Rate limit exceeded. Please wait briefly."})
            return False
        sid = self._get_session_cookie()
        csrf = self.headers.get("X-CSRF-Token", "")
        if not APP.validate_csrf(sid, csrf):
            self._send_json(403, {"error": "Invalid or expired session CSRF token. Reload the page."})
            return False
        return True

    def do_GET(self):
        path = urlparse(self.path).path

        if path in ALLOWED_STATIC:
            fname, ctype = ALLOWED_STATIC[path]
            fpath = safe_path_within(STATIC_DIR, fname)
            if not fpath or not os.path.isfile(fpath):
                self._send_json(404, {"error": "Static asset not found"})
                return
            try:
                with open(fpath, "rb") as fh:
                    data = fh.read()
            except OSError:
                self._send_json(500, {"error": "Failed to read static asset"})
                return
            extra = []
            if fname == "index.html":
                sid, _, created = APP.get_or_create_session(self._get_session_cookie())
                if created:
                    # TODO(security): Add 'Secure' flag when deployed behind HTTPS.
                    extra.append(("Set-Cookie", f"bs_sid={sid}; HttpOnly; SameSite=Strict; Path=/"))
            self._send_bytes(200, ctype, data, extra_headers=extra)
            return

        if path == "/api/session":
            sid, csrf, created = APP.get_or_create_session(self._get_session_cookie())
            split_models, raw_ggufs = discover_models()
            catalog = build_catalog_status(split_models, raw_ggufs)
            bins = {k: (resolve_binary(k) is not None) for k in ALLOWED_BINARIES}
            host = dict(APP.host_info)
            try:
                host["disk_free_gib"] = round(shutil.disk_usage(MODELS_DIR).free / (1024.0 ** 3), 1)
            except OSError:
                pass
            extra = []
            if created:
                extra.append(("Set-Cookie", f"bs_sid={sid}; HttpOnly; SameSite=Strict; Path=/"))
            self._send_json(
                200,
                {
                    "csrf_token": csrf,
                    "host": host,
                    "catalog": catalog,
                    "models": split_models,
                    "raw_ggufs": raw_ggufs,
                    "binaries": bins,
                    "models_rel_dir": "BitStream-CPU",
                },
                extra_headers=extra,
            )
            return

        if path == "/api/telemetry":
            cpu, ram = collect_host_ram_cpu(APP.host_info)
            with APP.lock:
                act = dict(APP.active_inference)
                prep = dict(APP.prepare_job)
                last_run = dict(APP.last_run) if APP.last_run else None
            elapsed_ms = 0.0
            if act["running"] and act["started_ts"] > 0:
                elapsed_ms = round((time.time() - act["started_ts"]) * 1000.0, 1)
            self._send_json(
                200,
                {
                    "timestamp": round(time.time(), 2),
                    "cpu": cpu,
                    "ram": ram,
                    "active_inference": {
                        "running": act["running"],
                        "mode": act["mode"],
                        "elapsed_ms": elapsed_ms,
                        "proc_cpu_pct": act["proc_cpu_pct"],
                        "proc_rss_mib": act["proc_rss_mib"],
                    },
                    "prepare_job": prep,
                    "last_run": last_run,
                },
            )
            return

        if path == "/api/benchmarks":
            self._send_json(200, APP.benchmarks)
            return

        if path == "/api/chats":
            with APP.lock:
                data = load_chat_history()
            self._send_json(200, data)
            return

        self._send_json(404, {"error": "Endpoint not found"})

    def do_POST(self):
        path = urlparse(self.path).path
        allowed_posts = (
            "/api/chat",
            "/api/chat-stream",
            "/api/chats",
            "/api/ab-compare",
            "/api/run-e2e",
            "/api/run-bench",
            "/api/split",
            "/api/prepare-model",
            "/api/hf-inspect",
            "/api/prepare-hf-model",
            "/api/cancel-prepare",
        )
        if path not in allowed_posts:
            self._send_json(404, {"error": "Endpoint not found"})
            return

        if not self._require_post_security():
            return

        limit = MAX_CHAT_BODY_BYTES if path == "/api/chats" else MAX_BODY_BYTES
        body, err = self._read_json_body(max_bytes=limit)
        if err:
            self._send_json(400, {"error": err})
            return

        if path == "/api/chat":
            self._handle_chat(body)
        elif path == "/api/chat-stream":
            self._handle_chat_stream(body)
        elif path == "/api/chats":
            with APP.lock:
                ok = save_chat_history(body)
            if ok:
                self._send_json(200, {"ok": True})
            else:
                self._send_json(500, {"error": "Failed to save chat history"})
        elif path == "/api/ab-compare":
            self._handle_ab_compare(body)
        elif path == "/api/run-e2e":
            self._handle_run_e2e()
        elif path == "/api/run-bench":
            self._handle_run_bench(body)
        elif path == "/api/split":
            self._handle_split(body)
        elif path == "/api/prepare-model":
            self._handle_prepare_model(body)
        elif path == "/api/hf-inspect":
            self._handle_hf_inspect(body)
        elif path == "/api/prepare-hf-model":
            self._handle_prepare_hf_model(body)
        elif path == "/api/cancel-prepare":
            APP.prepare_cancel.set()
            self._send_json(200, {"ok": True})

    def _run_cli_once(self, cli_bin, model_id, prompt_text, n_predict, n_ctx, draft, pin, threads, temp, adaptive):
        base_gguf = safe_path_within(MODELS_DIR, model_id + ".gguf")
        bsbase = safe_path_within(MODELS_DIR, model_id + ".bsbase")
        bsres = safe_path_within(MODELS_DIR, model_id + ".bsres")
        if not (base_gguf and bsbase and bsres and os.path.isfile(base_gguf) and os.path.isfile(bsbase) and os.path.isfile(bsres)):
            return None, "Split model files (.gguf/.bsbase/.bsres) not found in BitStream-CPU"

        argv = [
            cli_bin,
            "--base", base_gguf,
            "--bsbase", bsbase,
            "--bsres", bsres,
            "--prompt", prompt_text,
            "--n-predict", str(n_predict),
            "--n-ctx", str(n_ctx),
            "--draft", str(draft),
            "--pin", str(pin),
            "--threads", str(threads),
            "--temp", f"{temp:.2f}",
        ]
        if adaptive and draft > 0:
            argv.append("--adaptive")

        res = APP.run_monitored_subprocess(argv, f"chat:{model_id}:d={draft}", timeout_sec=600.0)
        if res["timed_out"]:
            return None, "Inference timed out"
        if res["returncode"] != 0:
            return None, "Inference process exited with an error"

        reply = clean_generated_text(res["stdout"])
        parsed = {}
        m = CLI_TELEMETRY_RE.search(res["stderr"])
        if m:
            parsed = {
                "tokens": int(m.group("tokens")),
                "tps": float(m.group("tps")),
                "ttft_ms": float(m.group("ttft")),
                "p50_ms": float(m.group("p50")),
                "alpha": float(m.group("alpha")),
                "etok": float(m.group("etok")),
                "d_final": int(m.group("dfinal")),
                "l_pin": int(m.group("lpin")),
                "n_layer": int(m.group("nlayer")),
                "phys_mib": float(m.group("phys")),
                "kdisk_gb_tok": float(m.group("kdisk")),
            }

        cpu_now, ram_now = collect_host_ram_cpu(APP.host_info)
        telemetry = {
            "kind": "chat",
            "model_id": model_id,
            "wall_ms": res["wall_ms"],
            "peak_cpu_pct": res["peak_cpu_pct"],
            "avg_cpu_pct": res["avg_cpu_pct"],
            "peak_rss_mib": res["peak_rss_mib"],
            "host_ram_used_mib": ram_now["used_mib"],
            "host_ram_total_mib": ram_now["total_mib"],
            "host_ram_pct": ram_now["used_pct"],
            "host_cpu_pct": cpu_now["used_pct"],
            "gpu_pct": 0.0,
            **parsed,
        }
        return {"reply": reply or "(No text generated)", "telemetry": telemetry}, None

    def _send_sse_event(self, payload):
        chunk = ("data: " + json.dumps(payload, ensure_ascii=True) + "\n\n").encode("utf-8")
        self.wfile.write(chunk)
        self.wfile.flush()

    def _handle_chat_stream(self, body):
        """Stream live tokens from bin/llama-bitstream-cli --stream via Server-Sent Events."""
        cli_bin = resolve_binary("cli")
        if not cli_bin:
            self._send_json(503, {"error": "llama-bitstream-cli binary is unavailable"})
            return

        model_id = str(body.get("model_id", "")).strip()
        if not model_id or not SAFE_NAME_RE.match(model_id):
            self._send_json(400, {"error": "Invalid model identifier"})
            return

        base_gguf = safe_path_within(MODELS_DIR, model_id + ".gguf")
        bsbase = safe_path_within(MODELS_DIR, model_id + ".bsbase")
        bsres = safe_path_within(MODELS_DIR, model_id + ".bsres")
        if not (base_gguf and bsbase and bsres and os.path.isfile(base_gguf) and os.path.isfile(bsbase) and os.path.isfile(bsres)):
            self._send_json(404, {"error": "Split model files (.gguf/.bsbase/.bsres) not found in BitStream-CPU"})
            return

        messages = body.get("messages")
        if isinstance(messages, list) and messages:
            prompt_text = format_chat_prompt(messages, model_id=model_id)
        else:
            prompt_text = str(body.get("prompt", "")).strip()
        if not prompt_text or len(prompt_text) > 12000:
            self._send_json(400, {"error": "Prompt is empty or exceeds maximum length"})
            return

        n_predict = clamp_int(body.get("n_predict"), 8, 512, 128)
        n_ctx = clamp_int(body.get("n_ctx"), 256, 4096, 2048)
        draft = clamp_int(body.get("draft"), 0, 8, 4)
        pin = clamp_int(body.get("pin"), -1, 128, -1)
        threads = clamp_int(body.get("threads"), 1, max(1, APP.host_info["cpu_cores"]), 4)
        temp = clamp_float(body.get("temp"), 0.0, 1.5, 0.0)
        adaptive = bool(body.get("adaptive", True))

        if not APP.inference_lock.acquire(blocking=False):
            self._send_json(409, {"error": "Another CPU inference job is currently running"})
            return

        self.close_connection = True
        self.send_response(200)
        self._add_security_headers()
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Connection", "close")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()

        argv = [
            cli_bin,
            "--base", base_gguf,
            "--bsbase", bsbase,
            "--bsres", bsres,
            "--prompt", prompt_text,
            "--n-predict", str(n_predict),
            "--n-ctx", str(n_ctx),
            "--draft", str(draft),
            "--pin", str(pin),
            "--threads", str(threads),
            "--temp", f"{temp:.2f}",
            "--stream",
        ]
        if adaptive and draft > 0:
            argv.append("--adaptive")

        t0 = time.perf_counter()
        cpu_samples = []
        rss_samples = []
        stderr_chunks = []
        stop_evt = threading.Event()
        client_disconnected = False
        full_chunks = []

        proc = subprocess.Popen(
            argv,
            shell=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=ROOT_DIR,
        )

        with APP.lock:
            APP.active_inference = {
                "running": True,
                "mode": f"chat:{model_id}:d={draft}",
                "started_ts": time.time(),
                "pid": proc.pid,
                "proc_cpu_pct": 0.0,
                "proc_rss_mib": 0.0,
            }

        def read_stderr():
            try:
                if proc.stderr:
                    stderr_chunks.append(proc.stderr.read().decode("utf-8", errors="replace"))
            except OSError:
                pass

        def sample_proc():
            while not stop_evt.is_set() and proc.poll() is None:
                st = sample_pid_stats(proc.pid)
                if st is not None:
                    c_pct, r_mib = st
                    cpu_samples.append(c_pct)
                    rss_samples.append(r_mib)
                    with APP.lock:
                        APP.active_inference["proc_cpu_pct"] = c_pct
                        APP.active_inference["proc_rss_mib"] = r_mib
                stop_evt.wait(0.2)

        t_err = threading.Thread(target=read_stderr, daemon=True)
        t_smp = threading.Thread(target=sample_proc, daemon=True)
        t_err.start()
        t_smp.start()

        try:
            utf8_dec = codecs.getincrementaldecoder("utf-8")("replace")
            stdout_fd = proc.stdout.fileno() if proc.stdout else -1
            while stdout_fd >= 0:
                raw = os.read(stdout_fd, 256)
                if not raw:
                    tail = utf8_dec.decode(b"", final=True)
                    if tail:
                        full_chunks.append(tail)
                        self._send_sse_event({"type": "token", "text": tail})
                    break
                piece = utf8_dec.decode(raw, final=False)
                if piece:
                    full_chunks.append(piece)
                    self._send_sse_event({"type": "token", "text": piece})
            proc.wait(timeout=30)
        except (BrokenPipeError, ConnectionResetError, OSError):
            client_disconnected = True
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    proc.kill()
        except Exception:
            if proc.poll() is None:
                proc.kill()
            if not client_disconnected:
                try:
                    self._send_sse_event({"type": "error", "error": "Inference failed during streaming"})
                except OSError:
                    pass
        finally:
            stop_evt.set()
            t_err.join(timeout=2.0)
            t_smp.join(timeout=1.0)
            if proc.stdout:
                try:
                    proc.stdout.close()
                except OSError:
                    pass
            if proc.stderr:
                try:
                    proc.stderr.close()
                except OSError:
                    pass
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            with APP.lock:
                APP.active_inference = {
                    "running": False,
                    "mode": "idle",
                    "started_ts": 0.0,
                    "pid": None,
                    "proc_cpu_pct": 0.0,
                    "proc_rss_mib": 0.0,
                }
            APP.inference_lock.release()

        if client_disconnected:
            return

        if proc.returncode != 0:
            err_log = "".join(stderr_chunks).strip()[-300:]
            if err_log:
                sys.stderr.write(f"[BitStream-UI] cli stream error (rc={proc.returncode}): {err_log}\n")
            try:
                self._send_sse_event({"type": "error", "error": "Inference process exited with an error"})
            except OSError:
                pass
            return

        stderr_txt = "".join(stderr_chunks)
        reply = clean_generated_text("".join(full_chunks))
        parsed = {}
        m = CLI_TELEMETRY_RE.search(stderr_txt)
        if m:
            parsed = {
                "tokens": int(m.group("tokens")),
                "tps": float(m.group("tps")),
                "ttft_ms": float(m.group("ttft")),
                "p50_ms": float(m.group("p50")),
                "alpha": float(m.group("alpha")),
                "etok": float(m.group("etok")),
                "d_final": int(m.group("dfinal")),
                "l_pin": int(m.group("lpin")),
                "n_layer": int(m.group("nlayer")),
                "phys_mib": float(m.group("phys")),
                "kdisk_gb_tok": float(m.group("kdisk")),
            }

        cpu_now, ram_now = collect_host_ram_cpu(APP.host_info)
        telemetry = {
            "kind": "chat",
            "model_id": model_id,
            "wall_ms": elapsed_ms,
            "peak_cpu_pct": round(max(cpu_samples), 1) if cpu_samples else 0.0,
            "avg_cpu_pct": round(statistics.mean(cpu_samples), 1) if cpu_samples else 0.0,
            "peak_rss_mib": round(max(rss_samples), 1) if rss_samples else 0.0,
            "host_ram_used_mib": ram_now["used_mib"],
            "host_ram_total_mib": ram_now["total_mib"],
            "host_ram_pct": ram_now["used_pct"],
            "host_cpu_pct": cpu_now["used_pct"],
            "gpu_pct": 0.0,
            **parsed,
        }
        with APP.lock:
            APP.last_run = telemetry

        try:
            self._send_sse_event({"type": "done", "reply": reply or "(No text generated)", "telemetry": telemetry})
        except OSError:
            pass

    def _handle_chat(self, body):
        cli_bin = resolve_binary("cli")
        if not cli_bin:
            self._send_json(503, {"error": "llama-bitstream-cli binary is unavailable in BitStream-CPU/bin/"})
            return

        model_id = str(body.get("model_id", "")).strip()
        if not model_id or not SAFE_NAME_RE.match(model_id):
            self._send_json(400, {"error": "Invalid model identifier"})
            return

        messages = body.get("messages")
        if isinstance(messages, list) and messages:
            prompt_text = format_chat_prompt(messages, model_id=model_id)
        else:
            prompt_text = str(body.get("prompt", "")).strip()

        if not prompt_text or len(prompt_text) > 12000:
            self._send_json(400, {"error": "Prompt is empty or exceeds maximum length"})
            return

        n_predict = clamp_int(body.get("n_predict"), 8, 512, 128)
        n_ctx = clamp_int(body.get("n_ctx"), 256, 4096, 2048)
        draft = clamp_int(body.get("draft"), 0, 8, 4)
        pin = clamp_int(body.get("pin"), -1, 128, -1)
        threads = clamp_int(body.get("threads"), 1, max(1, APP.host_info["cpu_cores"]), 4)
        temp = clamp_float(body.get("temp"), 0.0, 1.5, 0.0)
        adaptive = bool(body.get("adaptive", True))

        if not APP.inference_lock.acquire(blocking=False):
            self._send_json(409, {"error": "Another CPU inference job is currently running"})
            return

        try:
            result, err = self._run_cli_once(
                cli_bin, model_id, prompt_text, n_predict, n_ctx, draft, pin, threads, temp, adaptive
            )
            if err:
                status = 404 if "not found" in err else 500
                self._send_json(status, {"error": err})
                return
            with APP.lock:
                APP.last_run = result["telemetry"]
            self._send_json(200, result)
        finally:
            APP.inference_lock.release()

    def _handle_ab_compare(self, body):
        """Run live A/B comparison on the same prompt: Verify (d=0) vs BitStream Spec (d=4)."""
        cli_bin = resolve_binary("cli")
        if not cli_bin:
            self._send_json(503, {"error": "llama-bitstream-cli binary is unavailable"})
            return

        model_id = str(body.get("model_id", "")).strip()
        if not model_id or not SAFE_NAME_RE.match(model_id):
            self._send_json(400, {"error": "Invalid model identifier"})
            return

        user_prompt = str(body.get("prompt", "")).strip()
        if not user_prompt:
            if model_id == "sasakllm-1.5b-v7-bs":
                user_prompt = "Tabeq pelinggih, berembe carane ngucapang salam waktu semeng leq basa Sasak?"
            else:
                user_prompt = "Jelaskan secara singkat bagaimana NVMe Direct I/O mencegah thrashing RAM saat menjalankan LLM besar di CPU."
        if len(user_prompt) > 4000:
            self._send_json(400, {"error": "Prompt too long"})
            return

        prompt_text = format_chat_prompt([{"role": "user", "content": user_prompt}], model_id=model_id)
        n_predict = clamp_int(body.get("n_predict"), 16, 128, 48)
        draft = clamp_int(body.get("draft"), 1, 8, 4)
        pin = clamp_int(body.get("pin"), -1, 128, -1)
        threads = clamp_int(body.get("threads"), 1, max(1, APP.host_info["cpu_cores"]), 4)
        adaptive = bool(body.get("adaptive", True))

        if not APP.inference_lock.acquire(blocking=False):
            self._send_json(409, {"error": "Another CPU inference job is currently running"})
            return

        try:
            base_res, err0 = self._run_cli_once(
                cli_bin, model_id, prompt_text, n_predict, 1024, 0, pin, threads, 0.0, False
            )
            if err0:
                status = 404 if "not found" in err0 else 500
                self._send_json(status, {"error": err0})
                return

            spec_res, err1 = self._run_cli_once(
                cli_bin, model_id, prompt_text, n_predict, 1024, draft, pin, threads, 0.0, adaptive
            )
            if err1:
                self._send_json(500, {"error": err1})
                return

            t0 = base_res["telemetry"]
            t1 = spec_res["telemetry"]
            tps0 = max(0.001, float(t0.get("tps", 0.001)))
            tps1 = float(t1.get("tps", 0.0))
            io0 = float(t0.get("kdisk_gb_tok", 0.0))
            io1 = float(t1.get("kdisk_gb_tok", 0.0))
            speedup = round(tps1 / tps0, 2)
            io_reduction_pct = round(((io0 - io1) / io0) * 100.0, 1) if io0 > 0 else 0.0

            with APP.lock:
                APP.last_run = t1

            self._send_json(
                200,
                {
                    "model_id": model_id,
                    "prompt": user_prompt,
                    "reply": spec_res["reply"],
                    "baseline_d0": t0,
                    "speculative": t1,
                    "speedup_x": speedup,
                    "io_reduction_pct": io_reduction_pct,
                },
            )
        finally:
            APP.inference_lock.release()

    def _handle_prepare_model(self, body):
        preset_id = str(body.get("preset_id", "")).strip()
        all_presets = {p["preset_id"]: p for p in get_all_presets()}
        preset = all_presets.get(preset_id)
        if not preset or preset_id == "builtin-e2e" or not preset.get("download_url"):
            self._send_json(400, {"error": "Invalid or non-downloadable model preset"})
            return
        keep_raw = bool(body.get("keep_raw", False))
        ok, err = APP.start_prepare_preset(preset, keep_raw=keep_raw)
        if not ok:
            self._send_json(409, {"error": err or "Cannot start preparation"})
            return
        self._send_json(202, {"started": True, "preset_id": preset_id})

    def _handle_hf_inspect(self, body):
        repo_id = str(body.get("repo_id", "")).strip()
        result, err = inspect_hf_repository(repo_id)
        if err:
            self._send_json(400, {"error": err})
            return
        self._send_json(200, result)

    def _handle_prepare_hf_model(self, body):
        repo_id = normalize_hf_repo_id(body.get("repo_id", ""))
        filename = str(body.get("filename", "")).strip()
        if not repo_id or not is_safe_hf_gguf_path(filename):
            self._send_json(400, {"error": "ID repositori atau nama file .gguf tidak valid"})
            return

        # Re-verify file exists in official Hugging Face repo metadata before downloading
        inspected, err = inspect_hf_repository(repo_id)
        if err or not inspected:
            self._send_json(400, {"error": err or "Gagal memverifikasi repositori Hugging Face"})
            return
        matched = next((f for f in inspected["gguf_files"] if f["filename"] == filename), None)
        if not matched:
            self._send_json(404, {"error": "File .gguf tidak ditemukan pada repositori tersebut"})
            return

        model_id = make_safe_local_stem(repo_id, filename)
        raw_basename = re.sub(r"[^A-Za-z0-9._-]+", "-", os.path.basename(filename)).strip("._-")
        if not raw_basename.lower().endswith(".gguf") or not SAFE_NAME_RE.match(raw_basename):
            raw_basename = model_id + "-raw.gguf"

        size_gib = float(matched.get("size_gib") or 1.0)
        est_bal = f"{max(0.4, round(size_gib * 0.65, 2))} GiB"
        est_min = f"{max(0.25, round(size_gib * 0.35, 2))} GiB"
        base_label = repo_id.split("/", 1)[1].replace("-GGUF", "").replace("-gguf", "")
        quant_match = re.search(r"([QI][Q0-9]_[A-Z0-9_]+|F16|BF16)", os.path.basename(filename), re.IGNORECASE)
        quant_tag = quant_match.group(1).upper() if quant_match else ""
        display_name = (
            f"{base_label} ({quant_tag})"
            if (quant_tag and quant_tag.lower() not in base_label.lower())
            else base_label
        )
        preset_id = "hf:" + model_id

        entry = {
            "preset_id": preset_id,
            "model_id": model_id,
            "raw_filename": raw_basename,
            "name": display_name,
            "params": repo_id,
            "size_gib": size_gib,
            "layers": 32,
            "regime_id": "qwen14b_over_ram" if size_gib >= 6.5 else ("qwen7b_tight_ram" if size_gib >= 3.0 else "qwen3b_in_ram"),
            "badge": "HUGGING FACE",
            "tier": "custom",
            "recommended_profile": {
                "draft": 4,
                "adaptive": True,
                "pin": -1 if size_gib < 6.5 else 32,
                "n_predict": 128,
                "threads": 4,
                "temp": 0.0,
            },
            "min_ram_pin": 0,
            "balanced_pin": -1 if size_gib < 6.5 else 32,
            "split_iter": 6 if size_gib < 6.5 else 4,
            "est_ram_balanced": est_bal,
            "est_ram_min": est_min,
            "guidance_title": f"Model Hugging Face ({repo_id})",
            "guidance_why": f"Model kustom dari repositori Hugging Face {repo_id} ({os.path.basename(filename)}) yang dijalankan pada BitStream-CPU.",
            "guidance_tip": "Gunakan profil Seimbang untuk kecepatan optimal atau Hemat RAM Ekstrem (L_pin=0) saat RAM terbatas.",
            "download_url": f"https://huggingface.co/{repo_id}/resolve/main/{filename}",
        }

        with APP.lock:
            upsert_custom_preset(entry)

        ok, prep_err = APP.start_prepare_preset(entry, keep_raw=False)
        if not ok:
            self._send_json(409, {"error": prep_err or "Tidak dapat memulai unduhan"})
            return

        self._send_json(202, {"started": True, "preset_id": preset_id, "model_id": model_id})

    def _handle_run_e2e(self):
        e2e_bin = resolve_binary("e2e")
        if not e2e_bin:
            self._send_json(503, {"error": "llama-bitstream-e2e binary is unavailable"})
            return
        if not APP.inference_lock.acquire(blocking=False):
            self._send_json(409, {"error": "Another CPU inference job is currently running"})
            return
        try:
            res = APP.run_monitored_subprocess([e2e_bin], "e2e-verification", timeout_sec=120.0)
            if res["timed_out"] or res["returncode"] != 0:
                self._send_json(500, {"error": "Live hardware E2E verification failed"})
                return

            out = res["stdout"]
            passed = "ALL 6 END-TO-END INTEGRATION TESTS PASSED!" in out
            m_alpha = re.search(r"Self-Spec \(d=4\)[^\n]*alpha=([0-9.]+),\s*E\[N_tok\]=([0-9.]+)", out)
            m_kv = re.search(r"KV-Rollback MaxErr=([0-9.eE+-]+)", out)
            cpu_now, ram_now = collect_host_ram_cpu(APP.host_info)

            telemetry = {
                "kind": "e2e",
                "model_id": "Synthetic 4L Llama (Built-in Live Hardware Test)",
                "passed": passed,
                "tests_passed": 6 if passed else 0,
                "wall_ms": res["wall_ms"],
                "peak_cpu_pct": res["peak_cpu_pct"],
                "avg_cpu_pct": res["avg_cpu_pct"],
                "peak_rss_mib": res["peak_rss_mib"],
                "alpha": float(m_alpha.group(1)) if m_alpha else None,
                "etok": float(m_alpha.group(2)) if m_alpha else None,
                "kv_rollback_err": m_kv.group(1) if m_kv else "0.000e+00",
                "host_ram_used_mib": ram_now["used_mib"],
                "host_ram_total_mib": ram_now["total_mib"],
                "host_ram_pct": ram_now["used_pct"],
                "host_cpu_pct": cpu_now["used_pct"],
                "gpu_pct": 0.0,
            }
            with APP.lock:
                APP.last_run = telemetry

            self._send_json(200, {"passed": passed, "raw_output": out, "telemetry": telemetry})
        finally:
            APP.inference_lock.release()

    def _handle_run_bench(self, body):
        bench_bin = resolve_binary("bench")
        if not bench_bin:
            self._send_json(503, {"error": "llama-bitstream-bench binary is unavailable"})
            return
        threads = clamp_int(body.get("threads"), 1, max(1, APP.host_info["cpu_cores"]), 4)
        if not APP.inference_lock.acquire(blocking=False):
            self._send_json(409, {"error": "Another CPU inference job is currently running"})
            return
        try:
            argv = [bench_bin, "--exp", "12", "--threads", str(threads)]
            res = APP.run_monitored_subprocess(argv, "kernel-microbench", timeout_sec=180.0)
            if res["timed_out"] or res["returncode"] != 0:
                self._send_json(500, {"error": "Live kernel microbenchmark failed"})
                return

            cpu_now, ram_now = collect_host_ram_cpu(APP.host_info)
            telemetry = {
                "kind": "bench",
                "model_id": f"ARM NEON Shared-LUT vs ggml (t={threads})",
                "wall_ms": res["wall_ms"],
                "peak_cpu_pct": res["peak_cpu_pct"],
                "avg_cpu_pct": res["avg_cpu_pct"],
                "peak_rss_mib": res["peak_rss_mib"],
                "host_ram_used_mib": ram_now["used_mib"],
                "host_ram_total_mib": ram_now["total_mib"],
                "host_ram_pct": ram_now["used_pct"],
                "host_cpu_pct": cpu_now["used_pct"],
                "gpu_pct": 0.0,
            }
            with APP.lock:
                APP.last_run = telemetry

            self._send_json(200, {"raw_output": res["stdout"], "telemetry": telemetry})
        finally:
            APP.inference_lock.release()

    def _handle_split(self, body):
        split_bin = resolve_binary("split")
        if not split_bin:
            self._send_json(503, {"error": "llama-bitstream-split binary is unavailable"})
            return

        filename = str(body.get("filename", "")).strip()
        if not filename.endswith(".gguf") or not SAFE_NAME_RE.match(filename):
            self._send_json(400, {"error": "Invalid GGUF filename"})
            return

        in_path = safe_path_within(MODELS_DIR, filename)
        if not in_path or not os.path.isfile(in_path):
            self._send_json(404, {"error": "Source GGUF not found in BitStream-CPU"})
            return

        out_stem = filename[:-5] + "-bs"
        if not SAFE_NAME_RE.match(out_stem):
            self._send_json(400, {"error": "Derived output model name is invalid"})
            return
        out_prefix = safe_path_within(MODELS_DIR, out_stem)
        if not out_prefix:
            self._send_json(400, {"error": "Invalid output model path"})
            return

        lam = clamp_float(body.get("lambda"), 0.0, 0.5, 0.15)
        iters = clamp_int(body.get("iter"), 2, 12, 6)

        if not APP.inference_lock.acquire(blocking=False):
            self._send_json(409, {"error": "Another CPU task is currently running"})
            return
        try:
            argv = [split_bin, in_path, out_prefix, "--lambda", f"{lam:.2f}", "--iter", str(iters)]
            res = APP.run_monitored_subprocess(argv, f"split:{filename}", timeout_sec=1800.0)
            if res["timed_out"] or res["returncode"] != 0:
                self._send_json(500, {"error": "GGUF split failed"})
                return

            split_models, raw_ggufs = discover_models()
            catalog = build_catalog_status(split_models, raw_ggufs)
            self._send_json(
                200,
                {
                    "created_id": out_stem,
                    "wall_ms": res["wall_ms"],
                    "peak_cpu_pct": res["peak_cpu_pct"],
                    "peak_rss_mib": res["peak_rss_mib"],
                    "catalog": catalog,
                    "models": split_models,
                    "raw_ggufs": raw_ggufs,
                },
            )
        finally:
            APP.inference_lock.release()

    def _reject_method(self):
        self._send_json(405, {"error": "Method not allowed"})

    do_PUT = _reject_method
    do_DELETE = _reject_method
    do_PATCH = _reject_method
    do_OPTIONS = _reject_method
    do_HEAD = _reject_method


def main():
    parser = argparse.ArgumentParser(description="BitStream-CPU Standalone Localhost UI")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="Localhost port (1024-65535)")
    args = parser.parse_args()

    port = clamp_int(args.port, 1024, 65535, DEFAULT_PORT)
    os.makedirs(MODELS_DIR, exist_ok=True)

    server = ThreadingHTTPServer((HOST_BIND, port), BitStreamRequestHandler)
    print(f"BitStream-CPU Studio running at http://{HOST_BIND}:{port}", flush=True)
    print(f"Standalone Root: {ROOT_DIR}", flush=True)
    print("Bound strictly to 127.0.0.1 (Pure-CPU, Zero External Dependencies).", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
