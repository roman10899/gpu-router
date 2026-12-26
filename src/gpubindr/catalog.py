"""Verified catalog of uncensored/abliterated GGUF models for Kaggle 2xT4 and Colab Free 1xT4."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Tier = Literal["kaggle", "colab", "openrouter"]


@dataclass(frozen=True)
class ModelProfile:
    key: str
    tier: Tier
    alias: str
    repo: str
    filename: str
    vram_gb: float
    default_ctx: int
    arch: str
    notes: str
    extra_files: tuple[str, ...] = ()
    extra_llama_args: tuple[str, ...] = ()
    ram_table_gb: float = 0.0
    est_tps: str = ""
    recommended: bool = False


MODELS: dict[str, ModelProfile] = {
    # --- Kaggle 2x Tesla T4 (28.92 GiB usable VRAM, ~30 GiB RAM) ---
    "qwen4-35b": ModelProfile(
        key="qwen4-35b",
        tier="kaggle",
        alias="qwen4-35b-a3b-heretic",
        repo="OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v3-GGUF",
        filename="Qwen4-35B-A3B-Uncensored-Heretic-v3-UD-IQ4_XS-00001-of-00002.gguf",
        extra_files=("Qwen4-35B-A3B-Uncensored-Heretic-v3-UD-IQ4_XS-00002-of-00002.gguf",),
        extra_llama_args=("--load-mode", "mmap", "--lazy-mode", "auto", "-ot", "per_layer_token_embd=CPU"),
        vram_gb=19.11,
        ram_table_gb=10.73,
        default_ctx=65536,
        arch="MoE 35B / 3B active",
        est_tps="38–47*",
        notes="Live-verified on Kaggle 2xT4 (41–47 tok/s, thinking enabled, tools OK, n-gram table in RAM)",
        recommended=True,
    ),
    "swift-qwen4-35b-iq3": ModelProfile(
        key="swift-qwen4-35b-iq3",
        tier="kaggle",
        alias="swift-qwen4-35b-a3b-heretic-iq3s",
        repo="CreeJee/Swift-Qwen4-35B-A3B-Heretic-Multilingual-Fix-GGUF",
        filename="GSQ-RCO-IQ3_S/Swift-Qwen4-35B-A3B-Heretic-GSQ-RCO-IQ3_S-Multilingual-Fix-00001-of-00002.gguf",
        extra_files=("GSQ-RCO-IQ3_S/Swift-Qwen4-35B-A3B-Heretic-GSQ-RCO-IQ3_S-Multilingual-Fix-00002-of-00002.gguf",),
        extra_llama_args=("--load-mode", "mmap", "--lazy-mode", "auto", "-ot", "per_layer_token_embd=CPU"),
        vram_gb=16.02,
        ram_table_gb=10.73,
        default_ctx=65536,
        arch="MoE 35B / 3B active (IQ3_S)",
        est_tps="40–55",
        notes="Heretic v3 + Multilingual-Fix LoRA, lighter shard 1 with extra VRAM headroom",
    ),
    "qwen4-35b-hq": ModelProfile(
        key="qwen4-35b-hq",
        tier="kaggle",
        alias="qwen4-35b-a3b-heretic-hq",
        repo="OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v3-GGUF",
        filename="Qwen4-35B-A3B-Uncensored-Heretic-v3-UD-Q4_K_XL-00001-of-00002.gguf",
        extra_files=("Qwen4-35B-A3B-Uncensored-Heretic-v3-UD-Q4_K_XL-00002-of-00002.gguf",),
        extra_llama_args=("--load-mode", "mmap", "--lazy-mode", "auto", "-ot", "per_layer_token_embd=CPU"),
        vram_gb=23.02,
        ram_table_gb=10.73,
        default_ctx=32768,
        arch="MoE 35B / 3B active",
        est_tps="40–65",
        notes="Max quality Qwen4-35B-A3B Heretic v3 (tighter ctx headroom on 2xT4)",
    ),
    "qwen3-coder-30b": ModelProfile(
        key="qwen3-coder-30b",
        tier="kaggle",
        alias="qwen3-coder-30b-a3b-uncensored",
        repo="mradermacher/Huihui-Qwen3-Coder-30B-A3B-Instruct-abliterated-GGUF",
        filename="Huihui-Qwen3-Coder-30B-A3B-Instruct-abliterated.Q4_K_M.gguf",
        vram_gb=17.28,
        default_ctx=98304,
        arch="MoE 30B / 3B active",
        est_tps="68–81*",
        notes="Live-verified on Kaggle 2xT4 (68–81 tok/s, 0.3–0.6s TTFT, tools OK, single file)",
        recommended=True,
    ),
    "qwen38-27b": ModelProfile(
        key="qwen38-27b",
        tier="kaggle",
        alias="qwen3.8-27b-rvn-heretic",
        repo="0bserverx/Qwen3.8-27B-Heretic-Abliterated-Uncensored-GGUF",
        filename="RVN-Q4_K_M-multilingual.gguf",
        vram_gb=15.41,
        default_ctx=65536,
        arch="Dense 27B",
        est_tps="12–16",
        notes="Best multilingual + verified tool-calling gate (KL≈0.0085), large ctx",
    ),
    "gemma4-26b": ModelProfile(
        key="gemma4-26b",
        tier="kaggle",
        alias="gemma4-26b-a4b-abliterated",
        repo="groxaxo/Huihui-gemma-4-26B-A4B-it-abliterated-GGUF",
        filename="gemma-4-26B-A4B-it-UD-Q4_K_M.gguf",
        vram_gb=15.71,
        default_ctx=65536,
        arch="MoE 26B / 4B active",
        est_tps="35–55",
        notes="Fast MoE with great natural prose and scripting style",
    ),
    # --- Colab Free 1x Tesla T4 (14.5 GiB usable VRAM, ~12.7 GiB RAM) ---
    "qwen3-coder-30b-iq3": ModelProfile(
        key="qwen3-coder-30b-iq3",
        tier="colab",
        alias="qwen3-coder-30b-a3b-iq3",
        repo="mradermacher/Huihui-Qwen3-Coder-30B-A3B-Instruct-abliterated-i1-GGUF",
        filename="Huihui-Qwen3-Coder-30B-A3B-Instruct-abliterated.i1-IQ3_XXS.gguf",
        vram_gb=11.04,
        default_ctx=24576,
        arch="MoE 30B / 3B (IQ3_XXS)",
        est_tps="40–60",
        notes="Fastest MoE coder for Colab 1xT4 (matches Kaggle architecture)",
        recommended=True,
    ),
    "qwen38-27b-iq3": ModelProfile(
        key="qwen38-27b-iq3",
        tier="colab",
        alias="qwen3.8-27b-rvn-iq3",
        repo="0bserverx/Qwen3.8-27B-Heretic-Abliterated-Uncensored-GGUF",
        filename="RVN-IQ3_XXS-multilingual.gguf",
        vram_gb=10.42,
        default_ctx=16384,
        arch="Dense 27B (IQ3_XXS)",
        est_tps="18–23",
        notes="Smartest fit for Colab Free T4, verified multilingual + tool-calling",
        recommended=True,
    ),
    "qwen3-14b": ModelProfile(
        key="qwen3-14b",
        tier="colab",
        alias="qwen3-14b-abliterated",
        repo="bartowski/huihui-ai_Qwen3-14B-abliterated-GGUF",
        filename="huihui-ai_Qwen3-14B-abliterated-Q4_K_M.gguf",
        vram_gb=8.38,
        default_ctx=32768,
        arch="Dense 14B (Q4_K_M)",
        est_tps="22–30",
        notes="Most reliable Q4 for JSON tool calls with zero 2-3 bit quirks",
    ),
    "deepseek-9b": ModelProfile(
        key="deepseek-9b",
        tier="colab",
        alias="deepseek-v4-pro-qwen3.5-9b-heretic",
        repo="mradermacher/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic-GGUF",
        filename="DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic.Q6_K.gguf",
        vram_gb=7.04,
        default_ctx=32768,
        arch="Dense 9B (Q6_K)",
        est_tps="32–48",
        notes="Very fast, strong multilingual reasoning and function-calling",
    ),
    "qwen36-35b-iq2": ModelProfile(
        key="qwen36-35b-iq2",
        tier="colab",
        alias="qwen3.6-35b-a3b-iq2",
        repo="mradermacher/Huihui-Qwen3.6-35B-A3B-abliterated-i1-GGUF",
        filename="Huihui-Qwen3.6-35B-A3B-abliterated.i1-IQ2_M.gguf",
        vram_gb=10.86,
        default_ctx=16384,
        arch="MoE 35B / 3B active (IQ2_M)",
        est_tps="45–65",
        notes="Fastest MoE on 1xT4 (minor quirks possible from IQ2_M)",
    ),
}

DEFAULT_MODEL_FOR_TIER: dict[str, str] = {
    "kaggle": "qwen3-coder-30b",
    "colab": "qwen38-27b-iq3",
}


def get_model(key: str) -> ModelProfile:
    if key not in MODELS:
        valid = ", ".join(MODELS.keys())
        raise KeyError(f"Unknown model '{key}'. Available: {valid}")
    return MODELS[key]


def models_for_tier(tier: Tier) -> list[ModelProfile]:
    return [m for m in MODELS.values() if m.tier == tier]
