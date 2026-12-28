"""A benchmark run config: the four sections of a YAML file in benchmarks/configs/."""

from typing import Annotated, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Discriminator,
    Field,
    NonNegativeInt,
    PositiveInt,
    Tag,
    field_validator,
    model_validator,
)


class _Section(BaseModel):
    # strict: no coercion, so "300" is not an int and a YAML boolean (NO, ON) is not a str or an int.
    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")


class _ServerCommon(_Section):
    model: str
    tool_call_parser: str
    reasoning_parser: str | None
    serve_script: str
    ready_timeout_s: PositiveInt

    def _common_env(self) -> dict[str, str]:
        return {
            "MODEL": self.model,
            "PARSER": self.tool_call_parser,
            "REASONING_PARSER": self.reasoning_parser or "",
        }


class VllmMlxServer(_ServerCommon):
    stack: Literal["vllm-mlx"] = "vllm-mlx"
    continuous_batching: bool
    max_num_seqs: int | None
    prefix_cache: bool
    kv_cache_quantization: bool
    kv_cache_quantization_bits: Literal[4, 8] | None
    # May be omitted, so configs written before it existed keep their config_sha.
    stream_interval: PositiveInt | None = None

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.max_num_seqs is not None and not self.continuous_batching:
            raise ValueError("max_num_seqs needs continuous_batching")
        if self.kv_cache_quantization_bits is not None and not self.kv_cache_quantization:
            raise ValueError("kv_cache_quantization_bits needs kv_cache_quantization")
        if self.prefix_cache and not self.continuous_batching:
            raise ValueError("prefix_cache needs continuous_batching")
        return self

    def serve_env(self) -> dict[str, str]:
        return {
            **self._common_env(),
            "CONTINUOUS_BATCHING": "true" if self.continuous_batching else "false",
            "MAX_NUM_SEQS": str(self.max_num_seqs or ""),
            "KV_CACHE_QUANTIZATION": "true" if self.kv_cache_quantization else "false",
            "KV_CACHE_QUANTIZATION_BITS": str(self.kv_cache_quantization_bits or ""),
            "PREFIX_CACHE": "true" if self.prefix_cache else "false",
            "STREAM_INTERVAL": str(self.stream_interval or ""),
        }

    def chat_extra_body(self, enable_thinking: bool) -> dict[str, object]:
        return {"enable_thinking": enable_thinking}


class VllmMetalServer(_ServerCommon):
    stack: Literal["vllm-metal"]
    max_num_seqs: PositiveInt | None
    max_model_len: PositiveInt | None
    prefix_cache: bool

    def serve_env(self) -> dict[str, str]:
        return {
            **self._common_env(),
            "MAX_NUM_SEQS": str(self.max_num_seqs or ""),
            "MAX_MODEL_LEN": str(self.max_model_len or ""),
            "PREFIX_CACHE": "true" if self.prefix_cache else "false",
        }

    def chat_extra_body(self, enable_thinking: bool) -> dict[str, object]:
        return {"chat_template_kwargs": {"enable_thinking": enable_thinking}}


STACKS = ("vllm-mlx", "vllm-metal")


def _stack(value: object) -> str:
    if isinstance(value, dict):
        return value.get("stack", "vllm-mlx")
    return getattr(value, "stack", "vllm-mlx")


ServerConfig = Annotated[
    Annotated[VllmMlxServer, Tag("vllm-mlx")] | Annotated[VllmMetalServer, Tag("vllm-metal")],
    Discriminator(_stack),
]


class PromptConfig(_Section):
    ticker: str
    signal_file: str
    noise_file: str
    noise_levels: list[NonNegativeInt] = Field(min_length=1)
    system: str
    user: str
    report: str
    bust_prefix_cache: bool = True


class RequestConfig(_Section):
    prefill_only: bool
    # In the file: an int, a list of ints (swept, e.g. for TPOT) or null. Stored as a list; null is [None].
    max_tokens: list[int | None]
    enable_thinking: bool

    @field_validator("max_tokens", mode="before")
    @classmethod
    def _as_list(cls, value: object) -> object:
        return value if isinstance(value, list) else [value]

    @model_validator(mode="after")
    def _check(self) -> Self:
        tokens = self.max_tokens
        if not self.prefill_only and tokens != [None]:
            raise ValueError("max_tokens must be null unless prefill_only")
        if self.prefill_only and not (
            tokens and all(n is not None and n >= 1 for n in tokens) and len(set(tokens)) == len(tokens)
        ):
            raise ValueError("prefill_only needs max_tokens >= 1 (an int or a list of unique ints)")
        return self


class RunConfig(_Section):
    concurrencies: list[PositiveInt] = Field(min_length=1)
    reps: int
    # Total requests per point, at most `concurrency` in flight; null = concurrency.
    # May be omitted, like server.stream_interval.
    requests: int | None = None
    results_dir: str

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.requests is not None and self.requests < max(self.concurrencies):
            raise ValueError("requests must be >= every concurrency, or null")
        return self


class BenchmarkConfig(_Section):
    server: ServerConfig
    prompt: PromptConfig
    request: RequestConfig
    run: RunConfig
