# gemma-4-26B-A4B-it-W4A16-AutoRound (Xeon CPU)

Serving and benchmark scripts for [`INCModel4/gemma-4-26B-A4B-it-W4A16-AutoRound`](https://huggingface.co/INCModel4/gemma-4-26B-A4B-it-W4A16-AutoRound) on Intel Xeon CPU (`TP=2`, `intel_amx`, `--enable-torch-compile`, CPU graph `decode=[3]`, `prefill=[2048,4096]`).

## Usage

1. Start the server (in terminal 1):

```bash
./run_server.sh
```

2. Run the serving benchmark + single-request 2048-token prefill probe (in terminal 2):

```bash
./run_bench.sh
```

## Key Environment Variables

| Variable | Default | Description |
|---|---|---|
| `MODEL_PATH` | `INCModel4/gemma-4-26B-A4B-it-W4A16-AutoRound` | HF repo ID or local snapshot path |
| `HF_HOME` | `/localdisk3/mingfeima/huggingface` | Hugging Face cache directory |
| `PORT` | `30056` | Server port |
| `TP_SIZE` | `2` | Tensor parallelism degree |
| `MEM_FRACTION_STATIC` | `0.5` | Static KV/memory fraction (Xeon cookbook default for 26B-A4B) |
| `SGLANG_CPU_OMP_THREADS_BIND` | `40-79\|80-119` | Per-rank OpenMP core binding |
| `ENABLE_TORCH_COMPILE` | `1` | Pass `--enable-torch-compile` |
| `LANGUAGE_MODEL_ONLY` | `0` | Set `1` to pass `--language-model-only` |
| `DECODE_GRAPH_BS` | `[3]` | CPU graph decode batch sizes |
| `PREFILL_GRAPH_BS` | `[2048,4096]` | CPU graph prefill token sizes |
| `INPUT_LEN` / `OUTPUT_LEN` | `2048` / `2048` | Serving benchmark prompt/output lengths |
| `CONCURRENCY` | `3` | `--max-concurrency` for serving benchmark |
| `RUN_PREFILL_PROBE` | `1` | Run exact single-request prefill latency probe |
