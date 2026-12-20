# GPUInsight

GPUInsight benchmarks compute and machine learning workloads on a CPU and a GPU, records how each run behaved, and shows the results in a dashboard.

It runs on one machine at a time. It supports CPUs, NVIDIA GPUs through CUDA, and Apple GPUs through Metal (MPS), and it always reports them separately.

![Dashboard overview: GPU speed relative to the CPU for eight workloads on an Apple M2](docs/images/overview.png)

## The problem

"Use a GPU, it's faster" is only sometimes true. A GPU has a fixed cost for every piece of work it is given, so small jobs can run slower on it than on a CPU. Before giving a workload an expensive accelerator, a team needs to know:

- At what size does the GPU start to win, and by how much?
- What batch size gives good throughput without adding too much latency?
- How much memory does the job need, and what happens when it does not fit?
- Can the measurement be trusted and repeated?

GPUInsight answers these for a small set of workloads, using measurements only.

## Measured results

These come from three runs of `config/standard.yaml` on an Apple M2 laptop with 8 GB of memory (PyTorch 2.16.0, 30 repeats per case). The raw data is in [`data/runs`](data/runs). **No CUDA results are included yet.** The development machine has no NVIDIA GPU, so those have to come from the [notebook](#run-on-an-nvidia-gpu).

| Case | Apple GPU speed relative to the CPU, range over 3 runs |
|---|---|
| Reduction, 10,000 elements | 0.05× |
| MLP inference, batch 1 | 0.16× to 0.19× |
| Matmul 512 × 512 | 0.94× to 1.23× |
| Matmul 2,048 × 2,048 | 2.37× to 2.38× |
| CNN training, batch 256 | 3.95× to 4.20× |
| CNN inference, batch 512 | 4.72× to 4.76× |
| Sort, 10,000,000 elements | 28.0× to 28.7× |

What they show:

- **The GPU loses on small work.** For matrix multiplication the two devices are about level at 512 × 512. Below that the CPU wins clearly.
- **Larger batches help the GPU far more than the CPU.** CPU throughput for CNN inference levels off at about 10,000 samples/s from batch 32. GPU throughput is still rising at batch 512.
- **The sort result says more about the CPU baseline than the GPU.** In a separate check, PyTorch's CPU sort took the same time with 1 thread as with 4, so this compares a whole GPU with one CPU core.
- **Half precision helped the CNN more than matmul.** In the latest run, float16 was 1.4× to 1.5× faster for CNN inference and 1.1× faster for large matmuls.
- **Very short GPU jobs are noisy.** The typical median moved about 2% between runs, but MLP inference at batch 128 on the GPU varied by up to 1.8×.

![Batch size view: throughput and waiting time for CNN inference on an Apple M2](docs/images/batch-size.png)

## Setup

You need Python 3.11 or newer. The pinned versions were tested on Python 3.13.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
pip install -e .
```

## Run on your own machine

Show what was detected:

```bash
gpuinsight env
```

Run the small benchmark, which takes a few seconds:

```bash
gpuinsight run --config config/quick.yaml
```

Run the full one, which takes about two minutes on an M2:

```bash
gpuinsight run --config config/standard.yaml
```

Use the CPU only:

```bash
gpuinsight run --config config/quick.yaml --device cpu
```

Write a Markdown report for the latest run to `outputs/`:

```bash
gpuinsight report
```

Open the dashboard:

```bash
streamlit run dashboard/app.py
```

`config/memory_limit.yaml` asks for a matrix that needs about 40 GB, to show how failures are recorded. Machines with more free memory than that will really run it.

## Run on an NVIDIA GPU

1. Open [`notebooks/gpu_benchmarks.ipynb`](notebooks/gpu_benchmarks.ipynb) in Google Colab.
2. Choose **Runtime > Change runtime type** and pick a GPU.
3. Set `REPO_URL` in the first code cell to this repository, then run the cells in order.
4. Unzip the downloaded file into `data/runs/`. The dashboard then lists the run next to the local ones.

The notebook is stored without outputs, so it never shows numbers from another machine.

## How it works

```mermaid
flowchart LR
    A[YAML config] --> B[Validate and expand into cases]
    B --> C[Run each case on each device]
    H[Hardware detection] --> C
    C --> D[Validate the record]
    D --> E[(run.json and results.csv)]
    E --> F[pandas analysis]
    F --> G[Dashboard]
    F --> R[Markdown report]
```

| Path | Contents |
|---|---|
| `src/gpuinsight/monitoring` | Hardware detection, GPU memory and utilization |
| `src/gpuinsight/benchmarks` | Config rules, workloads, timing loop, failure handling |
| `src/gpuinsight/pipeline` | Run execution, record validation, storage |
| `src/gpuinsight/analytics` | Speedup, batch scaling, precision comparison, report |
| `dashboard` | Streamlit app and Plotly charts |
| `config` | Benchmark definitions |
| `data/runs` | One folder per run |

Built with Python, PyTorch, pandas, NumPy, Plotly, Streamlit, pytest and GitHub Actions. Docker is left out because containers on a Mac cannot use the Apple GPU, and the CUDA path already has a ready-made environment in Colab.

### Workloads

| Type | What runs | Throughput unit |
|---|---|---|
| `matmul` | Product of two square matrices | GFLOP/s |
| `tensor_ops` | Elementwise maths, reduction or sort on one tensor | million elements/s |
| `inference` | Forward pass of a small MLP or CNN | samples/s |
| `training` | Forward pass, backward pass and SGD step on synthetic data | samples/s |

The models are small and untrained, and their input is random. They measure speed, not accuracy.

## Benchmark method

- **Same work on every device.** Inputs and weights are generated on the CPU from a fixed seed and then copied to the device. Tests check that the GPU and CPU outputs agree.
- **GPU synchronization.** PyTorch returns before the GPU has finished. The timer waits for the GPU at the start and end of every sample.
- **Warm-up.** Early iterations are thrown away because they include one-off costs such as kernel compilation and memory allocation.
- **Repeats and medians.** Throughput and speedup use the median, so one slow outlier does not decide the result. The raw samples are kept.
- **Fair pairs only.** Speedup needs the same case to have completed on both devices in the same run. Results from different machines are never paired.
- **Noise is flagged.** A result whose standard deviation is above 15% of its mean is marked as noisy.

### Metrics and their limits

| Metric | CPU | CUDA | MPS |
|---|---|---|---|
| Median, p95 and spread of time per iteration | yes | yes | yes |
| Throughput | yes | yes | yes |
| Peak allocated memory | unavailable | yes | unavailable |
| Memory held by live tensors | unavailable | yes | yes |
| GPU utilization | unavailable | yes, through NVML | unavailable |

- Unavailable values are stored as empty, with the reason in `run.json`. They are never estimated.
- Memory figures cover what PyTorch's allocator handed out. Driver and runtime overhead are not included.
- NVML utilization is the share of time the GPU was busy at all, not how much of its capacity was used. It comes from a separate pass after timing, so sampling does not affect the timings.
- Inference latency covers the forward pass on data already on the device. It leaves out data transfer, queueing and preprocessing.
- For `matmul` and `tensor_ops`, each sample averages several iterations, so p95 describes those averages. Inference always uses one iteration per sample.
- With 30 repeats, p95 is a rough figure.
- Laptop results also depend on temperature, power mode and whatever else is running.

## Reliability

- One failing case does not stop the run. Its error type and message are stored, and the next case starts.
- A case that clearly cannot fit in system memory is refused before anything is allocated.
- A device that is requested but missing is recorded as skipped.
- Results are saved after every case through a temporary file and a rename, so a crash keeps finished work.
- Every run has a unique ID and its own folder. Running again never overwrites earlier results.
- Records are checked before storage. An inconsistent one is stored as a failure, not as a measurement.

## Tests

```bash
pytest
```

```bash
ruff check .
```

The suite runs without a GPU. Tests marked `cuda` or `mps` are skipped when that hardware is missing. GitHub Actions is set up to run the CPU tests and a small end-to-end benchmark on Python 3.11 and 3.13.

## Relation to AI infrastructure and technical program management

This is a single-machine learning project. It does not manage a cluster, schedule jobs, or run on several GPUs. The questions it deals with also come up when running shared GPU infrastructure, at a much larger scale:

| Area | In this project | The larger question |
|---|---|---|
| Workload execution | Configs define exactly what runs, and every case ends as completed, failed or skipped | Can a job be described, repeated and accounted for? |
| Resource monitoring | Memory and utilization next to throughput | Is the hardware busy, and busy with useful work? |
| Reliability | Memory check before start, recorded failures, saved progress | What share of jobs fail, and why? |
| Performance reporting | One report and dashboard from the same stored data | Do engineers and planners see the same numbers? |
| Decision-making | Crossover size, efficient batch size, precision comparison | Which workloads deserve a GPU, and how should they be set up? |

## What the project demonstrates

- Correct GPU timing in PyTorch, including synchronization and warm-up
- Designing a benchmark that separates signal from noise
- A validated data pipeline that handles failures and is safe to rerun
- Turning measurements into recommendations, with the limits stated

## Possible next steps

- Add CUDA results from the notebook
- Measure host-to-device transfer time
- Compare `torch.compile` and mixed-precision training with the current baseline
