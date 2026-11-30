# Colab readiness for the research reset

Status: notebook prepared and CPU-checked; no Colab allocation, GPU benchmark,
market training or credit consumption has been verified by this work.

Colab is a possible execution route for the width128/depth4 price reference and
the frozen 0.6B text encoder. This is an engineering feasibility judgment, not a
measured memory, throughput or completion-time claim. A paid subscription does
not guarantee a particular GPU, uninterrupted sessions or enough compute units
for the complete comparison. Check the actual account balance, allocated GPU,
memory and displayed consumption rate first. Do not buy extra units automatically.
See the [official Colab FAQ](https://research.google.com/colaboratory/faq.html).

Open [the hardware notebook](../notebooks/colab_research_preflight.ipynb) in a
new Colab session using the subscribed account. Preserve existing coursework
notebooks and their runtimes. The notebook downloads only the public backbone
source pinned to commit0856c99 and verifies its SHA-256. It leaves installed
PyTorch unchanged, mounts no Drive, requests no credentials and opens no real
prices, text or targets. Saved notebook outputs are empty.

The existing recipe requires one visible CUDA GPU and native BF16. A100/L4-class
devices are plausible candidates; inspect the actual report and optional real
forward/backward probe rather than declaring the full campaign ready from a
device name. T4-class devices require a separately declared precision recipe;
there is no silent FP16/FP32 fallback. If precision or microbatch settings must
change, freeze the change and rerun every matched arm including the reference.
Do not compare Colab wall time directly with the old H200 time-capped recipe
as evidence about optimization. Runtime and budget effects must be disclosed.

The optional synthetic probe is disabled by default. It measures first-pass
operability and memory for fixed microbatches, stops on allocation failure, and
does not establish convergence, forecasting skill or complete pipeline readiness.
Credit cost and a whole-campaign duration remain unmeasured. Full execution
requires private input delivery, the same pinned cache for all seven recipes,
execution-platform checks, compatible checkpoint/resume handling and durable
artifact exports before a session terminates. The existing
[fresh-input protocol](../experiments/calendar-optimization-v1/README.md#fresh-input-successor-cpu-checked-gpu-execution-pending)
and [selection/refit contract](FINAL_MODEL_SELECTION_CONTRACT.md) still apply.

## Remaining work without GPU

The checklist is not exhausted. D01 still needs the unresolved original
train/validation document sources, available versions and omitted sections;
the recent31-source audit is a different population. A03 still needs external
evidence for the price supplier's bar clock. A05/F01 still need broader campaign
exposure, event/price coverage and a justified confirmation cohort. Final candidate
and precision decisions depend on development results, so the schema alone
cannot freeze confirmation. F04/F05 can continue as evidence-linked writing and
artifact delivery; the new draft PDF is preparation, not a final submission.

Prioritize removing an execution blocker and finishing these eligibility
decisions over repeating completed price references or architecture sweeps.
