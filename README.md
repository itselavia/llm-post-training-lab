# CS 598: Applied LLM Post-Training and LLMOps for Production Systems
### Stanford University — Department of Computer Science
**Units:** 4 | **Format:** 3h lecture + 2h lab/week | **Quarter:** 10 weeks

> *"The gap between calling an API and understanding what the model is actually doing is the gap between using AI and building AI."*
> — Course Motto

---

## Course Description

This course teaches the theory and practice of taking an open-weight foundation model — specifically Gemma 4 31B — and transforming it into a production-grade, domain-specialized system through the full post-training pipeline: Supervised Fine-Tuning, Preference Optimization, Reward Modeling, and Reinforcement Learning from Human Feedback.

The course is grounded in a real production context: a Kubernetes-based platform managing 200+ clusters running Agones game servers, operated by a small SRE team. Every lecture concept is linked to a concrete implementation decision in that system. Students leave with a working fine-tuned model, a complete MLOps stack on GCP, and the theoretical vocabulary to read and contribute to current research.

**This is not a course about prompting. This is a course about what happens before the prompt exists.**

---

## Prerequisites

| Requirement | Specific Expectation |
|---|---|
| Linear Algebra | SVD, eigendecomposition, matrix rank — you will need these for LoRA theory |
| Probability & Statistics | KL divergence, cross-entropy, maximum likelihood estimation |
| Python | Comfortable with PyTorch, writing training loops from scratch |
| Systems | Basic familiarity with containers, cloud compute, distributed systems concepts |
| ML Fundamentals | Backpropagation, gradient descent, attention mechanisms at the level of *Attention Is All You Need* |

Students who have not read the original Transformer paper (Vaswani et al., 2017) should do so before Week 1.

---

## Textbooks and Primary References

There is no single textbook. The course is built from primary literature.

**Core Papers (required, read before the week they appear):**
- Vaswani et al. (2017). *Attention Is All You Need.* NeurIPS.
- Wei et al. (2022). *Finetuned Language Models Are Zero-Shot Learners.* ICLR.
- Ouyang et al. (2022). *Training language models to follow instructions with human feedback.* NeurIPS. [InstructGPT]
- Hu et al. (2022). *LoRA: Low-Rank Adaptation of Large Language Models.* ICLR.
- Dettmers et al. (2023). *QLoRA: Efficient Finetuning of Quantized LLMs.* NeurIPS.
- Rafailov et al. (2023). *Direct Preference Optimization: Your Language Model is Secretly a Reward Model.* NeurIPS.
- Schulman et al. (2017). *Proximal Policy Optimization Algorithms.* arXiv.
- Gemma Team, Google (2024). *Gemma: Open Models Based on Gemini Research.* arXiv.

**Supporting Material:**
- Hugging Face TRL Documentation
- Axolotl Configuration Reference
- OpenRLHF Architecture Documentation
- Vertex AI Custom Training Documentation

---

## Course Philosophy: The Learning Journey Is the Architecture

The course is structured so that **each week adds one layer to a live system**. You do not learn theory and then build — you build while learning. By Week 10 your system is not a toy. It is production-grade infrastructure running a real fine-tuned model.

```
Week 1  ─── Foundations: what is post-training, mathematically?
Week 2  ─── Infrastructure: GCP, Vertex AI, TPU v5e, GCS
Week 3  ─── Data Engineering: building SRE instruction pairs
Week 4  ─── SFT: theory + your first Axolotl training run
Week 5  ─── Evaluation: domain evals, DeepEval, lm-eval-harness
Week 6  ─── Preference Data: Label Studio, DPO theory
Week 7  ─── DPO: implementation, loss analysis, comparison to SFT
Week 8  ─── Reward Modeling: Bradley-Terry, automated signals
Week 9  ─── PPO/RLHF: the full pipeline with OpenRLHF
Week 10 ─── LLMOps: Langfuse, BigQuery traces, production monitoring
```

---

## Local-First Companion Mode (Apple Silicon MacBook Pro)

This course remains **canonical in the cloud**. The local-first mode is a disciplined companion track for students working on an Apple Silicon laptop such as an M3 Pro MacBook Pro with 36 GB unified memory.

The rule is simple:

1. Start each week locally to learn the data, objective, and evaluation loop cheaply.
2. Repeat the canonical cloud version when the week reaches scale, production infrastructure, or hardware constraints.
3. Keep the dataset formats, eval metrics, labeling rubric, and written analysis the same across both paths.

### What stays identical between local and cloud

- The domain and task definition
- The quality bar for SFT and preference data
- The dataset schemas and versioning discipline
- The evaluation suite and scoring rubric
- The mathematical objective you are trying to learn

### What changes locally

- **Model size:** use a 4B-class Gemma instruct model locally as the default learning model
- **Backend:** use Apple Silicon-friendly tooling locally; use the course's canonical stack in the cloud
- **Scale:** local runs are for fast iteration, not for final throughput or production realism

### Local model ladder

- **Default local model:** a stable 4B-class Gemma instruct checkpoint
- **Optional comparison run:** quantized 31B inference only, if it is stable on your machine
- **Canonical cloud model:** Gemma 4 31B for the course's final artifacts

### Tooling split

- **Local:** MLX / MLX-LM or another Apple Silicon-native inference and LoRA stack
- **Cloud:** Hugging Face Transformers, Axolotl, TRL, OpenRLHF, Vertex AI, vLLM, BigQuery, Langfuse

### Guardrails

- Do not lower the data quality bar just because the local model is smaller.
- Do not fork the dataset schema or eval code between local and cloud.
- Treat local runs as rehearsal and cloud runs as the system of record.
- Do not force PPO or full 31B fine-tuning onto the laptop. That is not the right trade.

This local-first mode is intended to reduce cloud spend during learning without compromising the course architecture. By the end of the course, you should have completed both paths: the local rehearsal path and the canonical cloud system.

---

## Grading

| Component | Weight | Description |
|---|---|---|
| Weekly Lab Submissions | 30% | Working code + brief write-up each week |
| Paper Presentation | 10% | Lead one 30-min paper discussion |
| Midterm: SFT System | 25% | End-to-end SFT + eval pipeline, written analysis |
| Final: Full Post-Training Pipeline | 35% | SFT → DPO → Evaluation → Serving + 10-page report |

No late submissions. GPU time is finite and shared. Plan accordingly.

---

---

# WEEK 1: Foundations — What Is Post-Training, Mathematically?

## Lecture 1.1: The Pre-Training / Post-Training Divide

### Conceptual Frame

A foundation model like Gemma 4 31B is trained to predict the next token across a massive corpus. It has learned an extraordinary compressed representation of human knowledge and language structure. But it has not learned to be useful. It has not learned to follow instructions, to prefer good answers over bad ones, or to operate within any particular domain.

Post-training is the collection of techniques that bridge this gap. It is not fine-tuning in the old sense of "training a classifier head on top of BERT." It is a multi-stage process of reshaping the model's probability distribution over sequences.

### The Core Mathematical Object

A language model defines a conditional probability distribution:

```
P(x_t | x_1, x_2, ..., x_{t-1}; θ)
```

Where `θ` are the model parameters and `x_t` is the next token given all previous tokens. Pre-training finds `θ` that maximizes the likelihood of a massive corpus. Post-training finds `θ'` that maximizes a different, more constrained objective — one that incorporates human preferences, domain knowledge, and instruction-following behavior.

The entire field of post-training is about defining that new objective carefully.

### The Post-Training Stages

```
Foundation Model (Gemma 4 31B)
         │
         ▼
  Stage 1: Supervised Fine-Tuning (SFT)
  Objective: max log P(y | x; θ)
  Given: (prompt, ideal_response) pairs
  Result: Model that can follow instructions
         │
         ▼
  Stage 2: Preference Optimization (DPO or RLHF+PPO)
  Objective: learn to prefer chosen over rejected responses
  Given: (prompt, chosen_response, rejected_response) triples
  Result: Model aligned with human preferences
         │
         ▼
  Stage 3: (Optional) Reward Modeling
  Objective: train a separate model to score responses
  Given: ranked response pairs
  Result: A reward signal for online RL
         │
         ▼
  Stage 4: (Optional) PPO
  Objective: use reward signal to improve policy online
  Given: live rollouts scored by reward model
  Result: Model that optimizes for reward under KL constraint
```

**Key insight:** Each stage is necessary because each solves a distinct failure mode of the previous stage. SFT alone produces models that can follow format but produce wrong or unhelpful answers. Preference optimization fixes the quality axis. Reward modeling enables scalable automated feedback.

---

## Lecture 1.2: Why This Matters for Your Platform

### Domain Specialization vs. General Capability

Gemma 4 31B has general capability. It knows what Kubernetes is. It can write YAML. But it does not know:
- The specific CRD schema for `agones.dev/v1/GameServer`
- Your organization's runbook conventions
- The difference between a healthy GameServer allocation pattern and one that will cascade-fail in 90 seconds
- That `kubectl rollout restart` is almost always the wrong answer for a Fleet issue

SFT teaches it these things. DPO teaches it to prefer the answer your senior SRE would give over the one a junior would. RLHF teaches it to optimize for answers that actually resolve incidents.

### The Production Argument

> "Why not just use a bigger model with a better prompt?"

This is the question you will be asked every time you ask for GPU budget. The answer is threefold:

1. **Cost at inference time.** A fine-tuned 31B model served with a LoRA adapter costs a fraction of calling GPT-4 class APIs at 200-cluster scale.
2. **Latency.** A self-hosted vLLM instance in your GCP project has single-digit millisecond P50 for cached responses. API calls to external providers do not.
3. **Domain ceiling.** A general model with a good prompt will plateau. A fine-tuned model with domain-specific training data can exceed the general model on domain tasks regardless of prompt quality. This is empirically consistent across domains.

---

## Lab 1: Reading and Running a Base Model

**Objective:** Run Gemma 4 31B IT inference locally and on GCP. Understand tokenization, generation parameters, and what the model does and does not know about your domain.

**Tasks:**
1. Load `google/gemma-4-31b-it` with HuggingFace `transformers` (4-bit quantized)
2. Generate responses to 10 hand-crafted Agones/K8s prompts
3. Manually score each response: correct / partially correct / wrong / hallucinated
4. Write 2 pages: what failure modes do you observe? What would SFT fix vs. what requires preference data?

**Deliverable:** Scored response table + written analysis. This becomes your baseline eval dataset.

### Local-First Companion Track

- **Start local:** Run the lab first with a 4B-class Gemma instruct model on your Mac. Use the same 10 prompts and the same scoring rubric.
- **Cloud handoff:** Re-run the same prompt set against the canonical cloud model. Compare local and cloud failure modes directly.
- **Fidelity note:** Week 1 loses very little by starting local. The point is to build a baseline failure taxonomy, not to test scale.

---

## Required Reading for Week 1
- Vaswani et al. (2017). *Attention Is All You Need.* — focus on §3 (model architecture) and §5 (training)
- Gemma Team (2024). *Gemma.* arXiv. — read the full paper, including training details
- Wei et al. (2022). *Finetuned Language Models Are Zero-Shot Learners.* — motivation for instruction tuning

---

---

# WEEK 2: Infrastructure — GCP, Vertex AI, TPU v5e, and the Data Backbone

## Lecture 2.1: Why Infrastructure Is Not a Footnote

Most ML courses treat infrastructure as an afterthought. This one does not. Every architectural decision you make in weeks 2 and 3 will either constrain or enable everything you build in weeks 4-10.

The question is not "how do I set up a GPU." The question is: **what is the minimal, correct infrastructure that will still be the right choice when I'm doing PPO in Week 9 on 32 chips?**

### The GCP Lock-In Case (Accepted and Intentional)

You have chosen GCP lock-in for two things: TPU v5e and Vertex AI. This is not a mistake. This is a deliberate trade, and you should understand what you're trading.

**What you gain:**
- Google built Gemma. Google built JAX. Google built TPU. The combination is not coincidental. JAX/MaxText on TPU v5e is the reference implementation for Gemma fine-tuning. You are running on the hardware the model was built for.
- TPU v5e cost-per-FLOP for bf16 matrix multiply is materially better than H100 for this model size. The math changes at the scale of 31B parameters over multi-epoch training.
- Vertex AI Custom Training gives you job scheduling, preemption handling, and container management without operating a cluster just for training jobs.

**What you give up:**
- If GCP changes TPU pricing dramatically, migration is non-trivial.
- Your training recipes are JAX-specific if you go deep into MaxText. (Axolotl/PyTorch is portable; MaxText is not.)

**The mitigation:** Use Axolotl (PyTorch) for Phases 1-3. Consider MaxText only if you hit a wall that PyTorch cannot solve. The model weights are always portable.

### The Compute Hierarchy for This Course

```
Exploration (daily work)
└── GCP A100 80GB spot VM (~$1.50/hr)
    └── Single GPU, QLoRA, small dataset slices
    └── No Vertex, no orchestration, just SSH + tmux

SFT / DPO Training Runs (weekly)
└── Vertex AI Custom Training Job
    └── TPU v5e pod (8 chips, ~$10-14/hr spot)
    └── Axolotl or TRL inside Docker container
    └── GCS I/O for checkpoints

PPO / Full RLHF (Phase 4, Week 9)
└── Vertex AI Custom Training Job
    └── TPU v5e pod (32+ chips if needed)
    └── OpenRLHF (Ray-based)
    └── Reward model + policy model co-located
```

---

## Lecture 2.2: GCS as the Backbone, BigQuery as the Brain

### The Storage Model

Everything is in GCS. No exceptions. This is not a convenience — it is the property that makes your system reproducible and portable.

```
gs://your-llm-platform/
├── datasets/
│   ├── raw/                    ← exports from PagerDuty, runbooks
│   ├── processed/              ← cleaned, formatted for Axolotl
│   └── annotated/              ← Label Studio exports (DPO pairs)
├── checkpoints/
│   ├── sft/run-001/            ← mid-training saves
│   └── dpo/run-001/
├── artifacts/
│   └── gemma4-sre-v1/          ← final merged weights
├── evals/
│   └── deepeval/run-001/       ← JSON eval results
└── langfuse/                   ← Langfuse artifact store
```

GCS object versioning is enabled on the `artifacts/` prefix. This gives you automatic version history without DVC.

### BigQuery as the Operational Brain

BigQuery is not just your trace store. It is the queryable index over everything that happens in your ML system.

**Three core tables you will build across this course:**

```sql
-- 1. Dataset lineage (replaces DVC)
CREATE TABLE llm_platform.dataset_versions (
  dataset_id    STRING NOT NULL,
  version       STRING NOT NULL,
  stage         STRING,         -- 'sft', 'dpo_chosen', 'dpo_rejected'
  gcs_uri       STRING,
  row_count     INT64,
  created_at    TIMESTAMP,
  source        STRING,         -- 'pagerduty', 'manual', 'synthetic'
  annotator     STRING,
  notes         STRING
);

-- 2. Training run registry (complements MLflow, queryable)
CREATE TABLE llm_platform.training_runs (
  run_id        STRING NOT NULL,
  stage         STRING,         -- 'sft', 'dpo', 'rm', 'ppo'
  base_model    STRING,
  dataset_id    STRING,
  dataset_ver   STRING,
  hyperparams   JSON,
  eval_scores   JSON,
  gcs_artifact  STRING,
  started_at    TIMESTAMP,
  completed_at  TIMESTAMP,
  status        STRING
);

-- 3. Agent traces (JSONL, your primary observability store)
CREATE TABLE llm_platform.agent_traces (
  trace_id      STRING NOT NULL,
  timestamp     TIMESTAMP,
  model_version STRING,
  prompt        STRING,
  response      STRING,
  latency_ms    INT64,
  token_count   INT64,
  eval_score    FLOAT64,
  cluster_id    STRING,
  incident_id   STRING,
  metadata      JSON             -- arbitrary OTel span attributes
)
PARTITION BY DATE(timestamp)
CLUSTER BY model_version, cluster_id;
```

The `agent_traces` table is partitioned by date and clustered by model version and cluster. This means your weekly quality analysis query is a sub-second scan over a few hundred MB, not a full table scan.

### The OTel → BigQuery Pipeline

Your vLLM serving instance and all microservices are instrumented with OpenTelemetry. Traces fan out to two sinks:

```
OTel SDK (in vLLM / microservices)
    │
    ▼
OTel Collector (GCP managed)
    ├──► Langfuse OTLP endpoint     (human UI, real-time)
    └──► GCP BigQuery Exporter      (durable store, analytics)
```

This is set up in Week 2 and never touched again. Every subsequent week's work automatically generates traces.

---

## Lab 2: Infrastructure Bootstrap

**Objective:** Have a working GCP environment by end of lab.

**Tasks:**
1. Create GCS bucket with correct prefix structure
2. Create BigQuery dataset `llm_platform` with the three tables above
3. Deploy MLflow on Cloud Run (backend: Cloud SQL `db-f1-micro` + GCS)
4. Deploy Langfuse on a GCP `e2-standard-4` VM via Docker Compose
5. Configure OTel Collector to fan out to Langfuse + BigQuery
6. Run a single test inference call and verify the trace appears in both Langfuse UI and BigQuery

**Deliverable:** Screenshot of Langfuse trace + BigQuery row from the same call. Architecture diagram of your deployed system.

### Local-First Companion Track

- **Start local:** Prototype the bucket layout, table schemas, trace payloads, and deployment configs locally. Validate the shape of the system before provisioning cloud resources.
- **Cloud handoff:** Week 2 remains intentionally cloud-shaped. The canonical deliverable is still real GCS, BigQuery, MLflow, Langfuse, and OTel wiring on GCP.
- **Fidelity note:** Use the local pass to remove ambiguity, not to replace the actual infrastructure work.

---

## Required Reading for Week 2
- GCP Vertex AI Custom Training documentation (read the Custom Jobs section completely)
- TPU v5e pricing and configuration guide
- OpenTelemetry Specification: Traces (§3, Data Model)
- BigQuery partitioning and clustering best practices (GCP documentation)

---

---

# WEEK 3: Data Engineering — Building Your SFT Dataset

## Lecture 3.1: Data Is the Model

There is a principle that serious ML practitioners internalize and courses often understate:

> **The quality of your fine-tuned model is bounded by the quality of your training data. Not by your choice of optimizer. Not by your learning rate schedule. Not by whether you use LoRA rank 16 or 32. Data.**

This is especially true for SFT, where the model is learning to imitate your examples directly. If your examples are inconsistent, verbose where they should be concise, or subtly wrong, the model will faithfully learn those properties.

### The Anatomy of an SFT Example

Each SFT example is an (instruction, response) pair formatted in a conversation template. For Gemma 4, the template is:

```
<start_of_turn>user
{instruction}
<end_of_turn>
<start_of_turn>model
{response}
<end_of_turn>
```

The model is trained to maximize `log P(response | instruction)`. It does not see the instruction as input — it sees the entire sequence and is only penalized on the response tokens. This is called **response masking** and it is not optional. Training the model to also predict the instruction tokens leads to degenerate behavior.

### Your Data Sources: A Taxonomy

**Tier 1 — Gold (most valuable):** Real incidents, real resolutions.
Your PagerDuty/OpsGenie history contains the ground truth of what your SREs actually did when things broke. Each incident has: alert payload (input), runbook steps taken (intermediate), resolution (output). This is direct supervision on expert behavior.

**Tier 2 — Silver (high value, requires cleaning):** Written runbooks and postmortems.
These encode structured expert knowledge. But they are written for humans, not for model training. They contain ambiguity, assumed context, and narrative structure that must be extracted and reformatted.

**Tier 3 — Bronze (useful for coverage):** Documentation and synthetic examples.
Agones documentation, your internal wiki, kubectl command references. These broaden coverage of the input space but should not dominate your dataset. A model trained mostly on documentation learns to sound like documentation.

### Data Quality Over Data Quantity

For domain fine-tuning at this model size, the research consistently shows that **500-2000 high-quality examples outperforms 10,000 noisy examples**. The intuition: Gemma 4 31B already knows Kubernetes, YAML, and incident response patterns generally. You are teaching it specifics and preferences, not fundamentals.

**The quality checklist for each example:**
- [ ] The instruction is unambiguous — a new SRE could understand it without context
- [ ] The response is something your best SRE would stand behind
- [ ] The response contains no hallucinated resource names, flags, or CRD fields
- [ ] kubectl commands are syntactically correct and use real Agones resource types
- [ ] YAML is valid and would pass `kubectl apply --dry-run=client`
- [ ] The response length is appropriate — not padded, not truncated

---

## Lecture 3.2: Dataset Schema and the ShareGPT Format

Axolotl (your training framework) natively supports ShareGPT format, which is the standard for SFT instruction pairs:

```json
{
  "conversations": [
    {
      "from": "human",
      "value": "Alert: GameServer pool 'us-east-prod-1' is at 94% allocation. FleetAutoscaler 'prod-fleet-scaler' has not triggered in 47 minutes. What is the likely cause and what should I do?"
    },
    {
      "from": "gpt",
      "value": "The most likely cause is that your FleetAutoscaler's buffer policy is misconfigured or the scaler is in a backoff state after a failed scale-up.\n\nStep 1: Check the scaler status:\n```\nkubectl describe fleetautoscaler prod-fleet-scaler -n gameservers\n```\nLook for 'AbleToScale: False' or recent error events.\n\nStep 2: If the scaler is backing off, check why the last scale-up failed:\n```\nkubectl get events -n gameservers --field-selector reason=FailedScale\n```\n\nStep 3: If buffer settings are the issue, a 94% allocation with no scaler action typically means the buffer count is set too low relative to your allocation rate. Patch the policy:\n```\nkubectl patch fleetautoscaler prod-fleet-scaler -n gameservers \\\n  --type=merge \\\n  -p '{\"spec\":{\"policy\":{\"buffer\":{\"bufferSize\":50}}}}'\n```\n\nVerify the scaler picks up the change within 30 seconds."
    }
  ]
}
```

**Design decisions embedded in this example:**
- The instruction includes specific numbers and resource names — this is intentional. The model needs to learn to handle real alert payloads.
- The response includes actual kubectl commands with real flags and real resource types.
- The response is structured: diagnosis → verification → remediation. Your SRE team should agree on this structure before you write 500 examples.

---

## Lecture 3.3: Synthetic Data Augmentation with RLAIF

You will not have 500 high-quality incident pairs on day one. Bridging the gap: **RLAIF (Reinforcement Learning from AI Feedback)** for data bootstrapping.

The workflow:
1. You have 50 real, validated, gold examples
2. Feed each to Claude/GPT-4 with a prompt: "Generate 5 variations of this incident scenario with different error conditions but the same resolution pattern"
3. You get 250 synthetic candidates
4. Your SREs review and filter — keeping ~60% as valid (150 examples)
5. You now have 200 examples for your first SFT run

This is not cheating. This is a standard practice in production fine-tuning. The key constraint: **your SREs are the quality gate**, not the synthetic generator. You are using LLMs to increase coverage, not to replace expert judgment.

---

## Lab 3: Building the SFT Dataset

**Tasks:**
1. Write a Python script that extracts (alert, resolution) pairs from your PagerDuty export (or a simulated equivalent). Output: ShareGPT JSONL.
2. Implement the quality checklist as automated validators: YAML syntax check, kubectl dry-run, response length bounds.
3. Use Label Studio to manually review 50 examples with 2 annotators. Measure inter-annotator agreement (Cohen's kappa).
4. Write 20 gold examples by hand. These are your "canonical" examples that will remain in the dataset forever.
5. Final deliverable: a versioned dataset in GCS (`gs://your-platform/datasets/sft/v1/train.jsonl`) with a corresponding row in `llm_platform.dataset_versions`.

**Target:** 300-500 examples minimum, validated.

### Local-First Companion Track

- **Start local:** Build the extraction script, validators, canonical examples, and ShareGPT JSONL on the laptop. Run YAML parsing and `kubectl --dry-run=client` locally.
- **Cloud handoff:** Publish the validated dataset to GCS and register it in BigQuery exactly as the course specifies.
- **Fidelity note:** Week 3 is almost fully local-compatible. The important thing is preserving the quality bar, not where the script runs.

---

## Required Reading for Week 3
- Zhou et al. (2023). *LIMA: Less Is More for Alignment.* NeurIPS. — the canonical paper on data quality over quantity
- Gunasekar et al. (2023). *Textbooks Are All You Need.* — on synthetic data quality
- Axolotl dataset format documentation

---

---

# WEEK 4: Supervised Fine-Tuning — Theory and Your First Training Run

## Lecture 4.1: The Mathematics of SFT

### The Objective Function

Supervised Fine-Tuning minimizes the negative log-likelihood of the training responses:

```
L_SFT(θ) = -∑_{(x,y) ∈ D} ∑_{t=1}^{|y|} log P(y_t | x, y_{<t}; θ)
```

Where:
- `x` is the instruction (prompt)
- `y` is the target response
- `y_t` is each response token
- `θ` are the model parameters

This is identical to the pre-training objective, except:
1. Applied only to response tokens (prompt tokens are masked out)
2. Applied to a curated, small, high-quality dataset
3. For far fewer steps (1-3 epochs vs. trillions of tokens)

### Why Full Fine-Tuning Is Impractical

Gemma 4 31B has ~31 billion parameters. In bf16, that is 62GB of model weights. The optimizer state for AdamW requires 2× the parameter count in memory (first and second moments). Full fine-tuning requires:

```
Model weights:     62 GB (bf16)
Optimizer state:  248 GB (fp32 AdamW)
Gradients:         62 GB (bf16)
Activations:      ~50 GB (estimated, sequence-length dependent)
─────────────────────────────────
Total:            ~422 GB
```

This requires 6+ H100 80GB GPUs for full fine-tuning, or a TPU v5e pod with significant memory. This is expensive and often unnecessary.

---

## Lecture 4.2: LoRA — The Linear Algebra of Parameter-Efficient Fine-Tuning

### The Core Insight

The weight matrices in a transformer are high-rank. But the **updates** to those matrices during fine-tuning are empirically low-rank. Hu et al. (2022) showed that you can decompose the weight update as a product of two low-rank matrices and achieve comparable results to full fine-tuning at a fraction of the parameter count.

For a weight matrix `W ∈ R^{d×k}`, instead of updating `W` directly, you freeze `W` and learn:

```
W' = W + ΔW = W + BA
```

Where:
- `B ∈ R^{d×r}` — initialized to zero
- `A ∈ R^{r×k}` — initialized from a Gaussian distribution
- `r << min(d, k)` — the **rank**, a hyperparameter you control

The number of trainable parameters drops from `d × k` to `r × (d + k)`. For a typical attention weight matrix where `d = k = 4096` and `r = 16`:

```
Full:  4096 × 4096 = 16,777,216 parameters
LoRA:  16 × (4096 + 4096) = 131,072 parameters
Reduction: 128×
```

At inference time, the adapter can be merged: `W' = W + BA`, restoring the original matrix shape with zero inference overhead.

### QLoRA: Quantization + LoRA

Dettmers et al. (2023) combined LoRA with 4-bit quantization (NF4 format) to further reduce memory:

```
Base model quantized to 4-bit NF4:   ~16 GB for 31B
LoRA adapters in bf16:                ~1-2 GB
Total training memory:                ~35-40 GB (with optimizer state)
```

This fits on a single H100 80GB GPU. The quantization introduces a small accuracy penalty, but for domain fine-tuning it is empirically negligible.

**Key hyperparameters you will tune:**
- `lora_r` (rank): 8, 16, 32, 64. Higher rank = more capacity = more compute. Start at 16.
- `lora_alpha`: scaling factor, typically set to `2 × lora_r`
- `lora_target_modules`: which weight matrices to adapt. For Gemma, target `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`
- `lora_dropout`: regularization, typically 0.05-0.1

### What LoRA Does Not Learn

LoRA adapts the direction of the update, not the magnitude of the base weights. This means:
- It cannot change what the model fundamentally knows
- It cannot add new factual knowledge reliably (for that, use RAG or full fine-tuning)
- It can very effectively change *how* the model formats responses, *what* it prioritizes, and *which* domain-specific patterns it applies

This is exactly what you need for SRE instruction following.

---

## Lecture 4.3: The Training Run

### Your Axolotl Configuration Explained

```yaml
# Every line here has a reason. Know the reason.

base_model: google/gemma-4-31b-it
model_type: AutoModelForCausalLM
tokenizer_type: AutoTokenizer

# QLoRA settings
load_in_4bit: true          # NF4 quantization from bitsandbytes
adapter: lora
lora_r: 16                  # Rank — start here, tune up if loss plateaus
lora_alpha: 32              # 2x rank is the standard initialization
lora_target_modules:        # All linear projections in attention + MLP
  - q_proj
  - k_proj
  - v_proj
  - o_proj
  - gate_proj
  - up_proj
  - down_proj
lora_dropout: 0.05

# Dataset
datasets:
  - path: gs://your-llm-platform/datasets/sft/v1/train.jsonl
    type: sharegpt
    conversation: gemma  # Uses Gemma's <start_of_turn> template

# Training
sequence_len: 4096          # Max context. Longer = more memory.
micro_batch_size: 2         # Per-device batch size
gradient_accumulation_steps: 8   # Effective batch = 2 × 8 = 16
num_epochs: 3
learning_rate: 2e-4
lr_scheduler: cosine
warmup_steps: 50

# Loss masking — CRITICAL
train_on_inputs: false      # Only compute loss on response tokens

# Output
output_dir: gs://your-llm-platform/checkpoints/sft/run-001

# Logging (to MLflow)
mlflow_tracking_uri: https://your-mlflow.a.run.app
mlflow_experiment_name: gemma4-sre-sft
```

### Reading Your Loss Curve

Loss curves during SFT tell a specific story:

```
Training Loss
│
│  ╲
│   ╲       ← Rapid descent: model learning format and vocabulary
│    ╲___
│        ╲__
│            ╲____________  ← Slow descent: learning domain specifics
│                          ─ ← Plateau: beginning of potential overfitting
└────────────────────────────── Steps
```

Watch for:
- **Loss < 1.0 within 100 steps:** Good initialization, model and data are compatible
- **Training loss diverging from validation loss:** Overfitting. Reduce epochs or add dropout.
- **Loss plateau at high value (>2.0):** Data format issue or learning rate too low
- **Loss spiking:** Learning rate too high or bad data examples (NaN targets, etc.)

---

## Lab 4: Your First Training Run

**Tasks:**
1. Submit your first Vertex AI Custom Training job with Axolotl + your Week 3 dataset
2. Monitor the run: loss curve in MLflow, GPU/TPU utilization in GCP console
3. After completion, run inference on 20 held-out prompts
4. Compare outputs to your Week 1 baseline: what changed? What didn't?
5. Write a 1-page analysis of your loss curve. What do the different phases tell you?

**Deliverable:** MLflow run link, 20 prompt-response pairs with commentary, loss curve analysis.

### Local-First Companion Track

- **Start local:** Run a small LoRA-style SFT experiment on a 4B-class Gemma model using an Apple Silicon-native stack. Learn response masking, overfitting behavior, and held-out prompt comparison cheaply.
- **Cloud handoff:** Re-run the same dataset and analysis in the canonical cloud path with Gemma 4 31B and Axolotl on Vertex AI.
- **Fidelity note:** Keep the dataset, prompt template, and eval prompts identical. The model size and backend change; the learning objective does not.

---

## Required Reading for Week 4
- Hu et al. (2022). *LoRA: Low-Rank Adaptation of Large Language Models.* ICLR. **Read completely.**
- Dettmers et al. (2023). *QLoRA: Efficient Finetuning of Quantized LLMs.* NeurIPS. **Focus on §3 (method) and §4 (experiments).**
- Axolotl configuration reference (read all options; understand what each does)

---

---

# WEEK 5: Evaluation — Knowing If Your Model Actually Got Better

## Lecture 5.1: The Evaluation Problem for LLMs

Traditional ML evaluation is simple: you have a test set, you compute accuracy, F1, RMSE. You know if your model improved.

LLMs do not have this luxury. A response to "summarize this incident log" does not have a single ground truth. Multiple responses can be correct. Correct responses can vary in quality along multiple dimensions: accuracy, completeness, actionability, conciseness, safety.

This creates three distinct evaluation challenges:

**Challenge 1: What to measure**
You need metrics that correlate with actual utility. BLEU score (n-gram overlap with a reference) does not correlate with whether an SRE would follow the generated runbook step.

**Challenge 2: How to measure it at scale**
Human evaluation is the gold standard but does not scale. You need automated proxies.

**Challenge 3: Avoiding Goodhart's Law**
"When a measure becomes a target, it ceases to be a good measure." If you optimize for a specific automated metric, you will get a model that games that metric.

---

## Lecture 5.2: A Two-Layer Evaluation Framework

### Layer 1: Academic Baselines (lm-evaluation-harness)

Run once per major version. Tells you: is this model still generally capable, or have we damaged it with fine-tuning?

```bash
lm_eval \
  --model vllm \
  --model_args pretrained=gs://your-platform/artifacts/gemma4-sre-v1,dtype=bfloat16 \
  --tasks mmlu,hellaswag,arc_challenge \
  --batch_size 8 \
  --output_path gs://your-platform/evals/lm-eval/run-001/
```

Watch for **catastrophic forgetting**: if your model scores 20 points lower on MMLU than the base model, your fine-tuning damaged general capability. This is a data quality problem (your SFT data was too narrow or contained contradictions with world knowledge).

Acceptable regression: < 3 points on any benchmark. > 5 points is a signal to investigate.

### Layer 2: Domain Evaluation (DeepEval, Custom Metrics)

This is the layer that tells you whether your model is actually useful for SRE work. You write Python evaluators that check for properties that matter:

```python
# deepeval_suite.py
from deepeval import evaluate
from deepeval.metrics import BaseMetric, GEval
from deepeval.test_case import LLMTestCase
import subprocess, yaml, json

class YAMLValidityMetric(BaseMetric):
    """Does the response contain valid, parseable YAML?"""
    name = "yaml_validity"
    threshold = 1.0

    def measure(self, test_case: LLMTestCase) -> float:
        output = test_case.actual_output
        yaml_blocks = self._extract_yaml_blocks(output)
        if not yaml_blocks:
            self.score = 0.0
            self.reason = "No YAML found in response"
            return 0.0
        for block in yaml_blocks:
            try:
                yaml.safe_load(block)
            except yaml.YAMLError as e:
                self.score = 0.0
                self.reason = f"YAML parse error: {e}"
                return 0.0
        self.score = 1.0
        self.reason = "All YAML blocks parse successfully"
        return 1.0

class KubectlValidityMetric(BaseMetric):
    """Does the kubectl command in the response use valid syntax?"""
    name = "kubectl_validity"
    threshold = 1.0

    def measure(self, test_case: LLMTestCase) -> float:
        commands = self._extract_kubectl_commands(test_case.actual_output)
        if not commands:
            self.score = 0.5  # No command may be valid (not all responses need one)
            return 0.5
        for cmd in commands:
            result = subprocess.run(
                cmd.split() + ["--dry-run=client"],
                capture_output=True, text=True
            )
            if result.returncode != 0:
                self.score = 0.0
                self.reason = f"kubectl error: {result.stderr}"
                return 0.0
        self.score = 1.0
        return 1.0

class AgonesResourceReferenceMetric(BaseMetric):
    """Does the response reference valid Agones resource types?"""
    VALID_AGONES_RESOURCES = {
        "gameserver", "gameservers", "fleet", "fleets",
        "fleetautoscaler", "fleetautoscalers", "gameserverallocation",
        "gameserversets"
    }
    name = "agones_resource_validity"
    threshold = 1.0

    def measure(self, test_case: LLMTestCase) -> float:
        # Check for hallucinated Agones resource names
        output = test_case.actual_output.lower()
        # Look for kubectl resource references
        import re
        resource_pattern = r'kubectl\s+\w+\s+(\w+)'
        references = re.findall(resource_pattern, output)
        invalid = [r for r in references
                  if r not in self.VALID_AGONES_RESOURCES
                  and r not in STANDARD_K8S_RESOURCES]
        if invalid:
            self.score = 0.0
            self.reason = f"Hallucinated resources: {invalid}"
            return 0.0
        self.score = 1.0
        return 1.0

# LLM-as-judge metric for actionability
ActionabilityMetric = GEval(
    name="actionability",
    criteria="""
    Rate the response on actionability for an on-call SRE:
    - Does it provide specific, executable steps?
    - Are the steps in a logical order?
    - Does it include verification steps after remediation?
    - Would a competent SRE with Agones knowledge be able to follow this?
    Score 0-1. 1 = immediately actionable, 0 = vague or incorrect.
    """,
    evaluation_params=["actual_output", "input"]
)
```

### Connecting Evals to BigQuery

Every eval run writes results to BigQuery:

```python
from google.cloud import bigquery

def log_eval_to_bigquery(run_id, test_case, scores):
    client = bigquery.Client()
    row = {
        "run_id": run_id,
        "eval_timestamp": datetime.utcnow().isoformat(),
        "prompt": test_case.input,
        "response": test_case.actual_output,
        "yaml_validity": scores.get("yaml_validity"),
        "kubectl_validity": scores.get("kubectl_validity"),
        "agones_resource_validity": scores.get("agones_resource_validity"),
        "actionability": scores.get("actionability"),
    }
    client.insert_rows_json("llm_platform.eval_results", [row])
```

Now you can query: "Has YAML validity improved across the last 5 training runs?" with a single SQL statement.

---

## Lab 5: Building Your Eval Suite

**Tasks:**
1. Implement all three custom DeepEval metrics above
2. Run the eval suite against your SFT model (Week 4) and the base Gemma 4 31B IT
3. Run lm-evaluation-harness on both models (MMLU, HellaSwag)
4. Log all results to BigQuery
5. Write a 2-page analysis: where did SFT help? Where did it hurt? What does this tell you about data quality?

**Deliverable:** Eval results table, BigQuery queries showing comparison, written analysis.

### Local-First Companion Track

- **Start local:** Implement the eval metrics once and run them first against your local baseline model and your local SFT model.
- **Cloud handoff:** Run the exact same eval suite against the canonical cloud models and log the results to BigQuery.
- **Fidelity note:** Week 5 should share one eval codebase across both tracks. Do not maintain separate local and cloud metrics.

---

## Required Reading for Week 5
- Guo et al. (2023). *Evaluating Large Language Models: A Comprehensive Survey.* arXiv.
- EleutherAI. *lm-evaluation-harness GitHub README and task documentation.*
- DeepEval documentation: custom metrics and GEval

---

---

# WEEK 6: Preference Data — What Human Feedback Actually Means

## Lecture 6.1: The Problem That SFT Cannot Solve

SFT teaches your model to imitate your examples. If your examples are good, the model produces responses similar to those examples. But SFT has a fundamental limitation: **it cannot distinguish between multiple correct responses of different quality**.

Given a prompt about a FleetAutoscaler issue, there may be three valid responses:
- Response A: Two lines. Correct. Minimal.
- Response B: Ten lines. Correct. Explains why, includes verification, mentions edge cases.
- Response C: Six lines. Correct. Well-structured middle ground.

SFT trains on one of these. Preference optimization trains on the relationship between them. This is a qualitatively different kind of information.

### The Bradley-Terry Model

The theoretical foundation of preference learning is the Bradley-Terry model (1952), which was originally developed for sports ranking. Given two responses `y_w` (winner/chosen) and `y_l` (loser/rejected), the probability that `y_w` is preferred is:

```
P(y_w ≻ y_l | x) = exp(r(x, y_w)) / (exp(r(x, y_w)) + exp(r(x, y_l)))
```

Where `r(x, y)` is a scalar reward function. The Bradley-Terry model assumes that preferences are transitive and can be represented by a single scalar reward — an assumption that is wrong in general but useful in practice.

---

## Lecture 6.2: Collecting Preference Data with Label Studio

### The Annotation Interface

Your Label Studio task for DPO data collection is a ranking task. For each prompt, you show your annotators 2-4 model responses and ask them to rank them.

Your annotators are your SREs. They are the domain experts. They do not need to understand DPO theory. They need to answer one question: "Which response would you rather follow in a live incident at 3am?"

**Interface design principles:**
1. Show responses in random order to avoid position bias
2. Include the full alert context, not just the prompt
3. Allow annotators to mark a pair as "indistinguishable" — do not force false precision
4. Allow annotators to flag responses that are actively dangerous (wrong kubectl commands, etc.)

### Inter-Annotator Agreement

Before building your DPO dataset, measure whether your annotators agree. Use Cohen's kappa:

```python
from sklearn.metrics import cohen_kappa_score

# If kappa < 0.4: your annotators disagree too much.
# Your rubric is ambiguous. Fix it before annotating at scale.
# If kappa > 0.7: strong agreement. Proceed.
kappa = cohen_kappa_score(annotator_1_rankings, annotator_2_rankings)
```

Low kappa is not a failure — it is information. It tells you that the preference criteria are not well-defined. Define them explicitly, give examples, and re-measure.

### The DPO Dataset Schema

```json
{
  "prompt": "Alert fired: GameServer pool utilization 94%...",
  "chosen": "Step 1: Check FleetAutoscaler status...",
  "rejected": "You should scale your fleet by increasing replicas..."
}
```

**What makes a good chosen/rejected pair:**
- The difference should be **meaningful**, not cosmetic. "Uses bullet points" vs "uses prose" is not a useful signal. "Includes verification step" vs "does not" is.
- Both responses should be plausible. If the rejected response is obviously wrong, the model already knows not to do that — you're not teaching it anything new.
- The gap in quality should be large enough for a human to reliably detect but small enough that the model is uncertain.

---

## Lab 6: Building Your Preference Dataset

**Tasks:**
1. Configure Label Studio with a ranking template for 3-response comparison
2. Generate 3 candidate responses per prompt using your SFT model (with different temperatures: 0.3, 0.7, 1.0)
3. Run a 2-annotator pilot on 30 prompts. Compute Cohen's kappa.
4. If kappa > 0.4, proceed to annotate 200 prompts
5. Export from Label Studio → GCS → BigQuery (as `dpo_pairs` table)
6. Analyze your preference data: what properties do chosen responses have that rejected ones lack?

**Target:** 200 (prompt, chosen, rejected) triples, versioned in GCS.

### Local-First Companion Track

- **Start local:** Generate candidate responses from the local SFT model, run the two-annotator pilot, and refine the ranking rubric before scaling up.
- **Cloud handoff:** Export the accepted preference dataset to GCS and BigQuery. Optionally compare local-model candidates with cloud-model candidates on the same prompt set.
- **Fidelity note:** The quality of the rubric matters more than the size of the model that generated the candidate responses.

---

## Required Reading for Week 6
- Ziegler et al. (2019). *Fine-Tuning Language Models from Human Preferences.* arXiv. — the foundational RLHF paper before InstructGPT
- Ouyang et al. (2022). *Training language models to follow instructions with human feedback.* NeurIPS. **Read completely.** This is InstructGPT — the paper that defined the field.

---

---

# WEEK 7: Direct Preference Optimization — Theory and Implementation

## Lecture 7.1: The DPO Derivation

Direct Preference Optimization (Rafailov et al., 2023) is the most important paper in post-training since InstructGPT. Understanding it requires working through the math carefully.

### The RLHF Objective

Standard RLHF maximizes:

```
max_{π_θ} E_{x~D, y~π_θ(·|x)} [r_φ(x, y)] - β · KL[π_θ(·|x) || π_ref(·|x)]
```

Where:
- `π_θ` is the policy (your model being trained)
- `π_ref` is the reference policy (your SFT model, frozen)
- `r_φ` is a reward model
- `β` is the KL penalty coefficient — how much the policy is allowed to deviate from the reference

The KL term prevents reward hacking: the model cannot just produce gibberish that tricks the reward model.

### The Optimal Solution

The optimal policy under this objective has a closed form:

```
π*(y | x) = π_ref(y | x) · exp(r*(x, y) / β) / Z(x)
```

Where `Z(x)` is a partition function (normalizing constant). Rearranging to solve for the optimal reward:

```
r*(x, y) = β · log(π*(y|x) / π_ref(y|x)) + β · log Z(x)
```

The reward is the log-ratio of the optimal policy to the reference policy, plus a constant.

### The DPO Insight

The partition function `Z(x)` cancels when you compute the preference probability under the Bradley-Terry model. Substituting the expression above:

```
P*(y_w ≻ y_l | x) = σ(β · log(π*(y_w|x)/π_ref(y_w|x)) - β · log(π*(y_l|x)/π_ref(y_l|x)))
```

Where `σ` is the sigmoid function. This can be optimized directly as a binary cross-entropy loss:

```
L_DPO(θ) = -E[(x,y_w,y_l)~D] [
  log σ(β · log(π_θ(y_w|x)/π_ref(y_w|x)) - β · log(π_θ(y_l|x)/π_ref(y_l|x)))
]
```

**What this achieves:** DPO bypasses the reward model entirely. You train the policy directly on preference pairs using a loss derived from the RLHF objective. No reward model training, no PPO, no complex RL infrastructure.

### The Implicit Reward

DPO implicitly defines a reward via the log-ratio:

```
r_θ(x, y) = β · log(π_θ(y|x) / π_ref(y|x))
```

The DPO training simultaneously:
1. Increases the probability of chosen responses relative to the reference
2. Decreases the probability of rejected responses relative to the reference
3. Maintains a KL constraint through the reference policy in the denominator

---

## Lecture 7.2: When DPO Works and When It Doesn't

**DPO works well when:**
- Your preference data is high quality and consistent
- The gap between chosen and rejected responses is clear
- You want a stable, offline training process
- You are starting from an SFT model (not from a base model)

**DPO struggles when:**
- Your chosen/rejected pairs are very similar (the signal is weak)
- Your preference data is inconsistent (contradictory human judgments)
- You need the model to explore new behaviors it has never demonstrated (DPO can only amplify behaviors already in the SFT model's distribution)
- You have a very small preference dataset (< 100 pairs)

For your use case, DPO is the right choice for Phases 1-3. PPO becomes relevant when your SRE team's judgment is no longer the binding constraint — when you have automated reward signals (YAML validity, kubectl correctness) that can score thousands of responses per hour.

---

## Lab 7: DPO Training Run

```python
# trl_dpo_train.py
from trl import DPOConfig, DPOTrainer
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model
import mlflow

# Load SFT model as starting point (not base model)
model = AutoModelForCausalLM.from_pretrained(
    "gs://your-platform/artifacts/gemma4-sre-sft-v1",
    load_in_4bit=True,
    device_map="auto"
)

# Reference model (frozen SFT model — the KL anchor)
ref_model = AutoModelForCausalLM.from_pretrained(
    "gs://your-platform/artifacts/gemma4-sre-sft-v1",
    load_in_4bit=True,
    device_map="auto"
)

lora_config = LoraConfig(r=16, lora_alpha=32, target_modules=["q_proj", "v_proj"])
model = get_peft_model(model, lora_config)

dpo_config = DPOConfig(
    beta=0.1,               # KL penalty. Lower = more deviation from reference allowed.
    max_length=2048,
    max_prompt_length=512,
    learning_rate=5e-5,     # Lower than SFT — we are making fine adjustments
    num_train_epochs=1,     # DPO typically needs fewer epochs
    output_dir="gs://your-platform/checkpoints/dpo/run-001"
)

with mlflow.start_run(experiment_id="gemma4-sre-dpo"):
    mlflow.log_params({"beta": 0.1, "lr": 5e-5, "dataset": "dpo-v1"})
    
    trainer = DPOTrainer(
        model=model,
        ref_model=ref_model,
        args=dpo_config,
        train_dataset=dpo_dataset,   # your Week 6 dataset
        tokenizer=tokenizer
    )
    trainer.train()
    mlflow.log_metrics({"final_train_loss": trainer.state.log_history[-1]["loss"]})
```

**Tasks:**
1. Run the DPO training job on Vertex AI
2. Evaluate DPO model against SFT model using your Week 5 eval suite
3. Analyze the implicit reward: for 20 examples, compute `β · log(π_dpo / π_sft)` for chosen vs rejected responses. Does the model assign higher implicit reward to chosen responses?
4. Write a 2-page analysis: what did DPO change? What did it not change?

### Local-First Companion Track

- **Start local:** If your Apple Silicon stack supports preference optimization cleanly, run a small local DPO rehearsal on a 4B-class Gemma model. If not, do not invent a substitute algorithm. Keep the local work to pair inspection, log-prob analysis, and evaluation prep.
- **Cloud handoff:** Treat the Vertex AI DPO run as the canonical implementation for this week.
- **Fidelity note:** Week 7 is the first point where local tooling may diverge materially. Preserve the math and the dataset; do not compromise the method.

---

## Required Reading for Week 7
- Rafailov et al. (2023). *Direct Preference Optimization: Your Language Model is Secretly a Reward Model.* NeurIPS. **Read completely. Re-read the derivation until you can reproduce it.**
- Hong et al. (2024). *ORPO: Monolithic Preference Optimization without Reference Model.* — a DPO variant worth understanding

---

---

# WEEK 8: Reward Modeling — Teaching a Machine to Score

## Lecture 8.1: Why You Sometimes Need a Reward Model

DPO is offline: you train on a fixed preference dataset. If you want to continue improving the model beyond that dataset — using automated signals at scale — you need a **reward model** that can score new responses the policy generates at training time.

A reward model `r_φ(x, y) → ℝ` is a language model fine-tuned to output a scalar reward for any (prompt, response) pair. It is trained on the same preference data as DPO, but instead of directly optimizing the policy, it learns to predict human preferences.

### Training the Reward Model

Starting from the SFT model (good initialization for reward modeling), add a scalar head:

```python
from transformers import AutoModelForSequenceClassification

# The reward model is a sequence classifier with 1 output class
reward_model = AutoModelForSequenceClassification.from_pretrained(
    "gs://your-platform/artifacts/gemma4-sre-sft-v1",
    num_labels=1
)
```

The Bradley-Terry loss for the reward model:

```
L_RM(φ) = -E[(x,y_w,y_l)] [log σ(r_φ(x, y_w) - r_φ(x, y_l))]
```

### Automated Reward Signals for Your Platform

The most powerful aspect of reward modeling for your use case: you can combine human preference scores with automated signals:

```python
def compute_composite_reward(prompt, response):
    """
    A principled composite reward for SRE responses.
    Each component is grounded in what actually matters operationally.
    """
    rewards = {}

    # Component 1: Human preference (from reward model)
    rewards["human_pref"] = reward_model(prompt, response).item()

    # Component 2: Automated structural checks
    rewards["yaml_valid"] = float(yaml_validity_check(response))
    rewards["kubectl_valid"] = float(kubectl_dry_run_check(response))
    rewards["no_hallucinated_resources"] = float(agones_resource_check(response))

    # Component 3: Response quality proxies
    rewards["has_verification_step"] = float("verify" in response.lower()
                                             or "check" in response.lower())
    rewards["appropriate_length"] = float(200 <= len(response.split()) <= 800)

    # Weighted combination — weights are a hyperparameter you tune
    weights = {
        "human_pref": 0.5,
        "yaml_valid": 0.15,
        "kubectl_valid": 0.15,
        "no_hallucinated_resources": 0.1,
        "has_verification_step": 0.05,
        "appropriate_length": 0.05
    }

    return sum(w * rewards[k] for k, w in weights.items())
```

The automated components scale to millions of samples. The human preference component provides the grounding signal that prevents the automated metrics from being gamed.

---

## Lab 8: Training and Evaluating a Reward Model

**Tasks:**
1. Fine-tune a reward model starting from your SFT checkpoint (use TRL's `RewardTrainer`)
2. Evaluate the reward model: for held-out preference pairs, does it assign higher reward to chosen responses? Compute accuracy.
3. Implement the composite reward function above
4. For 50 responses from your current DPO model, score them with the composite reward. What do the lowest-scoring responses have in common?
5. Write 1 page: where do the human preference component and the automated components agree? Where do they disagree? What does disagreement tell you?

### Local-First Companion Track

- **Start local:** Implement and test the composite reward function locally. If a small local reward-model rehearsal is tractable, use it to learn the workflow.
- **Cloud handoff:** Use the cloud run as the canonical reward-model training path when compute or tooling limits appear.
- **Fidelity note:** The important learning outcome this week is understanding reward construction and disagreement analysis. Full-scale reward-model throughput is secondary.

---

## Required Reading for Week 8
- Stiennon et al. (2020). *Learning to summarize with human feedback.* NeurIPS. — the paper that demonstrated reward modeling at scale before InstructGPT
- Ouyang et al. (2022). InstructGPT — specifically re-read §3.2 (reward model training)

---

---

# WEEK 9: PPO and Full RLHF — Online Reinforcement Learning

## Lecture 9.1: Why PPO After DPO?

DPO is powerful but has a fundamental limitation: it can only shift probability mass within the model's existing distribution. If the SFT model never produces a response with a proper verification step, DPO cannot create that behavior from preference data alone — it can only make existing good responses more likely.

PPO (Proximal Policy Optimization) is an online algorithm: the model generates new responses, scores them with the reward model, and updates based on those scores. This allows the model to discover behaviors it never exhibited during SFT.

### The PPO Objective

```
L_PPO(θ) = E_t[min(r_t(θ)·Â_t, clip(r_t(θ), 1-ε, 1+ε)·Â_t)] - β·KL[π_θ || π_ref]
```

Where:
- `r_t(θ) = π_θ(y_t|x,y_{<t}) / π_old(y_t|x,y_{<t})` — probability ratio between new and old policy
- `Â_t` — advantage estimate (how much better was this action than average?)
- `ε` — clipping parameter (typically 0.2) — the "proximal" in PPO
- `β·KL` — KL penalty against reference policy (prevents reward hacking)

The clipping prevents the policy from updating too aggressively in any single step. This is the key stability mechanism that makes PPO practical for LLMs.

### Why This Is Hard

**Reward hacking:** The model will find ways to maximize the reward signal that are not aligned with the true objective. If your reward model was trained on limited data, the policy will exploit its weaknesses. Common failure modes:
- Excessive length (if reward correlates weakly with length)
- Repetitive safe language ("I recommend checking the FleetAutoscaler" repeated 10 times)
- Sycophantic framing that scores well on "actionability" rubrics without being actionable

**Training instability:** PPO with LLMs is notoriously sensitive to hyperparameters. Small changes in learning rate, KL coefficient, or reward normalization can cause the policy to collapse.

**Memory:** PPO requires the policy, reference model, reward model, and value model to be co-located in memory. For 31B models, this requires careful memory management.

### OpenRLHF Architecture

OpenRLHF (open source, Ray-based) solves the memory problem by separating the four models across different GPU/TPU groups:

```
Ray Cluster
├── Actor (policy model, π_θ)      ← generates responses, receives gradient updates
├── Reference (π_ref, frozen)       ← provides KL anchor
├── Reward Model (r_φ, frozen)      ← scores responses
└── Critic (value model, V_φ)       ← estimates advantages (Â_t)
```

Each component runs on separate hardware and communicates via Ray remote objects. This is why you need a multi-node setup for PPO.

---

## Lecture 9.2: The Complete RLHF Training Loop

```
For each PPO iteration:
  1. Sample prompts from your prompt dataset
  2. Actor generates responses (rollouts)
  3. Reward model scores each (prompt, response) pair → reward signal
  4. Critic estimates value of each state → advantage estimate
  5. Compute PPO loss with clipping
  6. Update Actor and Critic
  7. Log KL divergence from reference — if > threshold, stop or reduce LR
  8. Log reward mean and variance — if reward collapses or explodes, investigate
```

**Hyperparameters that matter most:**
- `kl_coeff` (β): too low = reward hacking, too high = model doesn't move
- `clip_ratio` (ε): 0.2 is standard, rarely needs changing
- `rollout_batch_size`: larger = more stable but slower
- `ppo_epochs`: number of gradient updates per rollout batch (2-4)

---

## Lab 9: PPO Training Run with OpenRLHF

**Tasks:**
1. Deploy a 4-node Ray cluster on Vertex AI
2. Configure OpenRLHF with your SFT model (actor), frozen SFT model (reference), and Week 8 reward model
3. Run 100 PPO iterations. Monitor: KL divergence, mean reward, response length
4. At iteration 50, sample 20 responses. Do you see any reward hacking?
5. Compare PPO model to DPO model using your eval suite
6. Write 2 pages: where did PPO improve over DPO? What failure modes did you observe?

### Local-First Companion Track

- **Start local:** Keep the local path lightweight. Work through the PPO logging, reward-hacking checks, and rollout accounting on toy examples if useful, but do not turn the laptop into a Ray cluster project.
- **Cloud handoff:** Week 9 is cloud-only for any serious implementation. Use Vertex AI and OpenRLHF as written.
- **Fidelity note:** PPO is where the course stops being laptop-shaped. Respect that boundary.

---

## Required Reading for Week 9
- Schulman et al. (2017). *Proximal Policy Optimization Algorithms.* arXiv. **Read §3 (algorithm) and §4 (experiments).**
- Ziegler et al. (2019). *Fine-Tuning Language Models from Human Preferences.* — the RLHF paper that PPO builds on
- OpenRLHF architecture documentation and example configs

---

---

# WEEK 10: LLMOps — Production Monitoring, BigQuery Analytics, and the Flywheel

## Lecture 10.1: The Production ML System Is Fundamentally Different

A training run is a closed system: fixed data, fixed objective, fixed environment. A production ML system is an open system: the input distribution shifts, user behavior evolves, the world changes, and your model's responses feed back into user behavior.

**Distribution shift in your domain:**
- Agones releases new versions. New CRDs, new flags, new behaviors.
- Your infrastructure evolves. New cluster patterns, new failure modes.
- Your SRE team's standards evolve. What was acceptable 6 months ago is now considered too terse.

Without monitoring, you will not notice until incidents are mishandled.

### The Three Layers of LLM Production Monitoring

**Layer 1 — Infrastructure (Prometheus + Grafana, already running):**
- Token throughput (tokens/second)
- GPU/TPU utilization
- Request latency (P50, P95, P99)
- Error rates (5xx from vLLM)

These tell you if the system is *running*. They do not tell you if it is *correct*.

**Layer 2 — Quality Signals (Langfuse):**
- Response evaluation scores from your DeepEval metrics
- YAML validity rate over time
- SRE thumbs-up/thumbs-down on responses (explicit feedback)
- Session traces showing multi-turn incident conversations

**Layer 3 — Trend Analytics (BigQuery):**
- Week-over-week eval score trends
- Failure mode clustering: what types of prompts produce low-quality responses?
- Data flywheel tracking: how many new training examples has production generated this month?

---

## Lecture 10.2: The Data Flywheel

The most important concept in production LLMOps is the **data flywheel**: the mechanism by which production usage generates training data that improves the model, which improves production usage.

```
Production Traffic
    │
    ▼ (OTel traces)
BigQuery
    │
    ▼ (SQL query: low-scoring responses)
Label Studio
    │
    ▼ (SRE annotation: mark as chosen/rejected)
DPO Dataset (incrementally updated)
    │
    ▼ (weekly or monthly DPO training run)
Improved Model
    │
    ▼
Production Traffic (improved)
    └──────────────────────┘
```

This flywheel is the difference between a one-time fine-tuning project and a continuously improving system. Operationalizing it requires:

1. **Systematic trace sampling:** not every trace goes to Label Studio — just the ones where the eval score was below threshold, or where the SRE reported a problem.

2. **Efficient annotation:** Label Studio should show annotators only the delta — responses that the model is uncertain about, not the easy cases.

3. **Versioned dataset increments:** each new DPO dataset version includes all previous data plus new annotations. Use BigQuery to join:

```sql
-- Build the new DPO training dataset
SELECT
    prompt,
    chosen,
    rejected,
    annotation_source,
    annotated_at
FROM llm_platform.preference_annotations
WHERE is_valid = TRUE
ORDER BY annotated_at
```

4. **A/B evaluation before promotion:** when you have a new model version, it runs alongside the previous version in shadow mode. BigQuery compares eval scores across both versions on the same prompt distribution before you promote.

---

## Lecture 10.3: The Full System in Operation

By Week 10, your system looks like this:

```
                    ┌─────────────────────────────────┐
                    │         PRODUCTION SYSTEM        │
                    │                                  │
  SRE Alerts ──────►│  vLLM (Gemma4-SRE-v3 + LoRA)  │──► Response
                    │  OpenAI-compatible API endpoint  │
                    └──────────────┬──────────────────┘
                                   │ OTel spans
                          ┌────────▼────────┐
                          │  OTel Collector  │
                          └────┬────────┬───┘
                               │        │
                    ┌──────────▼─┐  ┌───▼──────────────────┐
                    │  Langfuse  │  │      BigQuery          │
                    │ (real-time │  │  agent_traces          │
                    │  UI, eval, │  │  eval_results          │
                    │  alerts)   │  │  dataset_versions      │
                    └──────┬─────┘  │  training_runs         │
                           │        └───────────┬────────────┘
                    Low-score alerts            │ Weekly analytics
                           │                   │ query
                    ┌──────▼──────────────────── ▼────────────────┐
                    │              Label Studio                     │
                    │  SREs annotate low-quality production traces  │
                    └──────────────────────┬────────────────────────┘
                                           │ New (chosen, rejected) pairs
                    ┌──────────────────────▼────────────────────────┐
                    │           Vertex AI Training (weekly)          │
                    │  DPO fine-tune on accumulated preference data  │
                    │  Axolotl / TRL / OpenRLHF                     │
                    │  TPU v5e spot, tracked in MLflow              │
                    └──────────────────────┬────────────────────────┘
                                           │ New model version
                    ┌──────────────────────▼────────────────────────┐
                    │        Vertex AI Model Registry                │
                    │  Shadow mode A/B eval → promote if better     │
                    └───────────────────────────────────────────────┘
```

---

## Lab 10: Closing the Loop

**Tasks:**
1. Write the BigQuery query that identifies the 20 lowest-scoring production traces from the last 7 days
2. Configure Langfuse to alert when the 7-day rolling average YAML validity score drops below 0.85
3. Build a Cloud Function that: (a) runs the low-score query weekly, (b) imports those traces into Label Studio as annotation tasks
4. Write a shell script that: given a new model version, runs your eval suite against the current production model and the new version, and outputs a go/no-go recommendation

**Final deliverable:** End-to-end system demonstration. Show one complete cycle: production trace → BigQuery → Label Studio annotation → DPO training run → eval comparison → Vertex AI model registration.

### Local-First Companion Track

- **Start local:** Write the SQL, the alert thresholds, the import scripts, and the promotion checks locally against sample data first.
- **Cloud handoff:** The real Week 10 system still lives in GCP with Langfuse, BigQuery, and production-grade trace flow.
- **Fidelity note:** Local work can rehearse the control plane logic, but the cloud system remains the source of truth.

---

## Required Reading for Week 10
- Langfuse self-hosting documentation (deployment + configuration)
- BigQuery partitioning and clustering documentation (understand the cost model)
- Sculley et al. (2015). *Hidden Technical Debt in Machine Learning Systems.* NeurIPS. — the canonical paper on why production ML systems fail

---

---

# FINAL PROJECT

## Requirements

The final project is the culmination of all 10 weeks. It must demonstrate:

1. **A complete post-training pipeline** from a base model to a preference-optimized model
2. **Domain specificity** — your model must demonstrably outperform the base model on domain-specific evals
3. **Production infrastructure** — the model must be served via vLLM with Langfuse monitoring and BigQuery trace storage
4. **Evaluation rigor** — results must be reported using both academic benchmarks and domain-specific DeepEval metrics
5. **Theoretical understanding** — your report must correctly explain the mathematics of each training stage

### Local-First Submission Note

The local-first mode does not replace the canonical final system. It changes the order of learning:

1. Learn and rehearse locally with a smaller Gemma model.
2. Reproduce the canonical results in the cloud with the course architecture.
3. Report local and cloud results separately. Do not present local 4B results as equivalent to cloud 31B results.

## Deliverables

**1. Working System (50% of final grade)**
- SFT model checkpoint in Vertex AI Model Registry
- DPO model checkpoint in Vertex AI Model Registry
- vLLM serving deployment (accessible via API)
- Langfuse deployment with 7 days of production traces
- BigQuery tables populated with evals, traces, and dataset versions

**2. Written Report (50% of final grade, 10 pages minimum)**

Required sections:
- Abstract: What did you build, what did you learn?
- Data: How did you construct your SFT and preference datasets? What quality criteria did you apply? What did inter-annotator agreement tell you?
- SFT: Mathematical explanation of QLoRA + training analysis. Loss curves with interpretation.
- DPO: Complete mathematical derivation of the DPO loss. Training analysis. Comparison to SFT.
- Evaluation: Quantitative results across all metrics for base model, SFT, and DPO. Where did each stage help? Where did it not?
- Production: Architecture description. What does the data flywheel look like for this system?
- Failure Analysis: What failed? What would you do differently? What are the current limitations?
- Future Work: If you continued, what would Phase 4 (PPO) require from a data and compute perspective?

---

---

# APPENDIX A: Mathematical Prerequisites Reference

## KL Divergence
```
KL(P || Q) = ∑_x P(x) log(P(x) / Q(x))
```
Non-negative. Zero iff P = Q. Not symmetric. In post-training: measures how far the fine-tuned policy has drifted from the reference.

## Cross-Entropy Loss
```
H(P, Q) = -∑_x P(x) log Q(x)
```
When P is the one-hot ground truth (a specific token), this reduces to `-log Q(y_true)` — the negative log probability assigned to the correct token.

## Sigmoid Function
```
σ(z) = 1 / (1 + e^{-z})
```
Used in DPO and reward modeling to convert a real-valued score difference into a preference probability.

## Low-Rank Matrix Decomposition
For a matrix `M ∈ R^{m×n}` of rank `r << min(m,n)`, there exist matrices `U ∈ R^{m×r}` and `V ∈ R^{r×n}` such that `M ≈ UV`. LoRA exploits the fact that weight update matrices are empirically low-rank.

---

# APPENDIX B: Glossary

| Term | Definition |
|---|---|
| **Post-Training** | Any training applied to a foundation model after pre-training: SFT, RLHF, DPO, etc. |
| **SFT** | Supervised Fine-Tuning. Training on (instruction, response) pairs with cross-entropy loss. |
| **LoRA** | Low-Rank Adaptation. Decomposing weight updates as low-rank matrices. |
| **QLoRA** | Quantized LoRA. 4-bit quantization of the base model combined with LoRA adapters. |
| **DPO** | Direct Preference Optimization. Optimizing the policy directly on preference pairs. |
| **RLHF** | Reinforcement Learning from Human Feedback. Training a reward model from human preferences, then using PPO to optimize the policy. |
| **PPO** | Proximal Policy Optimization. An RL algorithm with a clipped surrogate objective for stable policy updates. |
| **Reward Model** | A language model fine-tuned to output a scalar score for (prompt, response) pairs. |
| **KL Divergence** | Measure of how different two distributions are. Used as a regularizer to prevent reward hacking. |
| **Reward Hacking** | The policy exploiting weaknesses in the reward model to achieve high reward without actually being better. |
| **Catastrophic Forgetting** | When fine-tuning on domain data reduces general capability. |
| **Bradley-Terry Model** | A probabilistic model of pairwise preferences. The theoretical foundation of reward modeling. |
| **Data Flywheel** | The self-reinforcing cycle where production usage generates training data that improves the model. |
| **OTel** | OpenTelemetry. The CNCF standard for distributed tracing, metrics, and logs. |
| **vLLM** | An efficient open-source inference engine for large language models with PagedAttention. |
| **Langfuse** | An open-source LLM engineering platform for tracing, evaluation, and prompt management. |

---

*This course is a living document. The ML literature moves faster than any syllabus. When a paper is published that supersedes a technique taught here, we will update the course. The fundamentals — the mathematics of optimization, the theory of preference learning, the engineering discipline of production systems — do not change. The specific tools and techniques do.*
