GitHub: [https://github.com/ahmed-wez/interact-behavior-prediction-control](https://github.com/ahmed-wez/interact-behavior-prediction-control)

# INTERACT: Predicting and Preventing Unwanted Behavior During Model Change

## TL;DR

Can we predict what a model modification will actually make an AI system do, then prevent harmful changes without preventing useful learning? I am investigating this through controlled experiments on a small open language model. The work has exposed concrete gaps between predicting a first token and a complete answer, between recovering information from activations and making the model use it, and between changing training objectives and acquiring the intended computation. Several plausible predictors and interventions failed strong controls. Those failures now support a more discriminating experimental programme. The next milestone is to establish independently learned computations, freeze predictions before combining them, and test functional protection against matched learning baselines. I am requesting **$45 for a bounded small-model phase**, using free compute first. This funds investigation and independent validation, not a promised safety breakthrough.

## 1. Research Question and Central Objective

An AI system can retain the facts needed for a correct decision and still apply the wrong rule. It can also acquire a useful capability while damaging behavior that previously worked. We need to understand which internal changes cause these failures, rather than assuming that preserving a weight, an activation direction or an average score preserves the computation we care about.

INTERACT joins two questions. Can a mathematical representation predict consequential behavior under combinations of internal modifications? Can the same understanding identify what to protect during continued learning? Success would mean forecasting genuinely unseen changes to complete generated answers, then selectively preventing undesirable changes while retaining meaningful new capability.

Consider a model that must choose whether a fictional door is open using a requested rule and two facts. Correctly representing every input does not ensure that it binds those inputs to the requested rule. This deliberately simple setting lets me separate information loss, task-selection failure, output bias and genuine learning before attempting a safety application such as authorization-sensitive information release.

## 2. Why This Research Matters for AI Safety

The practical concern is modification under incomplete knowledge. Fine-tuning, model editing and combining learned components can change more than the behavior an operator intended to improve. Qi and colleagues demonstrated that even benign fine-tuning can degrade safety alignment. That establishes a real problem, although it does not show that the mechanisms in my synthetic tasks explain those safety failures. [Fine-tuning and safety](https://arxiv.org/abs/2310.03693).

External evaluation remains indispensable, but passing tests does not identify why answers were correct or what will survive the next update. An internal predictor could prioritize dangerous combinations for evaluation. Selective intervention could protect relevant computations without rolling everything back. Both still require behavioral confirmation and independent validation.

I consider substantially faster AI progress within one or two years, including systems that accelerate AI research, a scenario worth preparing for rather than an established forecast. METR's work measures increasing ability on long software tasks, but it does not establish recursive self-improvement or a date for advanced AI. Faster development could produce more model changes than humans can investigate carefully. Trustworthy predictions and informative causal tests would become more valuable. The opportunity is to develop and falsify those methods while experiments remain inspectable. [METR's task-horizon study](https://metr.org/blog/2025-03-19-measuring-ai-ability-to-complete-long-tasks/).

There is substantial prior work to build on. Task arithmetic shows that differences between fine-tuned weights can sometimes be combined usefully. Tangent-space research links its success to functional disentanglement. Neither should be read as a guarantee for arbitrary modifications or autoregressive answers. [Task arithmetic](https://arxiv.org/abs/2212.04089), [tangent-space editing](https://arxiv.org/abs/2305.12827).

Function-vector research demonstrates causal task representations in attention heads. Causal abstraction provides a formal way to test whether an internal representation implements a proposed computation. My residual-vector interventions are not a reproduction of the published function-vector method, and their failure does not refute it. The open question here is whether a compact representation can support useful prospective prediction and control across independently learned implementations. [Function vectors](https://arxiv.org/abs/2310.15213), [causal abstraction](https://arxiv.org/abs/2106.02997).

Continual-learning methods already protect important parameters, including elastic weight consolidation. I want to test whether protecting task-conditioned functional relationships adds value beyond such established approaches, rehearsal and simple update reduction. Mechanistic understanding alone is insufficient. The bridge to safety requires an intervention that preserves useful learning, transfers beyond its development cases and eventually works on a separately withheld safety mechanism. [Elastic weight consolidation](https://arxiv.org/abs/1612.00796).

The nearest users are researchers studying model editing, continual learning and mechanistic evaluation. A reproducible benchmark can separate computation from shortcuts and charge predictors for all information consumed. A successful controller could later inform fine-tuning safeguards. A benchmark or probe alone is no deployment guarantee.

## 3. Research Progress and Main Findings

Experiments use pinned Qwen2.5-0.5B-Instruct, controlled modifications and objectively graded synthetic tasks. Prospective forecasts are committed before target evaluation. Audits retain incorrect and noncanonical outputs, termination, numerical checks and costs. These findings share a pretrained model and often reuse scenes or checkpoints. Case counts are not independent model replications.

### Complete answers reveal failures hidden by local prediction

In one audited prediction cohort, five methods committed 640 forecasts before either combined model was evaluated. The preselected cubic predictor matched the first token on **85/128 cases**, but the entire answer on only **5/128**. Eighty forecasts failed after a correct first token, when the actual model terminated. Copying component A matched **111/128** complete answers. A secondary receiver-based method reached **115/128**, below the required improvement and without a demonstrated efficiency advantage.

Cubic forecasting consumed **733 incremental model calls**, compared with **32** for the actual joint generations in the shared-cache execution. These are not standalone timings. The four-cohort study remains **unevaluable** because later cohorts were stopped for post-result futility despite a frozen schedule that did not permit that stopping rule. I preserve that deviation rather than present a completed-family verdict.

**[Figure 1: Complete-answer prediction and computational cost]**

The first-token/whole-answer gap makes termination part of the prediction problem. More elaborate local mathematics did not outperform cheap controls reliably.

### Recoverable information does not establish a usable rule

At one fixed endpoint, placing facts before the query produced **64/64** complete correct game answers. Moving the query before the facts produced **32/64**. In a retrospective supervised split across two scenes within the failing layout, all four required input bits could be decoded correctly on **64/64 inputs**, including all 32 model errors. A direct answer probe reached 41/64. Recovering the bits and externally supplying the rule is not an internal repair.

The causal study retained all **17 conditions and 4,608 generated records**. Requested task-direction additions did not repair the query-first failures. A calibrated output bias produced some repairs but also broke correct answers. Broad state replacement damaged familiar performance without fixing the failing layout. These are narrower findings than absence of task information or impossibility of intervention.

**[Figure 2: Task binding, internal decoding and intervention outcomes]**

There is also a precise local limitation on simple score correction. Across eight conflict pairs in two panels sharing the checkpoint, the failing layout ranked the Open-target input below its Closed-target counterpart on the Open-minus-Closed margin. Any shared order-preserving correction and threshold must miss at least one answer in each reversed pair. This excludes that restricted repair class, not marker-dependent or nonlinear internal interventions. The ordering argument is elementary. The empirical result is where its hypothesis holds.

**[Figure 3: Reversed decision ordering on the conflict pairs]**

### Learning progress must be distinguished from shortcut reinforcement

I then tested ordinary answer/EOS learning, same-label counterfactual pairing and signed interaction learning under matched 96-update schedules. All three ended at **48/64 active-rule answers and 64/64 original-rule answers**. Their 128 named responses were identical. None repaired the prespecified difficult disagreement cases, and previously correct physical-task answers fell to **22/40, 20/40 and 20/40**, respectively. All three acquisition witnesses failed.

**[Figure 4: Matched learning objectives, acquisition and retention]**

A new component-first curriculum exposed another ambiguity. Date-test accuracy was **6/8** at both updates 56 and 96, but the model changed from following the card on every case to answering Open on every case. Overall active-rule accuracy fell from **39/64 to 36/64**. Five physical-task regressions repeated one configuration across five layouts, rather than five independent failures. This result does not support genuine rule acquisition or capability-preserving prevention.

**[Figure 5: Equal accuracy concealing different shortcut behavior]**

The exposure-matched shuffled control is now audited. Both orders produced identical 128 named answers, but shuffled training caused **35/80 retention regressions versus 5/80** with curriculum. These failures repeat seven versus one underlying configurations across five layouts. The primary active-accuracy order-advantage criterion still failed. Order changes collateral damage here without establishing useful acquisition.

**[Figure 6: Matched training order and retention damage]**

The practical decision is to change the learning route, not keep tuning failed objectives. A gate-projection candidate is implemented and frozen but untested. I have not demonstrated a general predictor, an independently qualified operator pool or a general prevention method. Historical local protection findings remain preserved, but quantitative claims whose native evidence could not be rechecked are excluded from this report's headline evidence.

## 4. Next Research Steps and Expected Outcomes

The first milestone is genuine acquisition. I will compare a different learning parameterization with a matched control, then test independently trained operators across fresh data seeds and unfamiliar task structures. The decisive cases must separate the intended computation from card copying, constant answers and task-selection shortcuts. Failure would motivate a different supervision scheme or computational family, rather than a favorable-seed search.

Qualified operators would enable prospective composition tests. I will represent a computation through its responses to a small, costed set of causal tests, alongside decision margins and termination behavior. This draws on established abstraction ideas rather than claiming a new abstraction theorem. Predictions will be frozen before unseen joint responses and compared with component copying, additive approximations, targeted direct evaluation and cached exact computation. The milestone is useful performance or a clearly scoped information limitation, not aggregate accuracy on unchanged answers.

Prevention experiments require ordinary learning that acquires something useful and also causes measurable regressions. I will then compare a functional-protection intervention with ordinary learning, rehearsal and conventional projection or update controls. Independent confirmation must count gains blocked, correct behavior lost, genuine learning retained and total costs. A method that prevents damage by preventing learning fails. Transfer to an objectively graded safety task comes after these prerequisites, not by relabeling a toy-task repair as safety prevention.

### Funding Request

I request **$45** for this incremental small-model phase. Up to 96 bounded run-equivalents correspond to 32 T4 GPU hours, with later stages conditional on acquisition. Recent 96-update studies used roughly 468–629 scientific seconds. The budget uses the existing 20-minute platform ceiling per run and adds CPU verification and evidence preservation. It funds a staged investigation, not all future scaling.

| Item | Calculation | USD |
|---|---|---:|
| T4 GPU backstop | 32 hours × $0.35 | 11.20 |
| VM CPU and RAM | 48 hours × approximately $0.19 | 9.12 |
| Temporary working disk | 100 GB for one month | 4.00 |
| Evidence storage | 100 GB for three months | 6.00 |
| Downloads and object operations | 50 GB plus bounded operations | 6.07 |
| Contingency | Rate, tax and qualification allowance | 8.61 |
| **Total request** | | **45.00** |

The CPU/RAM line includes the GPU-attached hours and 16 additional audit hours. No salaries, equipment, model APIs or paid judges are included. Rates use verified Google Cloud US-region examples and require a fresh quote and host qualification before spending. [GPU rates](https://cloud.google.com/products/compute/gpus-pricing?hl=en), [CPU/RAM rates](https://cloud.google.com/products/compute/resources/pricing), [disk rates](https://cloud.google.com/products/block-storage), [storage and transfer examples](https://cloud.google.com/storage/pricing-examples).

Reviewed experiments used free GPU admission safeguards. A lifetime paid-spending ledger and any project-specific cash award have not been confirmed. Existing cash or credits must be deducted before applying. Free resources will be used first, reducing expenditure rather than adding compute above this budget. No paid resource has been purchased. This deliberately small request supports a reproducible qualification and validation milestone without implying that a larger model or a safety breakthrough is already justified.

## References

- Ilharco et al. [Editing Models with Task Arithmetic](https://arxiv.org/abs/2212.04089) (2022).
- Ortiz-Jimenez, Favero and Frossard. [Task Arithmetic in the Tangent Space](https://arxiv.org/abs/2305.12827) (2023).
- Todd et al. [Function Vectors in Large Language Models](https://arxiv.org/abs/2310.15213) (2023).
- Geiger et al. [Causal Abstractions of Neural Networks](https://arxiv.org/abs/2106.02997) (2021).
- Kirkpatrick et al. [Overcoming Catastrophic Forgetting in Neural Networks](https://arxiv.org/abs/1612.00796) (2016 preprint, 2017 publication).
- Qi et al. [Fine-tuning Aligned Language Models Compromises Safety, Even When Users Do Not Intend To!](https://arxiv.org/abs/2310.03693) (2023).
- METR. [Measuring AI Ability to Complete Long Software Tasks](https://metr.org/blog/2025-03-19-measuring-ai-ability-to-complete-long-tasks/) (2025).
