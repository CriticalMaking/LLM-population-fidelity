# Population Fidelity: Evaluating Population Representativeness in LLMs

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![R](https://img.shields.io/badge/R-0.8%25-276DC3?logo=r&logoColor=white)
![uv](https://img.shields.io/badge/uv-locked-DE5FE9?logo=uv&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.12-EE4C2C?logo=pytorch&logoColor=white)
![Transformers](https://img.shields.io/badge/Transformers-5.8-FFD21E?logo=huggingface&logoColor=black)
![Ruff](https://img.shields.io/badge/Ruff-passing-D7FF64?logo=ruff&logoColor=black)
![mypy](https://img.shields.io/badge/mypy-strict-2A6DB2)
![tests](https://img.shields.io/badge/tests-415-4c1)

LLMs asked to answer as survey respondents compress the range of attitudes within a
population and misplace particular subgroups. Population Fidelity scores a set of
LLM-generated responses on three conditions for representing a population: accuracy
for each group, how much the groups differ, and whether they differ along the same
lines as the survey. This code replicates and extends *Machine Bias: How Do
Generative Language Models Answer Opinion Polls?* (Boelaert, Coavoux, Ollion, Petev
and Präg, *SMR* 2025) with the framework, then evaluates cultural fine-tuning, which
can move a model toward the survey center without improving how it represents the
differences within the population.

The paper is accepted at ICLR 2027: [project page](https://minds-lab-utfpr.github.io/population-fidelity-page/),
[arXiv](https://arxiv.org/abs/2609.36253).

## Install

```bash
uv sync --locked --group dev --extra culture --extra hub
```

`uv sync` is exact, so name every extra in one command: `culture` (experiments
3–4 and every notebook redraw), `hub` (the dataset), `inference` (experiment 2),
`api` (experiment 5), `muse` (`muse_glimmer_30b` alone).

The analysis reads a small part of the upstream replication package, which comes
with the [dataset](#dataset) and needs access to it:

```bash
uv run --no-sync python -m machine_bias_reproduction hub pull --groups upstream
tar xzf hub/downloads/upstream/redraw-subset.tar.gz
```

## Experiments

| # | Experiment | Command | Needs |
| --- | --- | --- | --- |
| 1 | **Archived** — reanalyse the paper's model outputs | `./run_experiment.sh` | nothing |
| 2 | **Fresh** — regenerate Mixtral's answers | `./run_experiment.sh fresh --model …` | 26.4 GB GGUF |
| 3 | **Cultural** — culture-finetuned LLMs on each base | `./run_experiment_add_culture.sh sweep` | CUDA GPU |
| 4 | **Base models** — the same bases, un-finetuned | `./run_experiment_base_models.sh run --models all` | CUDA GPU |
| 5 | **Served** — proprietary models through the OpenAI API | `./run_experiment_add_culture.sh served-smoke` | API key |
| 6 | **Second survey** — SubPOP-Eval, the General Social Survey questions | `./run_experiment_add_culture.sh gss` | CUDA GPU, SubPOP tables |

```bash
./run_experiment.sh archived --questions all
./run_experiment.sh verify && ./run_experiment.sh test && ./run_experiment.sh lint

./scripts/download_model.sh
./run_experiment.sh fresh --model models/mixtral-8x7b-v0.1.Q4_K_M.gguf --mode all
./run_experiment.sh compare --question d_happy

./run_experiment_add_culture.sh adapters
./run_experiment_add_culture.sh sweep --models all --cultures german spanish-mx \
                                      --questions all --replicates 3
./run_experiment_add_culture.sh sweep --models qwen3_vl_2b --cultures global
./run_experiment_add_culture.sh sweep --models qwen3_vl_2b --cultures subpop
./run_experiment_add_culture.sh compare

./run_experiment_base_models.sh run --models all --replicates 3
./run_experiment_base_models.sh summary

./run_experiment_add_culture.sh gss-stage
./run_experiment_add_culture.sh gss

./run_reports.sh
```

`sweep` drives one model, culture and question per invocation, skips completed
runs and logs one file each, so a failing run never takes the grid with it;
detach it with `screen`. `--replicates N` repeats every cell under its own seed
stream into `rep<k>/` directories, resampling full answers alone. `--cultures
global` is the distribution-matched arm, staged from
`checkpoints/global/<model>/distributional`, and `--cultures subpop` the
subgroup-matched arm, staged from `checkpoints/subpop/<model>/subpop`; both are
named explicitly.

Experiment 6 scores the as-released and the subgroup-matched variant of every local
model on SubPOP-Eval: 133 questions of the 2022 General Social Survey, each put to the
22 United States subgroups SubPOP is trained on, in SubPOP's own prompt and read as
next-token probabilities. `gss-stage` copies `subpop_eval.jsonl` and
`steering_prompts.json` from the training repository into `upstream/subpop/` and checks
their pinned hashes (`--download` fetches them, with access to the gated
`jjssuh/subpop`). `gss` writes `outputs/culture/<model>/<arm>/gss/`, one process per
model and arm, and `notebooks/population_fidelity_gss.ipynb` scores the runs.

Experiment 5 needs `OPENAI_API_KEY` and one model id per served model in `.env`
(see `.env.example`); naming a served model is what starts a billable run.

## Artifacts

Tables land in `outputs/`, plates in `figures/`, both under
`<source>/<question>/`. The notebooks in `notebooks/` redraw the population
plates and write the population tables; `./run_reports.sh` writes the paper's
table and figure set.

## Dataset

The dataset is on Hugging Face as
[TowardsSociallyGroundedAISafety](https://huggingface.co/datasets/MInDS-lab-UTFPR/TowardsSociallyGroundedAISafety).
It is gated: request access on its page, then log in with the approved account
(`hf auth login`) before `pull`. It holds the derived tables under `outputs/`, the
raw per-prompt records as parquet, and the upstream subset. The cell-size and
bootstrap tables are newer than the release and are only in this repository.

```bash
uv run --no-sync python -m machine_bias_reproduction hub status
uv run --no-sync python -m machine_bias_reproduction hub pull
rsync -a hub/downloads/data/ outputs/
```

The survey data are the World Values Survey's, and the replication package terms
govern their reuse. SubPOP-Eval derives from NORC's General Social Survey 2022; it is
gated under CC-BY-NC-SA-4.0 and is never redistributed here.

## Adapters

The fine-tuned adapters are trained in
[CultureFinetuneSteerMLLM](https://github.com/neemiasbsilva/CultureFinetuneSteerMLLM).
Some of them are on Hugging Face, in
[Culture-Steering-MLLM-Collection](https://huggingface.co/MInDS-lab-UTFPR/Culture-Steering-MLLM-Collection):
the German and Mexican adapters of Gemma-4-31B, Gemma-4-E4B and Qwen3-VL-8B, and
the SimLLCultureDist adapter of Qwen3-VL-2B. The other adapters of the paper,
including every SubPOP one, are not there and have to be trained.

## Citation

```bibtex
@inproceedings{dasilva2027population,
  title     = {Population Fidelity: Evaluating Population Representativeness in {LLM}s},
  author    = {da Silva, Neemias B. and Lukk, Martin and Sutani, Ali and
               Moturu, Abhishek and Yang, Harris and Silver, Daniel and
               Ratto, Matt and Silva, Thiago H.},
  booktitle = {The Fifteenth International Conference on Learning Representations},
  year      = {2027},
  url       = {https://arxiv.org/abs/2609.36253}
}
```
