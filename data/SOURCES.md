# Sources

Nothing below is redistributed here. `src/fetch.py` downloads each file at the fixed revision and checks the weights against the published hash.

| What | Where (Hugging Face Hub) | Revision | Used for |
|---|---|---|---|
| 100B, first | `allegrolab/hubble-1b-100b_toks-perturbed-hf` | `9822cfc3` | main test, exploratory stage |
| 100B, second | `allegrolab/hubble-1b-100b_toks-interference_testset-hf` | `5582538d` | main test, exploratory stage |
| 500B | `allegrolab/hubble-1b-500b_toks-perturbed-hf` | `9add49d6` | main test |
| Standard 100B | `allegrolab/hubble-1b-100b_toks-standard-hf` | `a71c6dc8` | main test, exploratory stage |
| Standard 500B | `allegrolab/hubble-1b-500b_toks-standard-hf` | `550fbd32` | main test, exploratory stage |
| Books and passages only | `allegrolab/hubble-1b-100b_toks-interference_copyright-hf` | `fee5be0d` | exploratory stage |
| PopQA questions with their number of copies | `allegrolab/testset_popqa` (dataset) | `3ce3e170` | main test, exploratory stage |
| PIQA questions with their number of copies | `allegrolab/testset_piqa` (dataset) | `d9e66709` | main test, exploratory stage |
| HellaSwag, MMLU, WinoGrande, Wikipedia passages | `allegrolab/testset_hellaswag`, `testset_mmlu`, `testset_winogrande-mcq`, `passages_wikipedia` (datasets) | see `src/fetch.py` | exploratory stage |

Downloaded on 27 and 28 December 2026. The models are published under the Apache 2.0 licence.
