## Algerian Administrative Documents: Retrieval-Augmented Question Answering (RAG)

NLP term project. An assistant that answers questions about Algerian administrative
texts, written in Modern Standard Arabic or Algerian Arabic (Darija), by **retrieving the relevant passage and
answering only from it**, with the source shown and a check that numbers, durations and amounts are not invented.

## Design choices
- **No training or fine-tuning.** All models are used as released: a pre-trained multilingual embedding model
  for retrieval and a pre-trained chat LLM for answering (prompting only). Decision taken after the course
  instructor's feedback.
- **Retrieve first, answer from the source.** The LLM sees only the retrieved passage(s) and must abstain
  ("لا أجد الجواب في النصوص") when the answer is missing.
- **Faithfulness check.** `arag/checker.py` flags numbers in the answer that are not in the source
  (digits and Arabic number words such as "شهرين", "خمسة عشر").

## Research questions
1. Do retrievers keep their quality when the same question is asked in Darija instead of MSA?
2. Does RAG reduce invented details compared with the LLM alone?
3. How many retrieved passages (k) are best for faithful answers?

## Repository layout
```
src/arag/        retrieval (BM25, dense), prompts, LLM wrapper, pipeline, number checker, metrics
scripts/         eval_retrieval.py, run_generation.py, eval_faithfulness.py, demo_gradio.py
data/            data format description + tiny demo set (data/sample)
tests/           unit tests (pytest)
results/         output tables (generated)
```

## Quick start (local)
```bash
git clone https://github.com/<your-username>/algerian-admin-rag.git
cd algerian-admin-rag
pip install -r requirements.txt
pytest -q                               # tests (no GPU needed)
python scripts/eval_retrieval.py        # BM25 baseline only (no downloads)
```

## Quick start (Google Colab, T4 GPU)
Colab cannot take a zip upload easily, so clone the repository instead:
```python
!git clone https://github.com/<your-username>/algerian-admin-rag.git
%cd algerian-admin-rag
!pip install -q -r requirements.txt
!python scripts/eval_retrieval.py --dense          # BM25 vs BGE-M3
!python scripts/run_generation.py --retriever dense   # LLM alone vs RAG (k=1,2,3)
!python scripts/eval_faithfulness.py results/generation_results.csv
```
Ask a single question in Python:
```python
import sys; sys.path.insert(0, "src")
from arag.data import load_passages
from arag.retrieval import DenseRetriever
from arag.generation import LLM
from arag.pipeline import RAGPipeline
pipe = RAGPipeline(DenseRetriever(load_passages("data/sample/passages.csv")), LLM())
print(pipe.answer("كم مدة الاعتراض على القرار الإداري؟", k=1))
```

## Using your own data
1. Put passages in `data/<name>/passages.csv` and questions in `data/<name>/questions.csv`
   (format in `data/README.md`).
2. Run the scripts with `--passages` and `--questions` pointing to those files.
3. Fill the `human_label` column in `results/generation_results.csv` (correct / wrong / abstained) for the
   rows you evaluate by hand, then run `scripts/eval_faithfulness.py`.

## Experiments
| Experiment | Command | Output |
|---|---|---|
| Retrieval: BM25 vs dense, MSA vs Darija | `scripts/eval_retrieval.py --dense` | `results/retrieval_results.csv` |
| Answers: LLM alone vs RAG (k = 1, 2, 3) | `scripts/run_generation.py` | `results/generation_results.csv` |
| Summary: abstention, number alarms, accuracy | `scripts/eval_faithfulness.py` | printed table |

Results table (to be filled with real-corpus numbers; the demo set is far too small to report):

| Setting | Recall@1 | Recall@3 | MRR | Human accuracy | Number alarms |
|---|---|---|---|---|---|
| BM25 | TBD | TBD | TBD | – | – |
| Dense (BGE-M3) | TBD | TBD | TBD | – | – |
| LLM alone | – | – | – | TBD | TBD |
| RAG k=1 | – | – | – | TBD | TBD |

## Known limitations
- The number checker only compares quantities; it cannot detect other kinds of meaning errors.
- Small LLMs can still ignore instructions (for example, they may not cite the passage id), so sources are
  attached programmatically.
- BM25 fails when the question and the passage use different words ("الاعتراض" vs "طعن"); see
  `tests/test_retrieval_metrics.py`.
- Legal texts change. Record the collection date of every document.

## Reproducibility
Fixed prompts in `src/arag/prompts.py`, greedy decoding (no sampling), pinned library versions in the final
release (`pip freeze`), and run metadata saved next to each results file.

## License
Code: MIT (see `LICENSE`). Data: check the terms of use of each source before redistribution.
