# Data format

Files are UTF-8 CSV.

## passages.csv
| column | meaning |
|---|---|
| `passage_id` | unique id, e.g. `p001` |
| `doc_id` | source document |
| `article` | article number |
| `text` | passage text |

## questions.csv
| column | meaning |
|---|---|
| `qid` | unique id |
| `question` | question text |
| `style` | `msa` or `darija` |
| `gold_passage_ids` | correct passage ids separated by `;`, empty if the passages do not answer it |

`sample/` is a small demo for checking that the code runs. Its passages are not verified official
texts, so its scores must not be reported as results.
