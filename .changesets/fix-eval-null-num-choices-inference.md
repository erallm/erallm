---
bump: patch
category: fixed
scopes: [eval]
breaking: false
---
Ignore null optional task-schema fields (`num_choices`, `choices`, `answer`, `instruction_id_list`, `kwargs`) during `erallm-eval` pack task inference so `num_choices: null` does not switch numeric GSM8K packs to MMLU grading.
