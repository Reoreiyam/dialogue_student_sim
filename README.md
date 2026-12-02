# Simulated Student in Dialogue

This code is associated with the paper <a href="https://arxiv.org/abs/2605.30051">Who Am I? History-Aware Profiles for Student Simulation in Tutoring Dialogues</a>, which is published at EMNLP 2026. We are at the stage to clean up and fully de-identified personal information in the data and we will release the data once it's finished. 

If you find this code useful, please cite us!
```
@misc{duan2026ihistoryawareprofilesstudent,
      title={Who Am I? History-Aware Profiles for Student Simulation in Tutoring Dialogues}, 
      author={Zhangqi Duan and Shuyan Huang and Alexander Scarlatos and Jaewook Lee and Simon Woodhead and Andrew Lan},
      year={2026},
      eprint={2605.30051},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2605.30051}, 
}
```


## Recreating Annotations

Annotate the data using OpenAI:
```
python -m sim_student.annotate --label acts               # Dialogue acts (for Acts metric)
python -m sim_student.annotate --label corr               # Correctness (for Correctness, Errors, and Knowledge Acquistion metrics)
python -m sim_student.annotate --label eedi_kcs           # Turn-level KCs
```

## Training Models for Automated Metrics

Many of our automated metrics rely on fine-tuned models that will make predictions on simulated student turns. Run the following to train these models.

### Dialouge Act Classifier (Acts Metric)
```
python -m sim_student.acts train --model_name acts-8b
```

## Student Simulation

The following trains/tests/evaluates the student models implemented in this repo.

### Fine-tuning methods

Train SFT and test/evaluate on validation set:
```
python -m sim_student.sft --model_name eedi-stud-sft-8b --input_type profile --ks_num
```

Train DPO and test/evaluate on validation set:
```
python -m sim_student.turn_dpo --pt_model_name eedi-stud-sft-8b --model_name eedi-stud-dpo-8b --input_type profile --ks_num
```

Train SFT on Profile Agent for Student Simulation on validation set:
```
python -m sim_student.profile_agent --model_name profile_8b --ks_num
```

Train GRPO on Profile Agent on validation set:
```
python -m sim_student.profile_grpo --pt_model_name profile_8b --model_name profile_grpo_8b --dialogue_model_name eedi-stud-dpo-8b --input_type profile --ks_num
```

Test and evaluate on test set
```
python -m sim_student.testing --student_model eedi-stud-dpo-8b --input_type profile --ks_num
```

## Tutoring Chat Log Dataset

The repository also includes a preparation script for the OSF Tutoring Chat
Log Dataset (ASSISTments/UPchieve-style data). Put the downloaded raw files in
`data/raw/tutoring_chat/`. The script joins the message, session, problem, and
sequence tables into the dialogue schema used by this package and creates
student-level train/validation/test splits:

```
python scripts/prepare_tutoring_chat_data.py
```

The source directory can also be specified explicitly:

```
python scripts/prepare_tutoring_chat_data.py --source data/raw/tutoring_chat
```

The resulting files are written to `data/annotated/tutoring_chat/`. Use
`--dataset tutoring_chat` with the training/testing commands. The large
`action_logs.csv` is used as auxiliary behavioral data. The preparation script
aggregates actions before each tutoring session into `action_features` and
stores them in the annotated CSVs; actions during the current problem are also
stored separately when they can be matched by IDs and timestamps. The raw
action rows are not appended to dialogue turns. If the file is stored
elsewhere, pass `--action-logs /path/to/action_logs.csv`.

The annotated `question` field is converted from the source HTML into readable
plain text while preserving paragraph and line-break structure. The original
HTML is retained separately in `question_html` for traceability and possible
reprocessing. Image alt text is represented as `[Image: ...]`; image files are
not embedded in the CSV.
