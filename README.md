# Speech Emotion Recognition with Wav2Vec2 and a Transformer Classifier

An experimental **speech emotion recognition (SER)** project combining Wav2Vec2 audio representations with a PyTorch Transformer classifier. The repository includes scripts and generated artifacts for preparing audio metadata, extracting features, training, and evaluating a model.

This is a research/learning project. Emotion labels are subjective annotations and model outputs should not be treated as reliable assessments of a speaker's internal state.

## Datasets

The preprocessing script expects these datasets to be downloaded separately and placed in the corresponding directories:

- RAVDESS
- CREMA-D
- TESS
- SAVEE

The expected paths are configured near the top of `scripts/preprocess.py`. Review those constants and adjust them to your local dataset locations before running the pipeline. Follow each dataset provider's licensing and access terms.

## Pipeline

The scripts actually present in `scripts/` are:

| Script | Purpose |
| --- | --- |
| `preprocess.py` | Reads dataset audio folder structures and writes combined emotion/path metadata. |
| `wav2vec_feature_extraction.py` | Extracts Wav2Vec2 representations from the preprocessed audio paths. |
| `train_emotion_classifier.py` | Trains the Transformer classifier and evaluates the test split, including a confusion matrix. |
| `train_emotion_classifier_transformer_based.py` | An additional Transformer training implementation. |

The repository does **not** currently contain the `extract_features.py` or `evaluate_model.py` filenames used in some earlier documentation.

## Requirements

The scripts use Python packages including:

- PyTorch
- Transformers
- Librosa
- Pandas
- scikit-learn
- Matplotlib
- Seaborn
- tqdm

Install the main dependencies:

```bash
python -m pip install torch transformers librosa pandas scikit-learn matplotlib seaborn tqdm
```

Use a Python/PyTorch combination compatible with your operating system and hardware. GPU acceleration is optional but may substantially reduce feature-extraction and training time.

## Run the available pipeline

The scripts use paths relative to the **current working directory**. Run them from the `scripts/` directory so their `../` paths resolve to the repository root:

```bash
cd scripts
python preprocess.py
python wav2vec_feature_extraction.py
python train_emotion_classifier.py
```

The preprocessing script writes `Preprocessed Data/combined_emotions.csv`. Feature extraction writes the Wav2Vec2 feature CSV under `Extracted Features/`. The training script reads that feature file and writes model/log/result artifacts to the repository's output directories.

Before running, verify that the folder names and dataset paths in the scripts match your local setup. The datasets themselves are not bundled with this repository.

## Existing artifacts

The repository contains previously generated files under `Preprocessed Data/`, `Extracted Features/`, `models/`, `logs/`, and `results/`. These are historical artifacts and are not proof that the workflow will reproduce the same results on a fresh machine.

## Limitations

- Dataset labels and class balance affect the model's reported metrics.
- Speaker overlap or recording-source differences can inflate evaluation results if splits are not designed carefully.
- Performance on these datasets does not establish generalization to arbitrary speakers, languages, microphones, or real-world environments.
- Do not use the model for clinical, employment, disciplinary, or other high-stakes decisions.

## Research use

Use the project for experimentation with speech representations and downstream classification. Report the dataset versions, split strategy, preprocessing, and evaluation metrics when presenting results.
