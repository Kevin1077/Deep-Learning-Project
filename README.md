Will it rain tomorrow?

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Kevin1077/Deep-Learning-Project/blob/main/Deep_Learning_Project.ipynb) · [View notebook](Deep_Learning_Project.ipynb) · [Download weather data](https://raw.githubusercontent.com/Kevin1077/Deep-Learning-Project/main/weatherAUS.csv)

This project uses an artificial neural network to predict whether it will rain the next day at a given Australian location. The model uses today's observations, including afternoon humidity, rainfall, wind direction and atmospheric pressure.

The base model detected **4,760 of 5,911 rainy days** in the test set. It also issued 3,784 false alarms. The experiments explore how changes to the network affect both missed rain and false alarms.

## Run in Google Colab

1. Open the notebook using the Colab badge above and run the imports.
2. Skip the Google Drive mount cell. Replace the cell that sets `file_path` and reads the CSV with the following code.

   ```python
   file_path = "https://raw.githubusercontent.com/Kevin1077/Deep-Learning-Project/main/weatherAUS.csv"
   df = pd.read_csv(file_path)
   ```

3. Run the remaining cells in order. Module 3 trains several networks, so this section takes the most time.
4. Download `module3_experiment_results.csv` and `rainfall_model.pkl` from the Colab Files panel before the runtime closes if you want to keep them.

The notebook uses Python, pandas, NumPy, Matplotlib, scikit-learn, TensorFlow/Keras and Joblib.

## Data and preprocessing

The [weatherAUS dataset](weatherAUS.csv) contains 145,460 observations and 23 columns. The target, `RainTomorrow`, is encoded as **0 for No** and **1 for Yes**.

After removing rows with missing values in selected columns, 134,590 observations remain. Only 21.96% have a positive label. Predicting No every time would achieve 78.04% accuracy while missing every rainy day. For this reason, the project prioritizes recall and reports precision alongside it.

| Split | Observations | Purpose |
|---|---:|---|
| Training | 86,137 | Learn model weights |
| Validation | 21,535 | Monitor loss and stop training |
| Test | 26,918 | Compare predictions with observed outcomes |

The notebook removes the date column and uses a stratified random split. It fills remaining gaps with training medians for numerical features and training modes for categorical features. Standardization and one-hot encoding produce 110 inputs per observation.

## Base model

| Component | Configuration |
|---|---|
| Hidden layers | 64 and 32 neurons with ReLU |
| Dropout | 30% after the first hidden layer and 20% after the second |
| Output | One sigmoid neuron with a 0.5 classification threshold |
| Training | Adam, binary cross-entropy and balanced class weights |
| Batch size | 32 |
| Early stopping | Up to 50 epochs, patience of 10 on validation loss, best weights restored |

## Results

Selected test results from the saved notebook run are shown below. Training again can produce slightly different scores.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Original base model | 81.67% | 55.71% | 80.53% | 65.86% | 0.8968 |
| One hidden layer (64) | 81.98% | 56.30% | 80.12% | 66.13% | **0.8993** |
| Increased neurons (128, 64) | 81.23% | 54.90% | **81.41%** | 65.58% | 0.8948 |
| Mean squared error | **82.20%** | **56.75%** | 79.70% | **66.29%** | 0.8972 |

The wider network detected a larger share of rainy days than the original base model, but its precision fell from 55.71% to 54.90%. The model trained with mean squared error had the highest accuracy and missed a larger share of rainy days.

### Weather patterns

- Rain followed 46.07% of rainy days and 15.08% of dry days.
- Average afternoon humidity was 68.76% before rainy days and 46.35% before dry days.
- Where sunshine readings were available, the average was 4.47 hours before rainy days and 8.57 hours before dry days.

### Evaluation limits

The random split mixes dates, so the scores do not establish performance on a later time period. The experiments also reuse the test set for comparison. A stronger follow-up would select the model on validation data and evaluate it once on a separate, later period.

## Saving and reloading the model

Module 5 saves the trained **original base model** with Joblib, reloads it and compares its predictions with the original predictions. Both achieved 81.67% accuracy and produced identical class labels on all 26,918 test observations.

The saved model expects the same 110 preprocessed features in the same order. The Joblib file does not include the preprocessing steps for raw CSV rows. Only load Joblib files from trusted sources.

## Contributors

| Team member | Contribution |
|---|---|
| Kevin Biju Kulangara | Data preparation, model persistence and GitHub integration |
| Sivaranj PS | Base neural network design and training |
| Saleem | Architecture, activation and loss function experiments |
| Sharon | Model evaluation, visualizations and interpretation |
