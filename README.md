# Diabetes Risk Prediction

Udacity Deep Learning nanodegree project 1. A PyTorch neural network-based diabetes risk prediction model using real CDC health survey data.

## The problem

Work with a dataset containing 21 diverse health and lifestyle features (including age, BMI, blood pressure, smoking status, physical activity, and medical history) to predict diabetes risk.
- Apply fundamental deep learning concepts.
- Design a multi-layer perceptron (MLP) architecture.
- Implement proper data preprocessing for mixed data types.
- Select appropriate evaluation metrics that prioritize clinical relevance over raw accuracy. 
- Outuput a trained PyTorch model with a comprehensive evaluation report.

## Data

The [CDC Diabetes Health Indicators](https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset) dataset, from the BRFSS telephone survey. This project uses a balanced subset:

- 50,000 people, half of them with prediabetes or diabetes
- 21 features, such as blood pressure, BMI, age, general health and physical activity
- Stratified split: 60% training, 20% validation, 20% test

## Results

Measured on the 10,000 test rows:

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Baseline: two hidden layers (64, 32) | 0.726 | 0.717 | 0.748 | 0.732 |
| Combined: one hidden layer (64), dropout 0.3, learning rate 0.0001 | 0.762 | 0.734 | 0.821 | 0.775 |
| **Combined, decision threshold 0.30** | 0.730 | 0.664 | **0.932** | 0.776 |

- **The baseline overfits.** Its validation loss rises while its training loss keeps falling. A smaller network with
  dropout and a lower learning rate narrows the gap between training and validation loss from 0.130 to 0.004.
- **The lower threshold finds more diabetics.** It was chosen on the validation set, as the one with the highest recall
  at a precision of at least 0.65. Recall rises from 0.821 to 0.932, and precision falls from 0.734 to 0.664.

### Limitations

- Half of the people in this subset have prediabetes or diabetes, against about 14% in the original data. With fewer
  positive cases, precision would be clearly lower than shown here.
- The survey answers are self-reported.

## Credits

- Project brief and notebook template: [Udacity](https://www.udacity.com/) Deep Learning Nanodegree
- Data: CDC Behavioral Risk Factor Surveillance System, prepared by Alex Teboul on Kaggle

## License

The code in this repository is under the [MIT License](LICENSE). It does not cover Udacity's notebook template or the
dataset.
