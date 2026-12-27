# Food Delivery Time Prediction

Predicts food delivery time with machine learning regression models. Final project for the Machine Learning course at An-Najah University (May 2026).

## Team

Nour Aldahleh, Jana Ashqar, Donia Hammad

## Dataset

Food Delivery Times dataset from Kaggle: 1,000 records with distance, weather, traffic level, time of day, vehicle type, preparation time and courier experience. The target is `Delivery_Time_min`.

## Approach

- Explored the data with distribution, correlation and comparison plots.
- Filled missing values (mode for categorical, median for numerical).
- Encoded categorical features and scaled numerical ones.
- Split the data 80/20 and compared three models.
- Tuned the tree-based models with GridSearchCV (5-fold cross-validation).

## Results (test set)

| Model | R² | R² after tuning |
|---|---|---|
| Linear Regression | 0.826 | not tuned |
| Random Forest | 0.775 | 0.776 |
| Decision Tree | 0.456 | 0.672 |

Linear Regression performed best (MSE 77.91). Distance was the most important feature in the tuned Random Forest, followed by preparation time.

## Run

```bash
pip install pandas numpy matplotlib scikit-learn notebook
jupyter notebook
```

Place `Food_Delivery_Times.csv` in the same folder as the notebook, then open the notebook and run all cells.
