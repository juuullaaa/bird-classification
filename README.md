# Machine Learning Classification of Bird Ecological Groups
This project builds a multi-class machine learning classification model to predict bird ecological groups using skeletal bone measurements.The aim was to compare different machine learning algorithms and evaluate which model performs best on a small, imbalanced biological dataset.

---

## Dataset

The dataset contains measurements from 420 bird observations. Each row represents one bird, with skeletal measurements taken from different bones.

### Features

- `huml` – length of the humerus  
- `humw` – diameter of the humerus  
- `ulnal` – length of the ulna  
- `ulnaw` – diameter of the ulna  
- `feml` – length of the femur  
- `femw` – diameter of the femur  
- `tibl` – length of the tibiotarsus  
- `tibw` – diameter of the tibiotarsus  
- `tarl` – length of the tarsometatarsus  
- `tarw` – diameter of the tarsometatarsus  

### Target Variable

The target variable is `type`, representing the bird ecological group.

Classes include:

- `SW`
- `W`
- `T`
- `R`
- `P`
- `SO`

---

## Exploratory Data Analysis

EDA was performed to understand the dataset before modelling.

Key findings:

- The dataset contains a small proportion of missing values
- The class distribution is imbalanced
- Feature distributions are right-skewed
- Several features contain outliers
- Bone measurement features are strongly correlated
- Multicollinearity is present because larger birds tend to have larger measurements across multiple bones

---

## Preprocessing

The preprocessing pipeline included:

- Removing the `id` column because it is only an identifier
- Removing rows with missing values due to the very low percentage of missing data
- Encoding class labels using `LabelEncoder`
- Splitting the data into training and test sets using an 80/20 split
- Applying stratification to preserve class distribution
- Applying SMOTE to the training data only to handle class imbalance
- Standardising features using `StandardScaler`

SMOTE and scaling were applied only after the train-test split to avoid data leakage.

---

## Models

Three machine learning models were trained and compared:

- Random Forest
- XGBoost
- Support Vector Machine (SVM)

Hyperparameter tuning was performed using `GridSearchCV` with 5-fold cross-validation. The optimisation metric was macro F1-score, as it treats all classes equally and is suitable for imbalanced multi-class classification.

---

## Evaluation Metrics

Models were evaluated using:

- Precision
- Recall
- F1-score
- Macro F1-score
- ROC-AUC using One-vs-Rest strategy
- Log-loss
- Confusion matrix

---

## Results

### Random Forest

- Accuracy: ≈ 0.89
- Macro F1-score: ≈ 0.85
- ROC-AUC: ≈ 0.94
- Log-loss: ≈ 0.86

### XGBoost

- Accuracy: ≈ 0.83
- Macro F1-score: ≈ 0.80
- ROC-AUC: ≈ 0.97
- Log-loss: ≈ 0.44

### SVM

- Accuracy: ≈ 0.93
- Macro F1-score: ≈ 0.87
- ROC-AUC: ≈ 0.99
- Log-loss: ≈ 0.28

---

## Final Model

The Support Vector Machine (SVM) was selected as the final model. SVM achieved the best overall performance, with the highest accuracy, strongest macro F1-score, high ROC-AUC values, and the lowest log-loss. This suggests that it produced both accurate and confident predictions while handling the imbalanced class distribution more effectively than the other models.

---

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Imbalanced-learn
- Matplotlib
- Seaborn

---

## Project Structure

```text
BirdClassification.ipynb   # Full EDA, preprocessing, model training and evaluation
bird.csv                   # Dataset
