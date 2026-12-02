# housing-price-prediction
Housing price prediction using random Forest
# Housing Price Prediction with Random Forest

A machine learning project built in Python to explore residential property data, prevent overfitting, and predict house prices using a **Random Forest Regressor**.

## Project Overview
This project demonstrates a complete supervised machine learning workflow:
- Exploring housing features and target sale prices
- Splitting the dataset into training and validation subsets
- Comparing tree depth parameters to balance underfitting and overfitting
- Training a `RandomForestRegressor` model and evaluating accuracy via Mean Absolute Error (MAE)

## Technologies Used
- **Language:** Python
- **Libraries:** pandas, scikit-learn (`DecisionTreeRegressor`, `RandomForestRegressor`, `train_test_split`, `mean_absolute_error`)

## Key Findings
- Controlling decision tree depth significantly reduces overfitting on unseen validation data.
- Combining multiple decision trees via Random Forest improves prediction stability and lowers validation error compared to a single tree.

## Future Improvements
- Adding feature engineering and handling missing values with imputation pipelines.
- Exploring gradient boosting models and connecting ML workflows to intelligent robotics and automation systems.
-
