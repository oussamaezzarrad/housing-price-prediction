import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

# 1. بيانات تجريبية للمنازل (المساحة، عدد الغرف، سنة البناء، السعر)
data = {
    "LotArea": [8450, 9600, 11250, 9550, 14260, 14115, 10084, 10382, 6120, 7420],
    "BedroomAbvGr": [3, 3, 3, 3, 4, 1, 3, 3, 2, 2],
    "YearBuilt": [2003, 1976, 2001, 1915, 2000, 1993, 2004, 1973, 1931, 1939],
    "FullBath": [2, 2, 2, 1, 2, 1, 2, 2, 1, 1],
    "SalePrice": [208500, 181500, 223500, 140000, 250000, 143000, 307000, 200000, 129900, 118000]
}

df = pd.DataFrame(data)

# 2. تحديد المدخلات (Features) والهدف (Target)
features = ["LotArea", "BedroomAbvGr", "YearBuilt", "FullBath"]
X = df[features]
y = df["SalePrice"]

# 3. تقسيم البيانات للتدريب والاختبار
train_X, val_X, train_y, val_y = train_test_split(X, y, random_state=1)

# 4. بناء وتدريب نموذج Random Forest
model = RandomForestRegressor(n_estimators=100, random_state=1)
model.fit(train_X, train_y)

# 5. التوقع وحساب نسبة الخطأ
predictions = model.predict(val_X)
mae = mean_absolute_error(val_y, predictions)

print(f"Validation Mean Absolute Error: ${mae:,.2f}")
