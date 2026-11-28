import os
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# 1. 데이터 불러오기 (특수기호 '°C' 에러 방지를 위해 ISO-8859-1 인코딩 지정)
df = pd.read_csv("SeoulBikeData.csv", encoding="ISO-8859-1")

# 2. 파생 컬럼 생성 (Date에서 월, 요일, 주말 여부 추출)
df["Date"] = pd.to_datetime(df["Date"], format="%d/%m/%Y")
df["Month"] = df["Date"].dt.month
df["DayOfWeek"] = df["Date"].dt.dayofweek  # 0: 월요일 ~ 6: 일요일
df["IsWeekend"] = (df["DayOfWeek"] >= 5).astype(int)

# 3. 불필요하거나 사용자가 입력하기 어려운 컬럼 삭제
drop_cols = [
    "Date",
    "Dew point temperature(°C)",  # 기온과 중복(다중공선성)
    "Solar Radiation (MJ/m2)",    # 일반 사용자가 알기 어려움
    "Visibility (10m)",           # 일반 사용자가 알기 어려움
]
df = df.drop(columns=drop_cols)

# 4. 입력 변수(X)와 타겟 변수(y) 분리
X = df.drop(columns=["Rented Bike Count"])
y = df["Rented Bike Count"]

# 5. 학습용(80%) / 테스트용(20%) 데이터 분리
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 6. 전처리 파이프라인 구성 (수치형 스케일링 + 범주형 원-핫 인코딩)
num_cols = [
    "Hour", "Temperature(°C)", "Humidity(%)", "Wind speed (m/s)",
    "Rainfall(mm)", "Snowfall (cm)", "Month", "DayOfWeek", "IsWeekend",
]
cat_cols = ["Seasons", "Holiday", "Functioning Day"]

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ]
)

# 7. 여러 회귀 알고리즘 비교 평가
models = {
    "LinearRegression": LinearRegression(),
    "Ridge": Ridge(alpha=1.0),
    "GradientBoosting": GradientBoostingRegressor(n_estimators=200, random_state=42),
    "RandomForest": RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1),
}

best_model = None
best_r2 = -np.inf
best_name = ""

print("=== 모델별 성능 비교 ===")
for name, regressor in models.items():
    pipe = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", regressor),
    ])
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)

    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = root_mean_squared_error(y_test, y_pred)
    print(f"{name:18s} | R2: {r2:.4f} | MAE: {mae:6.2f} | RMSE: {rmse:6.2f}")

    if r2 > best_r2:
        best_r2 = r2
        best_name = name
        best_model = pipe

print(f"\n최종 선정 모델: {best_name} (R2: {best_r2:.4f})")

# 8. 최종 모델 저장 (compress=3으로 GitHub 업로드 용량 제한 100MB 대비)
joblib.dump(best_model, "model.joblib", compress=3)
size_mb = os.path.getsize("model.joblib") / (1024 * 1024)
print(f"model.joblib 저장 완료! (파일 크기: {size_mb:.2f} MB)")