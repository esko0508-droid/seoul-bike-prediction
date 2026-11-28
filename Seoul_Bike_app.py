import datetime
import joblib
import pandas as pd

# 저장된 모델 불러오기
model = joblib.load("model.joblib")


def get_season(month: int) -> str:
    if month in [3, 4, 5]:
        return "Spring"
    elif month in [6, 7, 8]:
        return "Summer"
    elif month in [9, 10, 11]:
        return "Autumn"
    else:
        return "Winter"


def get_user_input() -> dict:
    print("\n--- 조건 입력 ---")
    date_str = input("날짜 입력 (예: 2026-11-28): ").strip()
    dt = datetime.datetime.strptime(date_str, "%Y-%m-%d")

    hour = int(input("시간 입력 (0 ~ 23): "))
    temp = float(input("기온 입력 (°C, 예: 15.5): "))
    humidity = float(input("습도 입력 (%, 예: 50): "))
    wind = float(input("풍속 입력 (m/s, 예: 1.5): "))
    rainfall = float(input("강수량 입력 (mm, 비 안 오면 0): "))
    snowfall = float(input("적설량 입력 (cm, 눈 안 오면 0): "))
    is_holiday = input("공휴일 여부 (y/n): ").strip().lower()

    day_of_week = dt.weekday()  # 0: 월 ~ 6: 일
    return {
        "Hour": hour,
        "Temperature(°C)": temp,
        "Humidity(%)": humidity,
        "Wind speed (m/s)": wind,
        "Rainfall(mm)": rainfall,
        "Snowfall (cm)": snowfall,
        "Seasons": get_season(dt.month),
        "Holiday": "Holiday" if is_holiday == "y" else "No Holiday",
        "Functioning Day": "Yes",
        "Month": dt.month,
        "DayOfWeek": day_of_week,
        "IsWeekend": 1 if day_of_week >= 5 else 0,
    }


def predict_demand(data: dict) -> int:
    input_df = pd.DataFrame([data])
    pred = model.predict(input_df)[0]
    return max(0, int(round(pred)))


def feature_1_predict():
    print("\n[기능 1] 시간대·날씨별 따릉이 예상 대여량 조회")
    data = get_user_input()
    predicted = predict_demand(data)
    print(f"\n=> 예상 따릉이 대여량: 약 {predicted:,}대")


def main():
    while True:
        print("\n========================================")
        print("   서울시 따릉이 수요 예측 서비스 (CLI)  ")
        print("========================================")
        print("1. 시간대·날씨별 예상 대여량 조회")
        print("0. 종료")

        choice = input("\n메뉴 선택: ").strip()
        if choice == "1":
            feature_1_predict()
        elif choice == "0":
            print("프로그램을 종료합니다.")
            break
        else:
            print("올바른 번호를 입력해 주세요.")


if __name__ == "__main__":
    main()