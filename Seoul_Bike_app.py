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


def feature_2_congestion():
    print("\n[기능 2] 따릉이 대여 혼잡도 및 이용 추천 등급 진단")
    data = get_user_input()
    predicted = predict_demand(data)

    # 실제 데이터 분포(사분위수) 기반 혼잡도 등급 분류
    if predicted < 300:
        grade = "여유"
        desc = "대여소에 자전거가 충분할 가능성이 높습니다."
    elif predicted < 700:
        grade = "보통"
        desc = "평소 수준의 수요입니다. 무난하게 대여할 수 있습니다."
    elif predicted < 1200:
        grade = "혼잡"
        desc = "이용자가 많은 시간대입니다. 인기 대여소는 자전거가 부족할 수 있습니다."
    else:
        grade = "매우 혼잡"
        desc = "피크 시간대입니다. 앱에서 잔여 자전거를 미리 확인하고 이동하세요."

    # 기상 조건 기반 안전/추천 안내
    warnings = []
    if data["Rainfall(mm)"] > 0:
        warnings.append("비가 내리고 있어 노면이 미끄럽습니다. 대중교통 이용을 권장합니다.")
    if data["Snowfall (cm)"] > 0:
        warnings.append("눈이 쌓여 있어 안전사고 위험이 높습니다. 탑승을 자제하세요.")
    if data["Temperature(°C)"] <= 0:
        warnings.append("영하권 날씨입니다. 방한 장갑과 보온 장비를 챙기세요.")
    elif data["Temperature(°C)"] >= 30:
        warnings.append("폭염 주의: 수분 섭취에 유의하세요.")

    print("\n--- 진단 결과 ---")
    print(f"예상 대여량 : 약 {predicted:,}대")
    print(f"혼잡도 등급 : [{grade}] - {desc}")
    if warnings:
        print("안전 안내   :")
        for w in warnings:
            print(f"  * {w}")
    else:
        print("안전 안내   : 자전거 타기에 쾌적한 날씨입니다!")


def main():
    while True:
        print("\n========================================")
        print("   서울시 따릉이 수요 예측 서비스 (CLI)  ")
        print("========================================")
        print("1. 시간대·날씨별 예상 대여량 조회")
        print("2. 대여 혼잡도 및 이용 추천 등급 진단")
        print("0. 종료")

        choice = input("\n메뉴 선택: ").strip()
        if choice == "1":
            feature_1_predict()
        elif choice == "2":
            feature_2_congestion()
        elif choice == "0":
            print("프로그램을 종료합니다.")
            break
        else:
            print("올바른 번호를 입력해 주세요.")


if __name__ == "__main__":
    main()