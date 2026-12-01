import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

# 1. Навчальний набір даних (синтетичні звернення громадян з ПР-2)
train_data = [
    ("На перехресті зіткнулися два авто, правий ряд перекритий", "ДТП"),
    ("Лобове зіткнення машин біля мосту, потрібна швидка", "ДТП"),
    ("Аварія на проспекті, розбиті бампери, рух заблоковано", "ДТП"),
    ("Автомобіль врізався у відбійник на слизькій дорозі", "ДТП"),
    ("ДТП за участю маршрутки та легковика", "ДТП"),
    ("Сильний затор на в'їзді в центр, машини майже стоять", "Затор"),
    ("Тягучка на три кілометри через годину пік", "Затор"),
    ("Величезне скупчення транспорту біля вокзалу, швидкість 5 км/год", "Затор"),
    ("Рух паралізовано на кільцевій дорозі", "Затор"),
    ("Затор на мосту, проїзд дуже повільний", "Затор"),
    ("Не працює світлофор на пішохідному переході", "Несправність світлофора"),
    ("Світлофор блимає жовтим і не перемикається", "Несправність світлофора"),
    ("Повністю погас світлофор на великому перехресті", "Несправність світлофора"),
    ("Зламався світлофор, горить одночасно червоний і зелений", "Несправність світлофора"),
    ("Відсутнє живлення світлофора на вулиці Садовій", "Несправність світлофора"),
    ("Глибока яма посеред смуги, можна пошкодити колесо", "Пошкодження дороги"),
    ("Провалився асфальт біля люка", "Пошкодження дороги"),
    ("Відкритий каналізаційний люк на проїжджій частині", "Пошкодження дороги"),
    ("Велика вибоїна після дощу на повороті", "Пошкодження дороги"),
    ("Пошкоджене дорожнє покриття та знесений знак", "Пошкодження дороги"),
]

df_train = pd.DataFrame(train_data, columns=["user_text", "event_type"])

# 2. Створення та навчання ML-моделі класифікації тексту
model = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1, 2))),
    ("clf", LogisticRegression(C=5.0, random_state=42))
])
model.fit(df_train["user_text"], df_train["event_type"])

# 3. Прототип гібридного компонента ШІ (ML + правила критичності + DP-04)
def analyze_city_event(event: dict) -> dict:
    text = event.get("user_text", "") or ""
    speed = event.get("traffic_speed", 50.0)
    weather = event.get("weather_code", 0)  # 0 - ясно, 1 - дощ, 2 - злива/туман
    cam_alert = event.get("camera_alert", 0)

    # Передбачення класу та впевненості
    if text.strip():
        probs = model.predict_proba([text])[0]
        max_idx = probs.argmax()
        event_type = model.classes_[max_idx]
        confidence = round(float(probs[max_idx]), 2)
    else:
        event_type = "Невизначено"
        confidence = 0.0

    # Коригування впевненості при підтвердженні з дорожньої камери
    if cam_alert == 1 and event_type == "ДТП":
        confidence = min(0.99, round(confidence + 0.35, 2))

    # Правила визначення критичності (event_priority)
    if event_type == "ДТП" and (speed < 20 or cam_alert == 1):
        priority = "Критичний"
    elif event_type in ["Несправність світлофора", "ДТП"] or (speed < 15 and weather == 2):
        priority = "Середній"
    else:
        priority = "Низький"

    # Логіка Decision Point DP-04 (поріг впевненості)
    if confidence >= 0.75:
        dp04_action = "Автоматично підтвердити (передати в DP-05)"
    elif confidence >= 0.45:
        dp04_action = "Передати оператору на перевірку"
    else:
        dp04_action = "Низька впевненість -> ручна перевірка оператором"

    return {
        "event_type": event_type,
        "event_priority": priority,
        "confidence_score": confidence,
        "dp04_decision": dp04_action
    }

# 4. Тестові приклади (6 сценаріїв)
test_cases = [
    {
        "id": 1,
        "input": {"user_text": "Зіткнулися два авто на перехресті, рух перекрито", "traffic_speed": 10.0, "weather_code": 1, "camera_alert": 1},
        "expected": "Тип: ДТП | Критичність: Критичний | Автопідтвердження"
    },
    {
        "id": 2,
        "input": {"user_text": "Величезний затор на проспекті, машини ледь їдуть", "traffic_speed": 8.5, "weather_code": 0, "camera_alert": 0},
        "expected": "Тип: Затор | Критичність: Низький | Автопідтвердження"
    },
    {
        "id": 3,
        "input": {"user_text": "На перехресті повністю не працює світлофор", "traffic_speed": 32.0, "weather_code": 2, "camera_alert": 0},
        "expected": "Тип: Несправність світлофора | Критичність: Середній | Автопідтвердження"
    },
    {
        "id": 4,
        "input": {"user_text": "Глибока яма та відкритий люк біля узбіччя", "traffic_speed": 45.0, "weather_code": 0, "camera_alert": 0},
        "expected": "Тип: Пошкодження дороги | Критичність: Низький | Автопідтвердження"
    },
    {
        "id": 5,
        "input": {"user_text": "Щось дивне відбувається біля парку, багато машин", "traffic_speed": 25.0, "weather_code": 2, "camera_alert": 0},
        "expected": "Низька впевненість -> передача оператору"
    },
    {
        "id": 6,
        "input": {"user_text": "Аварія на мосту, зіткнення авто під час зливи", "traffic_speed": 12.0, "weather_code": 2, "camera_alert": 0},
        "expected": "Тип: ДТП | Критичність: Критичний | Перевірка оператором (через відсутність підтвердження камери)"
    }
]

# Запуск тестування та виведення результатів
results_table = []
for case in test_cases:
    res = analyze_city_event(case["input"])
    results_table.append({
        "Тест №": case["id"],
        "Вхідні дані": str(case["input"]),
        "Очікуваний результат": case["expected"],
        "Отриманий результат": f"Тип: {res['event_type']} | Критичність: {res['event_priority']} | Conf: {res['confidence_score']} ({res['dp04_decision']})"
    })

df_results = pd.DataFrame(results_table)
display(df_results)