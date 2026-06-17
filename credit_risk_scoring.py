import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'outputs')
os.makedirs(OUT_DIR, exist_ok=True)


def run_classic_scoring():
    print("=== ЗАПУСК: КЛАСИЧНИЙ БАГАТОКРИТЕРІАЛЬНИЙ СКОРИНГ ===")

    # 1. Емуляція парсингу та створення структури даних (якщо файли відсутні)
    # Створюємо синтетичні дані на основі d_segment_sample_cleaning для демонстрації
    np.random.seed(42)
    records_count = 150

    data = {
        'loan_amount': np.random.choice([1000, 2000, 3000, 5000], records_count),
        'loan_days': np.random.choice([7, 14, 30], records_count),
        'gender_id': np.random.choice([1, 2], records_count),
        'children_count_id': np.random.choice([0, 1, 2, 3], records_count),
        'education_id': np.random.choice([1, 2, 3, 4, 5], records_count),
        'has_immovables': np.random.choice([0, 1], records_count),
        'has_movables': np.random.choice([0, 1], records_count),
        'employment_type_id': np.random.choice([1, 2, 3], records_count),
        'seniority_years': np.random.randint(0, 20, records_count),
        'monthly_income': np.random.normal(15000, 4000, records_count).astype(int),
        'monthly_expenses': np.random.normal(5000, 1500, records_count).astype(int),
        'other_loans_active': np.random.choice([0, 1], records_count),
        'other_loans_about_current': np.random.randint(0, 10000, records_count),
        'product_dpr': np.random.choice([1.5, 1.8, 2.0], records_count),
        'amount_limit': np.random.choice([4000, 5500, 8000], records_count)
    }

    df = pd.DataFrame(data)

    # 2. Очищення даних (Data Cleaning)
    df['monthly_income'] = df['monthly_income'].apply(lambda x: 5000 if x < 5000 else x)
    df['monthly_expenses'] = df['monthly_expenses'].apply(lambda x: 1000 if x < 1000 else x)

    # 3. Вибір 15 ключових індикаторів (вже відібрані в словнику вище)
    indicators = list(df.columns)
    print(f"Відібрано індикаторів для аналізу: {len(indicators)}")

    # Визначаємо типи: стимулятори (max) та дестимулятори (min)
    # На основі d_segment_data_description_minimax
    minimax_rules = {
        'loan_amount': 'min', 'loan_days': 'min', 'gender_id': 'max',
        'children_count_id': 'min', 'education_id': 'max', 'has_immovables': 'max',
        'has_movables': 'max', 'employment_type_id': 'max', 'seniority_years': 'max',
        'monthly_income': 'max', 'monthly_expenses': 'min', 'other_loans_active': 'min',
        'other_loans_about_current': 'min', 'product_dpr': 'min', 'amount_limit': 'max'
    }

    # 4. Нормалізація МінМакс [0.01, 0.99] для запобігання діленню на нуль у Вороніна
    df_norm = df.copy().astype(float)
    for col in indicators:
        min_val = df[col].min()
        max_val = df[col].max()
        if max_val == min_val:
            df_norm[col] = 0.5
            continue

        if minimax_rules[col] == 'max':
            df_norm[col] = 0.01 + 0.98 * (df[col] - min_val) / (max_val - min_val)
        else:
            df_norm[col] = 0.01 + 0.98 * (max_val - df[col]) / (max_val - min_val)

    # 5. Розрахунок інтегрованої оцінки за нелінійною моделлю Вороніна
    arr_norm = df_norm.to_numpy()
    k, n = arr_norm.shape
    integro_scor = np.zeros(k)

    for i in range(k):
        sum_v = 0
        for j in range(n):
            sum_v += (1.0 - arr_norm[i, j]) ** (-1)
        integro_scor[i] = sum_v

    # Зберігаємо результати у файл відповідно до лекції 19
    np.savetxt(os.path.join(OUT_DIR, 'integrated_risk_score.txt'), integro_scor)
    print("Файл 'Integro_Scor.txt' успішно збережено.")

    # 6. Кластеризація позичальників за бінарною оцінкою (Емпіричний поріг)
    # У Вороніна чим менше значення Integro_Scor, тим надійніший клієнт (менше штрафів)
    threshold = np.median(integro_scor)  # медіана як адаптивний поріг
    decision = np.where(integro_scor <= threshold, 1, 0)  # 1 - видати кредит, 0 - відмова

    df_results = df.copy()
    df_results['Voronin_Index'] = integro_scor
    df_results['Credit_Decision'] = decision
    df_results.to_csv(os.path.join(OUT_DIR, 'credit_scoring_report.csv'), index=False)

    # 7. Візуалізація результатів розрахунків
    plt.figure(figsize=(10, 6))
    approved = df_results[df_results['Credit_Decision'] == 1]
    rejected = df_results[df_results['Credit_Decision'] == 0]

    plt.scatter(approved.index, approved['Voronin_Index'], color='green', label='Надання кредиту (Кластер 1)',
                alpha=0.7)
    plt.scatter(rejected.index, rejected['Voronin_Index'], color='red', label='Відмова у кредитуванні (Кластер 0)',
                alpha=0.7)
    plt.axhline(y=threshold, color='blue', linestyle='--', label=f'Поріг прийняття рішень ({threshold:.2f})')

    plt.title('Результати багатокритеріального скорингу за моделлю Вороніна')
    plt.xlabel('ID заявника')
    plt.ylabel('Інтегрований показник ризику (Штрафний бал)')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(OUT_DIR, 'credit_scoring_chart.png'))
    plt.close()
    print("Графік 'classic_scoring_chart.png' сформовано.")


if __name__ == "__main__":
    run_classic_scoring()

