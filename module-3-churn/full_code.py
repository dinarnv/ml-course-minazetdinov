from IPython.display import display

# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import json
import time
import joblib

# Папки для сохранения результатов
Path('models').mkdir(exist_ok=True)
Path('examples').mkdir(exist_ok=True)

# Используем оригинальный CSV с Kaggle
path = Path('data/telco_churn.csv')
if not path.exists():
    raise FileNotFoundError('Скачайте датасет Kaggle и сохраните как data/telco_churn.csv')
df = pd.read_csv(path)
print(df.shape)
print(df.head())
# Количество и доля классов
print(df['Churn'].value_counts())
print(df['Churn'].value_counts(normalize=True).round(4))

# %%
# Общая информация о данных
print(df.head())
df.info()
print(df.describe())
# Пустые строки становятся пропущенными значениями
raw = df.copy()
raw['TotalCharges'] = pd.to_numeric(raw['TotalCharges'], errors='coerce')
print('Пропуски:')
print(raw.isna().sum())
# Кодируем целевую переменную
raw['Churn'] = raw['Churn'].map({'No': 0, 'Yes': 1})

# %%
# Шесть графиков для разведочного анализа
fig, ax = plt.subplots(2, 3, figsize=(19, 10))
sns.countplot(data=raw, x='Churn', ax=ax[0, 0])
ax[0, 0].set_title('Распределение классов')
# Срок обслуживания по классам
sns.histplot(data=raw, x='tenure', hue='Churn', bins=24, ax=ax[0, 1])
ax[0, 1].set_title('Срок обслуживания, мес.')
# Ежемесячная плата
sns.boxplot(data=raw, x='Churn', y='MonthlyCharges', ax=ax[0, 2])
ax[0, 2].set_title('Ежемесячная плата по классам')
# Корреляция числовых признаков
cols = ['tenure', 'MonthlyCharges', 'TotalCharges', 'SeniorCitizen', 'Churn']
sns.heatmap(raw[cols].corr(), annot=True, fmt='.2f', ax=ax[1, 0], cmap='coolwarm')
ax[1, 0].set_title('Корреляции')
# Доля ушедших по типу договора
raw.groupby('Contract')['Churn'].mean().plot.bar(ax=ax[1, 1])
ax[1, 1].set(title='Отток по договору', ylabel='Доля ушедших')
# Доля ушедших по типу интернета
raw.groupby('InternetService')['Churn'].mean().plot.bar(ax=ax[1, 2])
ax[1, 2].set(title='Отток по интернету', ylabel='Доля ушедших')
fig.tight_layout()
fig.savefig('examples/eda_plots.png', dpi=150, bbox_inches='tight')
plt.show()
# Отдельно показываем пропуски
missing = raw.isna().sum()
missing[missing > 0].plot.bar(title='Количество пропусков') if missing.sum() else print('Пропусков нет')
plt.tight_layout()
plt.savefig('examples/missing_values.png', dpi=150)
plt.show()

# %%
# Разделяем данные до расчёта параметров предобработки
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
X = raw.drop(columns=['customerID', 'Churn'])
y = raw['Churn'].astype(int)
X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)
# Медиана менее чувствительна к большим суммам платежей
fill_value = float(X_train_raw['TotalCharges'].median())
services = ['PhoneService', 'MultipleLines', 'OnlineSecurity', 'OnlineBackup',
            'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies']

def add_features(data, median):
    data = data.copy()
    # Заполняем пропуски и создаём четыре новых признака
    data['TotalCharges'] = pd.to_numeric(data['TotalCharges'], errors='coerce').fillna(median)
    data['TenureYears'] = data['tenure'] / 12
    data['AvgMonthlyCharge'] = data['TotalCharges'] / (data['tenure'] + 1)
    data['IsNewClient'] = (data['tenure'] <= 6).astype(int)
    data['HasMultipleServices'] = (data[services] == 'Yes').sum(axis=1)
    return data

X_train = add_features(X_train_raw, fill_value)
X_test = add_features(X_test_raw, fill_value)
# Сохраняем кодировщики для будущих предсказаний
label_encoders = {}
for col in X_train.select_dtypes(include=['object', 'string', 'category']).columns:
    encoder = LabelEncoder()
    X_train[col] = encoder.fit_transform(X_train[col].astype(str))
    # Неизвестную категорию обозначаем -1
    mapping = dict(zip(encoder.classes_, encoder.transform(encoder.classes_)))
    X_test[col] = X_test[col].astype(str).map(mapping).fillna(-1).astype(int)
    label_encoders[col] = encoder
# Масштабируем только непрерывные числовые признаки
scale_cols = ['tenure', 'MonthlyCharges', 'TotalCharges', 'TenureYears', 'AvgMonthlyCharge']
scaler = StandardScaler()
X_train[scale_cols] = scaler.fit_transform(X_train[scale_cols])
X_test[scale_cols] = scaler.transform(X_test[scale_cols])
feature_cols = X_train.columns.tolist()
print('Размеры:', X_train.shape, X_test.shape)
print('Доля оттока:', y_train.mean(), y_test.mean())
print('Пропуски после обработки:', X_train.isna().sum().sum(), X_test.isna().sum().sum())

# %%
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

# Отношение числа оставшихся клиентов к ушедшим
weight = (y_train == 0).sum() / (y_train == 1).sum()
models = {
    'Random Forest': RandomForestClassifier(n_estimators=200, max_depth=10,
        class_weight='balanced', random_state=42, n_jobs=2),
    'XGBoost': XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1,
        subsample=0.9, colsample_bytree=0.9, scale_pos_weight=weight,
        random_state=42, eval_metric='logloss', n_jobs=2),
    'LightGBM': LGBMClassifier(n_estimators=200, num_leaves=31, max_depth=7,
        learning_rate=0.05, class_weight='balanced', random_state=42, verbosity=-1, n_jobs=2),
    'CatBoost': CatBoostClassifier(iterations=200, depth=6, learning_rate=0.1,
        auto_class_weights='Balanced', random_seed=42, verbose=False,
        thread_count=2, allow_writing_files=False)
}
# Обучаем модели и записываем время
training_times = {}
for name, model in models.items():
    start = time.perf_counter()
    model.fit(X_train, y_train)
    training_times[name] = time.perf_counter() - start
    print(name, 'время обучения:', round(training_times[name], 3), 'сек.')

# %%
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix, classification_report, roc_curve)

def evaluate_model(model, name):
    # Получаем классы и вероятности оттока
    pred = np.asarray(model.predict(X_test)).ravel()
    proba = model.predict_proba(X_test)[:, 1]
    return {'Model': name, 'Accuracy': accuracy_score(y_test, pred),
            'Precision': precision_score(y_test, pred, zero_division=0),
            'Recall': recall_score(y_test, pred, zero_division=0),
            'F1': f1_score(y_test, pred, zero_division=0),
            'ROC-AUC': roc_auc_score(y_test, proba),
            'Time': training_times[name]}
# Сравнение моделей на отложенной выборке
results = [evaluate_model(model, name) for name, model in models.items()]
results_df = pd.DataFrame(results).set_index('Model')
print(results_df.round(4).to_string())
best_baseline = results_df['ROC-AUC'].idxmax()
print('Лучший базовый результат:', best_baseline)
print('Самая быстрая модель:', results_df['Time'].idxmin())
print(classification_report(y_test, models[best_baseline].predict(X_test), zero_division=0))

# %%
# Матрица ошибок лучшей базовой модели
cm = confusion_matrix(y_test, models[best_baseline].predict(X_test))
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Остался', 'Ушёл'], yticklabels=['Остался', 'Ушёл'])
plt.xlabel('Предсказано')
plt.ylabel('Фактически')
plt.title(best_baseline)
plt.savefig('examples/confusion_matrix.png', dpi=150, bbox_inches='tight')
plt.show()
# ROC-кривые всех четырёх моделей
plt.figure(figsize=(9, 6))
for name, model in models.items():
    proba = model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, proba)
    plt.plot(fpr, tpr, label=f"{name}: {results_df.loc[name, 'ROC-AUC']:.3f}")
plt.plot([0, 1], [0, 1], 'k--', label='Случайный прогноз')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC-кривые моделей')
plt.legend()
plt.grid(alpha=0.3)
plt.savefig('examples/roc_curves.png', dpi=150, bbox_inches='tight')
plt.show()

# %%
# Важность признаков двух моделей
fig, axes = plt.subplots(1, 2, figsize=(15, 7))
for ax, name in zip(axes, ['Random Forest', 'LightGBM']):
    importance = pd.Series(models[name].feature_importances_, index=feature_cols)
    top = importance.nlargest(15).sort_values()
    top.plot.barh(ax=ax, title=name)
    print(name, 'топ-5:', importance.nlargest(5).index.tolist())
fig.tight_layout()
fig.savefig('examples/feature_importance.png', dpi=150, bbox_inches='tight')
plt.show()
# Доля оттока по отдельным группам клиентов
for col in ['Contract', 'InternetService', 'OnlineSecurity', 'TechSupport']:
    print(col, '\n', raw.groupby(col)['Churn'].mean().round(3))
print('Новые клиенты и остальные:')
print(raw.groupby(raw['tenure'] <= 6)['Churn'].mean().round(3))

# %%
import optuna
from sklearn.base import clone

# Одинаковые фолды для сравнения параметров
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

def objective(trial):
    # Диапазоны параметров из методички
    params = {
        'n_estimators': trial.suggest_int('n_estimators', 100, 500, step=50),
        'num_leaves': trial.suggest_int('num_leaves', 10, 100, step=5),
        'max_depth': trial.suggest_int('max_depth', 3, 12),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
        'subsample': trial.suggest_float('subsample', 0.5, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
        'min_child_samples': trial.suggest_int('min_child_samples', 5, 50),
        'reg_alpha': trial.suggest_float('reg_alpha', 0.001, 10, log=True),
        'reg_lambda': trial.suggest_float('reg_lambda', 0.001, 10, log=True)
    }
    model = LGBMClassifier(**params, class_weight='balanced', subsample_freq=1,
                           random_state=42, verbosity=-1, n_jobs=2)
    # Оцениваем средний ROC-AUC на обучающих фолдах
    scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='roc_auc')
    return scores.mean()

# Воспроизводимый подбор параметров
optuna.logging.set_verbosity(optuna.logging.WARNING)
study = optuna.create_study(direction='maximize', sampler=optuna.samplers.TPESampler(seed=42))
study.optimize(objective, n_trials=30, show_progress_bar=True)
print('Лучший CV ROC-AUC:', round(study.best_value, 4))
print('Параметры:', study.best_params)
# Обучаем настроенную модель на всей обучающей выборке
start = time.perf_counter()
best_lgbm = LGBMClassifier(**study.best_params, class_weight='balanced',
    subsample_freq=1, random_state=42, verbosity=-1, n_jobs=2)
best_lgbm.fit(X_train, y_train)
training_times['LightGBM (Optuna)'] = time.perf_counter() - start
optuna_result = evaluate_model(best_lgbm, 'LightGBM (Optuna)')
print('Baseline ROC-AUC:', round(results_df.loc['LightGBM', 'ROC-AUC'], 4))
print('Optuna ROC-AUC:', round(optuna_result['ROC-AUC'], 4))
print('Разница:', round(optuna_result['ROC-AUC'] - results_df.loc['LightGBM', 'ROC-AUC'], 4))
# Сохраняем настроенную модель для SHAP согласно примеру методички
best_model = best_lgbm
best_name = 'LightGBM (Optuna)'
all_results = pd.concat([results_df, pd.DataFrame([optuna_result]).set_index('Model')])
print(all_results.round(4).to_string())
print('Максимум ROC-AUC на проверке:', all_results['ROC-AUC'].idxmax())

# %%
import shap
# Выбираем клиента с наибольшим прогнозным риском
proba = best_model.predict_proba(X_test)[:, 1]
worst_idx = int(np.argmax(proba))
worst_client = X_test.iloc[[worst_idx]]
# Выборка для глобального анализа и наиболее рискованный клиент
X_shap = X_test.sample(n=min(500, len(X_test)), random_state=42)
X_shap = pd.concat([X_shap, worst_client]).reset_index(drop=True)
explainer = shap.TreeExplainer(best_model)
explanation = explainer(X_shap)
# В разных версиях SHAP бинарный выход может иметь отдельную ось классов
if explanation.values.ndim == 3:
    explanation = explanation[:, :, 1]
shap_values = explanation.values
print('Размер SHAP:', shap_values.shape)
print('Вероятность оттока клиента:', round(float(proba[worst_idx]), 4))
# Глобальное распределение вкладов
shap.summary_plot(shap_values, X_shap, show=False)
plt.savefig('examples/shap_summary.png', dpi=150, bbox_inches='tight')
plt.show()
# Средняя абсолютная важность SHAP
shap.summary_plot(shap_values, X_shap, plot_type='bar', show=False)
plt.savefig('examples/shap_bar.png', dpi=150, bbox_inches='tight')
plt.show()

# %%
# Объясняем конкретного клиента
shap.plots.waterfall(explanation[-1], show=False)
plt.savefig('examples/shap_waterfall.png', dpi=150, bbox_inches='tight')
plt.show()
# Выбираем наиболее важный признак по среднему модулю SHAP
shap_importance = pd.Series(np.abs(shap_values).mean(axis=0), index=feature_cols)
top_feature = shap_importance.idxmax()
shap.dependence_plot(top_feature, shap_values, X_shap, interaction_index=None, show=False)
plt.savefig('examples/shap_dependence.png', dpi=150, bbox_inches='tight')
plt.show()
print('Топ-5 SHAP:')
print(shap_importance.nlargest(5))
# Вклады для клиента с высоким риском
client_effects = pd.Series(shap_values[-1], index=feature_cols)
print('Основные вклады клиента:')
print(client_effects.loc[client_effects.abs().nlargest(5).index])
print('Исходные признаки клиента:')
print(X_test_raw.iloc[worst_idx].to_string())

# %%
# Сохраняем модели под именами из методички
filenames = ['rf_model.pkl', 'xgb_model.pkl', 'lgbm_model.pkl', 'cat_model.pkl']
for model, filename in zip(models.values(), filenames):
    joblib.dump(model, Path('models') / filename)
joblib.dump(best_model, 'models/best_model.pkl')
# Сохраняем преобразования и порядок признаков
joblib.dump(scaler, 'models/scaler.pkl')
joblib.dump(label_encoders, 'models/label_encoders.pkl')
with open('models/feature_cols.json', 'w', encoding='utf-8') as f:
    json.dump(feature_cols, f, ensure_ascii=False, indent=2)
with open('models/preprocessing.json', 'w', encoding='utf-8') as f:
    json.dump({'fill_value': fill_value, 'scale_cols': scale_cols}, f, indent=2)
# Метрики всех моделей и настройки Optuna
metrics = {'models': all_results.to_dict(orient='index'),
           'saved_model': best_name, 'best_holdout_model': all_results['ROC-AUC'].idxmax(),
           'best_roc_auc': float(optuna_result['ROC-AUC']),
           'optuna_cv_roc_auc': float(study.best_value), 'best_params': study.best_params}
with open('models/metrics.json', 'w', encoding='utf-8') as f:
    json.dump(metrics, f, ensure_ascii=False, indent=2)
print('Модели и метрики сохранены.')

# %%
import requests
import joblib
import json
import numpy as np
from io import BytesIO
from pathlib import Path

BASE_URL = 'https://raw.githubusercontent.com/dinarnv/ml-course-minazetdinov/main/module-3-churn'
USE_GITHUB = True

def load_file(name):
    # Читаем опубликованный или локальный файл
    if USE_GITHUB:
        response = requests.get(BASE_URL + '/models/' + name, timeout=60)
        response.raise_for_status()
        return response.content
    return (Path('models') / name).read_bytes()

# Восстанавливаем модель и все параметры подготовки
loaded_model = joblib.load(BytesIO(load_file('best_model.pkl')))
loaded_scaler = joblib.load(BytesIO(load_file('scaler.pkl')))
loaded_encoders = joblib.load(BytesIO(load_file('label_encoders.pkl')))
loaded_features = json.loads(load_file('feature_cols.json'))
loaded_prep = json.loads(load_file('preprocessing.json'))
# Подготавливаем три исходных клиента без повторного обучения
clients = add_features(X_test_raw.iloc[:3], loaded_prep['fill_value'])
for col, encoder in loaded_encoders.items():
    mapping = dict(zip(encoder.classes_, encoder.transform(encoder.classes_)))
    clients[col] = clients[col].astype(str).map(mapping).fillna(-1).astype(int)
cols = loaded_prep['scale_cols']
clients[cols] = loaded_scaler.transform(clients[cols])
clients = clients[loaded_features]
# Сравниваем и классы, и вероятности
old = best_model.predict_proba(X_test.iloc[:3])[:, 1]
new = loaded_model.predict_proba(clients)[:, 1]
old_classes = best_model.predict(X_test.iloc[:3])
new_classes = loaded_model.predict(clients)
for i in range(3):
    print('Клиент', i+1, round(old[i], 6), round(new[i], 6),
          'Совпадает:', bool(np.isclose(old[i], new[i]) and old_classes[i] == new_classes[i]))
print('Источник:', BASE_URL if USE_GITHUB else 'локальные файлы')
assert np.allclose(old, new) and np.array_equal(old_classes, new_classes)

# %%
# Итоговый вывод по рассчитанным метрикам
winner = all_results['ROC-AUC'].idxmax()
print('Лучшая по ROC-AUC на проверке:', winner)
print(all_results.loc[winner].round(4).to_string())
print('Сохранённая модель:', best_name)
print('ROC-AUC сохранённой модели:', round(optuna_result['ROC-AUC'], 4))
print('Топ-5 SHAP:', shap_importance.nlargest(5).index.tolist())
print('Испытаний Optuna:', len(study.trials))

# %%
# Записываем фактические версии библиотек текущего ядра
from importlib.metadata import version
from pathlib import Path
packages = ['pandas', 'numpy', 'scikit-learn', 'xgboost', 'lightgbm', 'catboost', 'optuna', 'shap', 'matplotlib', 'seaborn', 'joblib', 'requests', 'ipykernel']
versions = [name + '==' + version(name) for name in packages]
Path('requirements_versions.txt').write_text('\n'.join(versions) + '\n', encoding='utf-8')
print('\n'.join(versions))
