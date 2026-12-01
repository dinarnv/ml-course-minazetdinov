from IPython.display import display

# %%
# Импортируем библиотеки для таблиц, графиков и моделей
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
# Инструменты машинного обучения
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix, roc_curve, classification_report)
# Инструменты сохранения файлов и измерения времени
import joblib, json, time
from pathlib import Path
for folder in ['models', 'examples']:
    Path(folder).mkdir(exist_ok=True)
# Загружаем данные
train_df = pd.read_csv('data/train.csv')
test_df = pd.read_csv('data/test.csv')
print(train_df.shape, test_df.shape)
# Описание столбцов и пропусков
names = ['ID', 'Выжил', 'Класс билета', 'Имя', 'Пол', 'Возраст',
         'Братья/сёстры/супруги', 'Родители/дети', 'Билет', 'Цена', 'Каюта', 'Порт']
info = pd.DataFrame({'Тип': train_df.dtypes.astype(str), 'Описание': names,
                     'Пропуски %': train_df.isna().mean().mul(100).round(2)})
print(info.to_string())
# Считаем количество и долю классов
print(train_df['Survived'].value_counts())
print(train_df['Survived'].value_counts(normalize=True).round(4))

# %%
# Первые строки, типы и числовая статистика
print(train_df.head())
train_df.info()
print(train_df.describe())
# Асимметрия и эксцесс числовых признаков
for col in ['Age', 'Fare', 'SibSp', 'Parch']:
    print(col, 'skew:', round(train_df[col].skew(), 2),
          'kurtosis:', round(train_df[col].kurtosis(), 2))
# Количество пропусков
print(train_df.isnull().sum())
print(train_df['Embarked'].value_counts())

# %%
# Создаём восемь графиков в одной сетке
fig, ax = plt.subplots(2, 4, figsize=(19, 9))
# Распределение классов и возраста
sns.countplot(data=train_df, x='Survived', color='steelblue', ax=ax[0,0])
sns.histplot(data=train_df, x='Age', hue='Survived', ax=ax[0,1])
# Возраст по классу и корреляции
sns.boxplot(data=train_df, x='Pclass', y='Age', hue='Survived', ax=ax[0,2])
sns.heatmap(train_df.select_dtypes('number').corr(), cmap='coolwarm', ax=ax[0,3])
# Доля выживших по трём признакам
for i, col in enumerate(['Sex', 'Pclass', 'Embarked']):
    sns.barplot(data=train_df, x=col, y='Survived', color='steelblue', ax=ax[1,i])
# Пропуски по столбцам
train_df.isna().sum().plot.bar(ax=ax[1,3])
titles = ['Классы', 'Возраст', 'Возраст по классам', 'Корреляции',
          'Выживаемость по полу', 'По классу', 'По порту', 'Пропуски']
# Подписываем графики и сохраняем изображение
for a, title in zip(ax.flat, titles):
    a.set_title(title)
ax[1,3].set_ylabel('Количество')
plt.tight_layout()
plt.savefig('examples/eda_plots.png', dpi=130)
plt.show()

# %%
# Сначала делим данные, чтобы не использовать проверочные ответы при обучении
raw_train, raw_valid = train_test_split(train_df, test_size=0.2,
    random_state=42, stratify=train_df['Survived'])
# Запоминаем значения для заполнения пропусков
age_medians = raw_train.groupby(['Pclass', 'Sex'])['Age'].median()
age_default = raw_train['Age'].median()
fare_default = raw_train['Fare'].median()
port_default = raw_train['Embarked'].mode()[0]
# Кодируем пол одинаково для всех наборов
le_sex = LabelEncoder()
le_sex.fit(raw_train['Sex'])
# Порядок признаков важен для предсказания
feature_cols = ['Pclass','Sex_Encoded','Age','SibSp','Parch','Fare',
                'Family_Size','Is_Alone','Embarked_Q','Embarked_S']

def prepare(data):
    # Копируем таблицу, чтобы не менять исходные данные
    df = data.copy()
    df = df.drop(columns=['Cabin'], errors='ignore')
    # Заполняем отсутствующий возраст по группе
    for i in df[df['Age'].isna()].index:
        key = (df.loc[i, 'Pclass'], df.loc[i, 'Sex'])
        df.loc[i, 'Age'] = age_medians.get(key, age_default)
    df['Age'] = df['Age'].fillna(age_default)
    # Заполняем порт и стоимость
    df['Embarked'] = df['Embarked'].fillna(port_default)
    df['Fare'] = df['Fare'].fillna(fare_default)
    # Создаём новые признаки
    df['Family_Size'] = df['SibSp'] + df['Parch'] + 1
    df['Is_Alone'] = (df['Family_Size'] == 1).astype(int)
    df['Age_Group'] = pd.cut(df['Age'], [0,12,18,35,60,100], include_lowest=True)
    # Кодируем категории (female = 0, male = 1)
    df['Sex_Encoded'] = le_sex.transform(df['Sex'])
    df = pd.get_dummies(df, columns=['Embarked'], dtype=int)
    # Добавляем отсутствующие категории для одиночных прогнозов
    for col in ['Embarked_Q', 'Embarked_S']:
        if col not in df.columns:
            df[col] = 0
    return df

# Готовим признаки и ответы отдельно
X_train = prepare(raw_train)[feature_cols]
X_test = prepare(raw_valid)[feature_cols]
y_train = raw_train['Survived']
y_test = raw_valid['Survived']
print('Пропусков в признаках:', X_train.isna().sum().sum())

# %%
# Масштабируем только для логистической регрессии
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
# Обучаем логистическую регрессию и измеряем время
lr_model = LogisticRegression(max_iter=1000, random_state=42)
start = time.perf_counter()
lr_model.fit(X_train_scaled, y_train)
lr_time = time.perf_counter() - start
# Обучаем дерево на исходном масштабе
dt_model = DecisionTreeClassifier(max_depth=5, min_samples_split=5,
                                  min_samples_leaf=2, random_state=42)
start = time.perf_counter()
dt_model.fit(X_train, y_train)
dt_time = time.perf_counter() - start
print('LR:', lr_time, 'сек; DT:', dt_time, 'сек')

# %%
# Сравниваем модели на одинаковой проверочной выборке
metrics = {}
fig, ax = plt.subplots(1, 2, figsize=(10,4))
# Для каждой модели вычисляем классы, вероятности и метрики
for i, (name, model, x, train_x, seconds) in enumerate([
    ('logistic_regression', lr_model, X_test_scaled, X_train_scaled, lr_time),
    ('decision_tree', dt_model, X_test, X_train, dt_time)]):
    pred = model.predict(x)
    proba = model.predict_proba(x)[:,1]
    metrics[name] = {'accuracy': accuracy_score(y_test,pred),
        'precision': precision_score(y_test,pred), 'recall': recall_score(y_test,pred),
        'f1': f1_score(y_test,pred), 'roc_auc': roc_auc_score(y_test,proba),
        'training_time_sec': seconds,
        'train_accuracy': model.score(train_x,y_train)}
    # Печатаем отчёт и рисуем матрицу ошибок
    print(name, classification_report(y_test,pred))
    sns.heatmap(confusion_matrix(y_test,pred), annot=True, fmt='d', ax=ax[i])
    ax[i].set(title=name, xlabel='Прогноз', ylabel='Факт')
plt.tight_layout()
plt.savefig('examples/confusion_matrices.png', dpi=130)
plt.show()
# Общая таблица результатов
print(pd.DataFrame(metrics).T.round(4).to_string())
# ROC-кривые обеих моделей
for name, model, x in [('LR',lr_model,X_test_scaled),('DT',dt_model,X_test)]:
    prob = model.predict_proba(x)[:,1]
    fpr, tpr, _ = roc_curve(y_test,prob)
    plt.plot(fpr,tpr,label=f'{name}: {roc_auc_score(y_test,prob):.3f}')
plt.plot([0,1],[0,1],'k--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC-кривые')
plt.legend()
plt.savefig('examples/roc_curves.png', dpi=130)
plt.show()

# %%
# Коэффициенты LR и важность признаков дерева
coef = pd.Series(lr_model.coef_[0], index=feature_cols).sort_values()
importance = pd.Series(dt_model.feature_importances_, index=feature_cols).sort_values()
print(coef)
print(importance)
# Рисуем два графика для сравнения
fig, ax = plt.subplots(1,2,figsize=(12,5))
coef.plot.barh(ax=ax[0], title='Коэффициенты LR')
importance.plot.barh(ax=ax[1], title='Важность DT')
plt.tight_layout()
plt.show()
# Проверяем доли выживших по группам
print(train_df.groupby('Sex')['Survived'].mean())
print(train_df.groupby('Pclass')['Survived'].mean())
print(train_df.groupby((train_df['SibSp']+train_df['Parch']==0))['Survived'].mean())

# %%
def predict_passenger(passenger_data, model, scaler, feature_cols, use_scaling=True):
    # Применяем такую же подготовку, как при обучении
    x = prepare(pd.DataFrame([passenger_data]))[feature_cols]
    if use_scaling:
        x = scaler.transform(x)
    # Возвращаем класс и вероятность выживания
    return int(model.predict(x)[0]), float(model.predict_proba(x)[0,1])

# Пять разных профилей пассажиров
passengers = []
for pc, sex, age, sib, par, fare, port in [
    (1,'female',30,1,0,80,'C'), (3,'male',25,0,0,8,'S'),
    (2,'male',8,0,1,25,'S'), (3,'female',45,0,0,10,'Q'),
    (1,'male',60,0,0,50,'S')]:
    passengers.append(dict(Pclass=pc, Sex=sex, Age=age, SibSp=sib,
                           Parch=par, Fare=fare, Embarked=port))
# Сравниваем прогнозы обеих моделей
for passenger in passengers:
    a = predict_passenger(passenger,lr_model,scaler,feature_cols)
    b = predict_passenger(passenger,dt_model,None,feature_cols,False)
    print(passenger)
    print(f'LR: {a[0]} ({a[1]:.1%}); DT: {b[0]} ({b[1]:.1%}); совпадают: {a[0]==b[0]}')

# %%
# Сохраняем модели, преобразователи и статистики заполнения
for name, obj in [('lr_model',lr_model),('dt_model',dt_model),
                  ('scaler',scaler),('le_sex',le_sex)]:
    joblib.dump(obj, f'models/{name}.pkl')
joblib.dump((age_medians,age_default,fare_default,port_default), 'models/fill_values.pkl')
# Сохраняем метрики и порядок признаков
for name, obj in [('feature_cols',feature_cols),('metrics',metrics)]:
    with open(f'models/{name}.json','w',encoding='utf-8') as f:
        json.dump(obj,f,indent=2)
# Предсказываем для 418 пассажиров test.csv
x_kaggle = prepare(test_df)[feature_cols]
best_model = max(metrics, key=lambda name: metrics[name]['roc_auc'])
if best_model == 'logistic_regression':
    predictions = lr_model.predict(scaler.transform(x_kaggle))
else:
    predictions = dt_model.predict(x_kaggle)
pd.DataFrame({'PassengerId':test_df['PassengerId'], 'Survived':predictions}).to_csv('submission.csv',index=False)
print('Файлы сохранены. Прогнозов:',len(predictions))

# %%
import requests
from io import BytesIO
import joblib
import json
import numpy as np
from pathlib import Path

# Адрес моего модуля на GitHub
BASE_URL = 'https://raw.githubusercontent.com/dinarnv/ml-course-minazetdinov/main/module-1-titanic'

# Загружаем модели из GitHub
USE_GITHUB = True

def load_model(name):
    # Загружаем файл модели
    if USE_GITHUB:
        response = requests.get(BASE_URL + '/models/' + name, timeout=30)
        response.raise_for_status()
        return joblib.load(BytesIO(response.content))
    return joblib.load('models/' + name)

# Запоминаем локальные прогнозы до замены параметров
local_predictions = [predict_passenger(p, lr_model, scaler, feature_cols)
                     for p in passengers[:3]]

# Сохраняем локальные параметры, чтобы повторный запуск был корректным
local_prep = (le_sex, age_medians, age_default, fare_default, port_default)

# Загружаем модель и параметры подготовки
loaded_lr = load_model('lr_model.pkl')
loaded_scaler = load_model('scaler.pkl')
le_sex = load_model('le_sex.pkl')

# Загружаем значения для заполнения пропусков
age_medians, age_default, fare_default, port_default = load_model('fill_values.pkl')

# Загружаем список признаков
if USE_GITHUB:
    response = requests.get(BASE_URL + '/models/feature_cols.json', timeout=30)
    response.raise_for_status()
    loaded_features = response.json()
else:
    loaded_features = json.loads(Path('models/feature_cols.json').read_text())

# Сравниваем три прогноза до и после загрузки
for i, passenger in enumerate(passengers[:3]):
    old = local_predictions[i]
    new = predict_passenger(passenger, loaded_lr, loaded_scaler, loaded_features)
    print('Совпадает:', old[0] == new[0] and np.isclose(old[1], new[1]))

# Возвращаем параметры локальной подготовки
le_sex, age_medians, age_default, fare_default, port_default = local_prep
print('Источник:', BASE_URL if USE_GITHUB else 'локальные файлы')

# %%
# Записываем фактические версии библиотек текущего ядра
from importlib.metadata import version
from pathlib import Path
packages = ['numpy', 'pandas', 'matplotlib', 'seaborn', 'scikit-learn', 'joblib', 'requests', 'ipykernel']
versions = [name + '==' + version(name) for name in packages]
Path('requirements_versions.txt').write_text('\n'.join(versions) + '\n', encoding='utf-8')
print('\n'.join(versions))
