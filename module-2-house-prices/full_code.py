from IPython.display import display

# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
# Создаём папки для результатов
Path('models').mkdir(exist_ok=True)
Path('examples').mkdir(exist_ok=True)
# Загружаем данные
train_df = pd.read_csv('data/train.csv')
test_df = pd.read_csv('data/test.csv')
print(train_df.shape, test_df.shape)
# Статистика цены
print(train_df['SalePrice'].describe())
print('Асимметрия:', train_df.SalePrice.skew())
print('Эксцесс:', train_df.SalePrice.kurtosis())
print(train_df[['SalePrice','OverallQual','GrLivArea','YearBuilt','GarageCars','Neighborhood']].isna().mean()*100)

# %%
# Первичный осмотр
print(train_df.head())
train_df.info()
display(train_df.describe())
# Считаем пропуски
missing = train_df.isna().sum()
missing = missing[missing > 0].sort_values(ascending=False)
print(missing)

# %%
# Шесть графиков для анализа
fig, ax = plt.subplots(2, 3, figsize=(19, 11))
sns.histplot(train_df.SalePrice, ax=ax[0,0])
ax[0,0].set(title='Цена дома', xlabel='Цена, $', ylabel='Количество')
# Логарифм цены
sns.histplot(np.log1p(train_df.SalePrice), ax=ax[0,1])
ax[0,1].set(title='Логарифм цены', xlabel='log1p цены', ylabel='Количество')
# Корреляции основных числовых признаков
cols = ['SalePrice','OverallQual','GrLivArea','YearBuilt','GarageCars','TotalBsmtSF']
sns.heatmap(train_df[cols].corr(), annot=True, fmt='.2f', ax=ax[0,2])
ax[0,2].set(title='Корреляции', xlabel='Признаки', ylabel='Признаки')
# Площадь и качество
sns.boxplot(data=train_df, x='OverallQual', y='GrLivArea', ax=ax[1,0])
ax[1,0].set(title='Площадь по качеству', xlabel='Качество', ylabel='Площадь')
# Площадь и цена
sns.scatterplot(data=train_df, x='GrLivArea', y='SalePrice', ax=ax[1,1])
ax[1,1].set(title='Площадь и цена', xlabel='Площадь', ylabel='Цена, $')
# Пропуски
missing.plot.bar(ax=ax[1,2])
ax[1,2].set(title='Пропущенные значения', xlabel='Столбец', ylabel='Количество')
plt.tight_layout()
plt.savefig('examples/eda_plots.png')
plt.show()

# %%
# Метод IQR: отмечаем необычные площади
q1 = train_df.GrLivArea.quantile(0.25)
q3 = train_df.GrLivArea.quantile(0.75)
iqr = q3 - q1
# Не удаляем все большие дома, только подозрительные по условию задания
print('Выбросов IQR:', ((train_df.GrLivArea < q1-1.5*iqr) | (train_df.GrLivArea > q3+1.5*iqr)).sum())
outliers = (train_df.GrLivArea > 4000) & (train_df.SalePrice < 300000)
print('Удалено:', outliers.sum())
clean_data = train_df.loc[~outliers].copy()
# Отделяем цену и идентификатор
X = clean_data.drop(columns=['Id','SalePrice'])
y = np.log1p(clean_data.SalePrice)
from sklearn.model_selection import train_test_split
# Делим данные до заполнения пропусков
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# %%
# Значения для заполнения берём только из обучающей части
none_cols = ['PoolQC','MiscFeature','Alley','Fence','FireplaceQu','GarageType','GarageFinish','GarageQual','GarageCond','BsmtQual','BsmtCond','BsmtExposure','BsmtFinType1','BsmtFinType2','MasVnrType']
zero_cols = ['GarageYrBlt','GarageArea','GarageCars','BsmtFinSF1','BsmtFinSF2','BsmtUnfSF','TotalBsmtSF','BsmtFullBath','BsmtHalfBath','MasVnrArea']
# Медиана длины участка по районам
frontage = X_train.groupby('Neighborhood').LotFrontage.median()
num_fill = X_train.select_dtypes(include='number').median().fillna(0)
cat_fill = X_train.select_dtypes(exclude='number').mode().iloc[0].fillna('None')

def prepare(df):
    # Копия защищает исходную таблицу от изменений
    df = df.copy()
    df[none_cols] = df[none_cols].fillna('None')
    df[zero_cols] = df[zero_cols].fillna(0)
    # Остальные пропуски заполняем медианой или модой
    df['LotFrontage'] = df.LotFrontage.fillna(df.Neighborhood.map(frontage))
    df = df.fillna(num_fill).fillna(cat_fill)
    # Создаём новые признаки
    df['TotalSF'] = df.TotalBsmtSF + df['1stFlrSF'] + df['2ndFlrSF']
    df['TotalBath'] = df.FullBath + .5*df.HalfBath + df.BsmtFullBath + .5*df.BsmtHalfBath
    df['TotalPorch'] = df[['OpenPorchSF','EnclosedPorch','3SsnPorch','ScreenPorch','WoodDeckSF']].sum(axis=1)
    # Возраст на момент продажи
    df['HouseAge'] = (df.YrSold - df.YearBuilt).clip(lower=0)
    df['RemodAge'] = (df.YrSold - df.YearRemodAdd).clip(lower=0)
    # Признаки наличия объектов
    df['HasPool'] = (df['PoolArea'] > 0).astype(int)
    df['HasGarage'] = (df['GarageArea'] > 0).astype(int)
    df['Has2ndFloor'] = (df['2ndFlrSF'] > 0).astype(int)
    df['HasFireplace'] = (df['Fireplaces'] > 0).astype(int)
    df['OverallQual_TotalSF'] = df.OverallQual * df.TotalSF
    # Порядковые категории заменяем числами
    quality = {'None':0,'Po':1,'Fa':2,'TA':3,'Gd':4,'Ex':5}
    for col in ['ExterQual','ExterCond','BsmtQual','BsmtCond','HeatingQC','KitchenQual','FireplaceQu','GarageQual','GarageCond','PoolQC']:
        df[col] = df[col].map(quality).fillna(0)
    # Остальные категории превращаем в отдельные столбцы
    return pd.get_dummies(df, dtype=float)

# Одинаковый порядок признаков для всех таблиц
train_ready = prepare(X_train)
feature_cols = train_ready.columns.tolist()
test_ready = prepare(X_test).reindex(columns=feature_cols, fill_value=0)
kaggle_ready = prepare(test_df.drop(columns='Id')).reindex(columns=feature_cols, fill_value=0)
print('Пропуски после обработки:', train_ready.isna().sum().sum(), test_ready.isna().sum().sum())

# %%
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV
import time

# Масштабируем признаки, используя только обучающую выборку
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(train_ready)
X_test_scaled = scaler.transform(test_ready)

# Словари для моделей, времени и параметров
models = {}
times = {}
params = {}

# Обычная линейная регрессия без подбора параметров
start = time.time()
lr_model = LinearRegression()
lr_model.fit(X_train_scaled, y_train)
models['Linear Regression'] = lr_model
times['Linear Regression'] = time.time() - start
params['Linear Regression'] = {}

# Ridge: подбираем alpha на пяти частях данных
start = time.time()
ridge_pipe = Pipeline([('scale', StandardScaler()), ('model', Ridge())])
ridge_grid = GridSearchCV(ridge_pipe, {'model__alpha': [1, 10, 30]}, cv=5, scoring='neg_root_mean_squared_error')
ridge_grid.fit(train_ready, y_train)
# Берём модель с лучшим alpha
models['Ridge'] = ridge_grid.best_estimator_.named_steps['model']
times['Ridge'] = time.time() - start
params['Ridge'] = ridge_grid.best_params_

# Lasso: тоже подбираем alpha
start = time.time()
lasso_pipe = Pipeline([('scale', StandardScaler()), ('model', Lasso(max_iter=20000))])
lasso_grid = GridSearchCV(lasso_pipe, {'model__alpha': [0.0005, 0.001, 0.002]}, cv=5, scoring='neg_root_mean_squared_error')
lasso_grid.fit(train_ready, y_train)
# Сохраняем результат обучения Lasso
models['Lasso'] = lasso_grid.best_estimator_.named_steps['model']
times['Lasso'] = time.time() - start
params['Lasso'] = lasso_grid.best_params_

# ElasticNet: проверяем alpha и долю L1-регуляризации
start = time.time()
enet_pipe = Pipeline([('scale', StandardScaler()), ('model', ElasticNet(max_iter=20000))])
enet_grid = GridSearchCV(enet_pipe, {'model__alpha': [0.001, 0.002, 0.005], 'model__l1_ratio': [0.3, 0.5, 0.8]}, cv=5, scoring='neg_root_mean_squared_error')
enet_grid.fit(train_ready, y_train)
# Сохраняем лучшую модель ElasticNet
models['ElasticNet'] = enet_grid.best_estimator_.named_steps['model']
times['ElasticNet'] = time.time() - start
params['ElasticNet'] = enet_grid.best_params_

# Выводим время и параметры каждой модели
for name in models:
    print(name, params[name], 'Время:', round(times[name], 2), 'сек.')

# %%
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# Возвращаем настоящие цены из логарифмов
real_prices = np.expm1(y_test)
results = {}

# Проверяем каждую модель на одинаковых данных
for name in models:
    model = models[name]
    pred_log = model.predict(X_test_scaled)
    # Ограничиваем слишком большие прогнозы перед переводом в доллары
    pred_prices = np.expm1(np.clip(pred_log, 0, 30))
    rmse = np.sqrt(mean_squared_error(y_test, pred_log))
    mae = mean_absolute_error(y_test, pred_log)
    r2 = r2_score(y_test, pred_log)
    # Ошибки в долларах
    rmse_dollars = np.sqrt(mean_squared_error(real_prices, pred_prices))
    mae_dollars = mean_absolute_error(real_prices, pred_prices)
    # Записываем результаты в словарь
    results[name] = {'RMSE log': float(rmse), 'MAE log': float(mae),
                     'R2 log': float(r2), 'RMSE $': float(rmse_dollars),
                     'MAE $': float(mae_dollars), 'time': times[name],
                     'params': params[name]}

# Показываем таблицу результатов
scores = pd.DataFrame(results).T
display(scores)

# %%
# Выбираем лучшую из трёх регуляризованных моделей
best_name = 'Ridge'
for name in ['Lasso', 'ElasticNet']:
    if results[name]['R2 log'] > results[best_name]['R2 log']:
        best_name = name
best_model = models[best_name]
print('Лучшая регуляризованная модель:', best_name)
print('Лучшая из всех:', scores['R2 log'].astype(float).idxmax())
# Предсказания и остатки
predicted = np.expm1(np.clip(best_model.predict(X_test_scaled),0,30))
residuals = real_prices - predicted
plt.figure(figsize=(6,5))
plt.scatter(real_prices,predicted,alpha=.5)
plt.plot([real_prices.min(),real_prices.max()],[real_prices.min(),real_prices.max()],'r--')
plt.xlabel('Реальная цена, $')
plt.ylabel('Предсказанная цена, $')
plt.title('Реальная и предсказанная цена')
plt.tight_layout()
plt.savefig('examples/predictions_scatter.png')
plt.show()
# График остатков
plt.figure(figsize=(6,5))
plt.scatter(predicted,residuals,alpha=.5)
plt.axhline(0,color='red')
plt.xlabel('Предсказание, $')
plt.ylabel('Остаток, $')
plt.title('Остатки модели')
plt.tight_layout()
plt.savefig('examples/residuals.png')
plt.show()
print('Среднее остатков:', residuals.mean(), 'Разброс:', residuals.std())
print('Цель R² ≥ 0.90 достигнута:', results[best_name]['R2 log'] >= .90)

# %%
# Таблица коэффициентов всех моделей
coefficients = pd.DataFrame(index=feature_cols)
for name in models:
    coefficients[name] = models[name].coef_
# Сортируем Ridge по абсолютному значению
ridge = coefficients['Ridge']
top = ridge.loc[ridge.abs().nlargest(20).index].sort_values()
top.plot.barh(figsize=(9,7), color=['green' if x>0 else 'red' for x in top])
plt.xlabel('Коэффициент')
plt.title('20 важных признаков Ridge')
plt.tight_layout()
plt.show()
# Положительные и отрицательные коэффициенты
print('Топ 5 положительных:', ridge.nlargest(5))
print('Топ 5 отрицательных:', ridge.nsmallest(5))
print('Lasso обнулил:', (coefficients['Lasso']==0).sum(), 'из', len(coefficients))
print(coefficients['Lasso'].abs().nlargest(15))
# Сравнение средних цен домов с бассейном и без него
print(train_df.groupby(train_df.PoolArea>0).SalePrice.mean())

# %%
# Типичный профиль: реальная строка с ценой около медианы
example_house = train_ready.loc[(y_train-y_train.median()).abs().idxmin()].to_dict()
def predict_price(house_data, model, scaler, feature_cols):
    # Объединяем типичный профиль и введённые признаки
    profile = example_house.copy()
    profile.update(house_data)
    profile['OverallQual_TotalSF'] = profile['OverallQual']*profile['TotalSF']
    profile['HouseAge'] = max(0, profile['YrSold']-profile['YearBuilt'])
    # Масштабируем и возвращаем цену в долларах
    row = pd.DataFrame([profile]).reindex(columns=feature_cols, fill_value=0)
    return float(np.expm1(np.clip(model.predict(scaler.transform(row))[0],0,30)))

# Пять разных домов (годы адаптированы к периоду датасета)
profiles = [[9,2800,4600,2008,3,3.5],[6,1500,2500,2000,2,2],[4,900,1500,1950,1,1],[10,4000,6000,2009,4,4],[5,1200,1800,1985,1,1.5]]
keys = ['OverallQual','GrLivArea','TotalSF','YearBuilt','GarageCars','TotalBath']
houses = []
for values in profiles:
    house = dict(zip(keys, values))
    houses.append(house)
# Показываем результаты каждой модели
for i, house in enumerate(houses,1):
    print('Дом', i, house)
    for name, model in models.items():
        print(name, round(predict_price(house,model,scaler,feature_cols)), '$')

# %%
import joblib
import json
# Имена файлов по методичке
names = ['lr_model','ridge_model','lasso_model','enet_model']
for filename, model in zip(names, models.values()):
    joblib.dump(model, 'models/'+filename+'.pkl')
# Сохраняем дополнительные объекты
joblib.dump(best_model, 'models/best_model.pkl')
joblib.dump(scaler, 'models/scaler.pkl')
for filename, obj in [('feature_cols',feature_cols),('metrics',results),('base_profile',example_house)]:
    with open('models/'+filename+'.json','w',encoding='utf-8') as f:
        json.dump(obj,f,ensure_ascii=False,indent=2)
print('Файлы сохранены')
# Прогноз для отдельного test.csv
submission = pd.DataFrame({'Id':test_df.Id,'SalePrice':np.expm1(np.clip(best_model.predict(scaler.transform(kaggle_ready)),0,30))})
submission.to_csv('examples/submission.csv',index=False)

# %%
import requests
from io import BytesIO

# Адрес папки модуля на GitHub
BASE_URL = "https://raw.githubusercontent.com/dinarnv/ml-course-minazetdinov/main/module-2-house-prices"

# Сначала запоминаем локальные предсказания
local_prices = []
for house in houses[:3]:
    local_prices.append(predict_price(house, best_model, scaler, feature_cols))

# Функция скачивания файла из папки models
def download(filename):
    response = requests.get(BASE_URL + '/models/' + filename, timeout=30)
    response.raise_for_status()
    return response

# Загружаем модель, scaler и список признаков
loaded_model = joblib.load(BytesIO(download('best_model.pkl').content))
loaded_scaler = joblib.load(BytesIO(download('scaler.pkl').content))
loaded_cols = download('feature_cols.json').json()
# Загружаем базовый профиль дома
example_house = download('base_profile.json').json()

# Сравниваем локальные и удалённые предсказания
for i, house in enumerate(houses[:3]):
    before = local_prices[i]
    after = predict_price(house, loaded_model, loaded_scaler, loaded_cols)
    print(round(before, 2), round(after, 2), np.isclose(before, after))


# %%
# Итог по фактически рассчитанным метрикам
print('Модель:', best_name)
print('R²:', round(results[best_name]['R2 log'],4))
print('RMSE в долларах:', round(results[best_name]['RMSE $'],2))

# %%
# Записываем фактические версии библиотек текущего ядра
from importlib.metadata import version
from pathlib import Path
packages = ['numpy', 'pandas', 'matplotlib', 'seaborn', 'scikit-learn', 'joblib', 'requests', 'ipykernel']
versions = [name + '==' + version(name) for name in packages]
Path('requirements_versions.txt').write_text('\n'.join(versions) + '\n', encoding='utf-8')
print('\n'.join(versions))
