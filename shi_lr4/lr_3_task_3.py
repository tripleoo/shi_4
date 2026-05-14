import matplotlib.pyplot as plt 
import numpy as np 
from sklearn import datasets, linear_model 
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error 
from sklearn.model_selection import train_test_split 

# 1. Завантаження даних
diabetes = datasets.load_diabetes() 
X = diabetes.data 
y = diabetes.target 

# 2. Розбиття на навчальну та тестову вибірки
Xtrain, Xtest, ytrain, ytest = train_test_split(X, y, test_size=0.5, random_state=0) 

# 3. Створення та тренування моделі лінійної регресії
regr = linear_model.LinearRegression() 
regr.fit(Xtrain, ytrain) 

# 4. Прогнозування по тестовій вибірці
ypred = regr.predict(Xtest) 

# 5. Розрахунок та виведення метрик і коефіцієнтів
print("Коефіцієнти регресії (coef_):", regr.coef_)
print(f"Вільний член (intercept_): {regr.intercept_:.2f}")
print("-" * 30)
print(f"R2 score: {r2_score(ytest, ypred):.2f}")
print(f"Mean absolute error (MAE): {mean_absolute_error(ytest, ypred):.2f}")
print(f"Mean squared error (MSE): {mean_squared_error(ytest, ypred):.2f}")

# 6. Побудова графіка
fig, ax = plt.subplots() 
ax.scatter(ytest, ypred, edgecolors=(0, 0, 0)) 
# Будуємо пунктирну лінію ідеального прогнозу
ax.plot([y.min(), y.max()], [y.min(), y.max()], 'k--', lw=4) 
ax.set_xlabel('Виміряно') 
ax.set_ylabel('Передбачено') 
plt.title('Лінійна регресія: датасет Diabetes')
plt.show()

