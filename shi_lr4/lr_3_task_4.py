import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import mean_squared_error, r2_score

# 1. Генерація даних (Варіант 10)
m = 100
# Reshape необхідний, бо sklearn очікує 2D масив для ознак (X)
X = np.linspace(-3, 3, m).reshape(-1, 1) 
# Генеруємо y за формулою варіанту
y = 4 + np.sin(X) + np.random.uniform(-0.6, 0.6, size=(m, 1))

# 2. Модель лінійної регресії
lin_regr = LinearRegression()
lin_regr.fit(X, y)
y_pred_lin = lin_regr.predict(X)

# 3. Модель поліноміальної регресії (ступінь 3)
poly_features = PolynomialFeatures(degree=3, include_bias=False)
X_poly = poly_features.fit_transform(X)

poly_regr = LinearRegression()
poly_regr.fit(X_poly, y)
y_pred_poly = poly_regr.predict(X_poly)

# 4. Оцінка якості та виведення метрик
print("--- Оцінка якості ---")
print("Лінійна регресія:")
print(f"MSE: {mean_squared_error(y, y_pred_lin):.3f}")
print(f"R2 score: {r2_score(y, y_pred_lin):.3f}")

print("\nПоліноміальна регресія (ступінь 3):")
print(f"MSE: {mean_squared_error(y, y_pred_poly):.3f}")
print(f"R2 score: {r2_score(y, y_pred_poly):.3f}")

# 5. Виведення коефіцієнтів для побудови рівняння
print("\n--- Коефіцієнти поліноміальної моделі ---")
print(f"Вільний член (intercept): {poly_regr.intercept_[0]:.3f}")
# poly_regr.coef_ містить масив коефіцієнтів для x, x^2, x^3
print(f"Коефіцієнти при x, x^2, x^3: {np.round(poly_regr.coef_[0], 3)}")

# 6. Побудова графіків
plt.figure(figsize=(10, 6))
plt.scatter(X, y, color='gray', label='Згенеровані дані (шум)', alpha=0.7)
plt.plot(X, y_pred_lin, color='red', linewidth=3, label='Лінійна регресія')
plt.plot(X, y_pred_poly, color='blue', linewidth=3, label='Поліноміальна регресія (degree=3)')

plt.title('Лінійна та поліноміальна регресія (Варіант 10)')
plt.xlabel('X')
plt.ylabel('y')
plt.legend()
plt.grid(True)
plt.show()