import pickle 
import numpy as np 
from sklearn import linear_model 
import sklearn.metrics as sm 
import matplotlib.pyplot as plt 
from sklearn.preprocessing import PolynomialFeatures 

# 1. Відкриття та завантаження даних
input_file = 'data_multivar_regr.txt' 
data = np.loadtxt(input_file, delimiter=',') 

# Останній стовпець - цільова змінна (y), всі попередні - ознаки (X)
X, y = data[:, :-1], data[:, -1]

# 2. Розбивка даних на навчальний та тестовий набори (як в 2.1 - 80/20)
num_training = int(0.8 * len(X)) 
num_test = len(X) - num_training

X_train, y_train = X[:num_training], y[:num_training] 
X_test, y_test = X[num_training:], y[num_training:]

# 3. Створення та навчання моделі лінійного регресора
regressor = linear_model.LinearRegression()
regressor.fit(X_train, y_train) 

# 4. Прогнозування результату для тестового набору
y_test_pred = regressor.predict(X_test)

# 5. Виведення на екран метрик якості лінійної регресії
# print("Linear Regressor performance:") 
# print("Mean absolute error =", round(sm.mean_absolute_error(y_test, y_test_pred), 2)) 
# print("Mean squared error =", round(sm.mean_squared_error(y_test, y_test_pred), 2)) 
# print("Median absolute error =", round(sm.median_absolute_error(y_test, y_test_pred), 2)) 
# print("Explained variance score =", round(sm.explained_variance_score(y_test, y_test_pred), 2)) 
# print("R2 score =", round(sm.r2_score(y_test, y_test_pred), 2))


polynomial = PolynomialFeatures(degree=10) 
X_train_transformed = polynomial.fit_transform(X_train)
datapoint = [[7.75, 6.35, 5.56]] 
poly_datapoint = polynomial.fit_transform(datapoint) 

poly_linear_model = linear_model.LinearRegression() 
poly_linear_model.fit(X_train_transformed, y_train) 

# Використовуємо 'regressor', а не 'linear_regressor'
print("\nLinear regression:\n", regressor.predict(datapoint)) 

print("\nPolynomial regression:\n", poly_linear_model.predict(poly_datapoint))