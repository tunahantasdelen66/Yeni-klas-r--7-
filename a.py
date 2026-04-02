import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import SGDRegressor # Gradyan inişi için
from sklearn.preprocessing import StandardScaler

# 1. VERİ HAZIRLIĞI
df = pd.read_excel("CarSales.xlsx")
# Sayısal sütunları temizle
features_all = ['Price_in_thousands', 'Engine_size', 'Horsepower', 'Wheelbase', 'Fuel_efficiency', 'Curb_weight']
df_clean = df[features_all + ['Sales_in_thousand']].dropna()

scaler = StandardScaler() # Gradyan inişi için ölçeklendirme şarttır

# --- A. BASİT DOĞRUSAL REGRESYON (Tek Değişken: Price) ---
X_simple = df_clean[['Price_in_thousands']]
y = df_clean['Sales_in_thousand']
X_simple_scaled = scaler.fit_transform(X_simple)

# Gradyan İnişi ile Model (Learning Rate etkisini görmek için)
model_simple = SGDRegressor(max_iter=1000, eta0=0.01) 
model_simple.fit(X_simple_scaled, y)

# --- B. ÇOKLU DOĞRUSAL REGRESYON (En az 2 değişken: Price, Horsepower, Engine_size) ---
X_multi = df_clean[['Price_in_thousands', 'Horsepower', 'Engine_size']]
X_multi_scaled = scaler.fit_transform(X_multi)

model_multi = SGDRegressor(max_iter=1000, eta0=0.01)
model_multi.fit(X_multi_scaled, y)

# --- GRAFİKLER ---
plt.figure(figsize=(12, 5))

# Grafik 1: Basit Regresyon
plt.subplot(1, 2, 1)
plt.scatter(X_simple, y, color='blue', label='Veriler')
plt.plot(X_simple, model_simple.predict(X_simple_scaled), color='red', label='Regresyon Hattı')
plt.title('A. Basit Doğrusal Regresyon\n(Fiyat vs Satış)')
plt.xlabel('Fiyat')
plt.ylabel('Satış')
plt.legend()

# Grafik 2: Çoklu Regresyon Hata Payı (Tahmin vs Gerçek)
plt.subplot(1, 2, 2)
plt.scatter(y, model_multi.predict(X_multi_scaled), color='green')
plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--', lw=2)
plt.title('B. Çoklu Doğrusal Regresyon\n(Gerçek vs Tahmin)')
plt.xlabel('Gerçek Satış')
plt.ylabel('Tahmin Edilen Satış')

plt.tight_layout()
plt.show()

print(f"Basit Regresyon Skoru: {model_simple.score(X_simple_scaled, y):.4f}")
print(f"Çoklu Regresyon Skoru: {model_multi.score(X_multi_scaled, y):.4f}")











