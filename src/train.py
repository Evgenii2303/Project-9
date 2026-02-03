import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os

from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_absolute_error

np.random.seed(42)
os.makedirs("results", exist_ok=True)

# =====================================================
# 1️⃣ Генерация данных (имитация FAO)
# =====================================================
n = 1500

soil_ph = np.random.uniform(5.5, 7.5, n)
soil_N = np.random.uniform(10, 60, n)
soil_P = np.random.uniform(5, 40, n)
soil_K = np.random.uniform(10, 50, n)

rain = np.random.uniform(200, 900, n)
temp = np.random.uniform(15, 30, n)

prev_yield = np.random.uniform(2, 5, n)

# ---- оптимальные дозы (скрытая формула симуляции)
N_opt = np.clip(70 - soil_N + 0.01*rain, 0, 100)
P_opt = np.clip(45 - soil_P + 0.02*prev_yield, 0, 80)
K_opt = np.clip(60 - soil_K + 0.5*soil_ph, 0, 90)

# ---- базовый урожай
yield_base = (
    2 +
    0.015*soil_N +
    0.01*soil_P +
    0.012*soil_K +
    0.003*rain +
    0.1*prev_yield
)

# ---- урожай при оптимальном удобрении
yield_opt = yield_base + 0.02*(N_opt + P_opt + K_opt)


df = pd.DataFrame({
    "ph": soil_ph,
    "soil_N": soil_N,
    "soil_P": soil_P,
    "soil_K": soil_K,
    "rain": rain,
    "temp": temp,
    "prev_yield": prev_yield,

    "N_rec": N_opt,
    "P_rec": P_opt,
    "K_rec": K_opt,

    "yield_base": yield_base,
    "yield_opt": yield_opt
})

# =====================================================
# 2️⃣ Multi-output regression (MLP)
# =====================================================

X = df[["ph","soil_N","soil_P","soil_K","rain","temp","prev_yield"]]
y = df[["N_rec","P_rec","K_rec"]]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = MLPRegressor(
    hidden_layer_sizes=(64,32),
    max_iter=800
)

model.fit(X_train, y_train)

pred = model.predict(X_test)

mae = mean_absolute_error(y_test, pred)
print("MAE:", mae)

# =====================================================
# 3️⃣ Симуляция урожая
# =====================================================

yield_before = df["yield_base"].mean()

yield_after = (
    2 +
    0.015*(X_test["soil_N"] + pred[:,0]) +
    0.01*(X_test["soil_P"] + pred[:,1]) +
    0.012*(X_test["soil_K"] + pred[:,2]) +
    0.003*X_test["rain"] +
    0.1*X_test["prev_yield"]
).mean()

print("Yield before:", yield_before)
print("Yield after:", yield_after)

# =====================================================
# 4️⃣ Визуализация
# =====================================================

plt.bar(["Before","After"], [yield_before, yield_after])
plt.ylabel("Yield")
plt.title("Yield improvement after fertilizer recommendation")
plt.savefig("results/yield_comparison.png")
plt.close()

# =====================================================
# 5️⃣ Сохранение метрик
# =====================================================

with open("results/metrics.txt","w") as f:
    f.write(f"MAE (NPK prediction): {mae}\n")
    f.write(f"Yield before: {yield_before}\n")
    f.write(f"Yield after: {yield_after}\n")
    f.write(f"Improvement: {yield_after-yield_before}\n")

print("Saved results/")
