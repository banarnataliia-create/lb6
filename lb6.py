import numpy as np

projects = ["x1", "x2", "x3", "x4"]
F = np.array([
    [8, 2, 4],
    [6, 7, 5],
    [4, 7, 5],
    [3, 5, 6]
], dtype=float)

P = np.array([1/2, 1/3, 1/6])

B_plus = F @ P

D_minus = np.array([
    np.sum(P * (F[k] - B_plus[k])**2) for k in range(len(projects))
])

print("Вектор B+ (сподіваний прибуток):", np.round(B_plus, 4))
print("Вектор D- (дисперсія):          ", np.round(D_minus, 4))

for i, name in enumerate(projects):
    is_pareto_opt = all(
        (B_plus[i] >= B_plus[j] and D_minus[i] <= D_minus[j])
        for j in range(len(projects)) if i != j
    )
    if is_pareto_opt:
        print(f"\nРішення {name} є строго оптимальним за Парето!")

B_norm = (B_plus - np.min(B_plus)) / (np.max(B_plus) - np.min(B_plus))
D_norm = (np.max(D_minus) - D_minus) / (np.max(D_minus) - np.min(D_minus))

FI_norm = np.column_stack((B_norm, D_norm))
U = np.array([0.5, 0.5])
total_score = FI_norm @ U

print("\nНормалізована матриця FI_H:")
print(np.round(FI_norm, 4))
print("Інтегральний рейтинг (при рівних вагах):", np.round(total_score, 4))
print(f"Оптимальне рішення: {projects[np.argmax(total_score)]}")