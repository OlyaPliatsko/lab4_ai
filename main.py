import random
import numpy as np
import os
import matplotlib.pyplot as plt
from typing import List, Tuple, Dict


# 1. Генерація карти міст

def generate_map(n_cities: int) -> Tuple[np.ndarray, np.ndarray]:
    coords = np.random.randint(0, 100, size=(n_cities, 2))
    distances = np.zeros((n_cities, n_cities), dtype=int)

    for i in range(n_cities):
        for j in range(i + 1, n_cities):
            dx = coords[i][0] - coords[j][0]
            dy = coords[i][1] - coords[j][1]
            dist = int(round((dx ** 2 + dy ** 2) ** 0.5))

            if dist < 10:
                dist = 10
            elif dist > 100:
                dist = 100

            distances[i][j] = dist
            distances[j][i] = dist

    return distances, coords


# 2. Збереження карти у файл

def save_map(distances: np.ndarray, coords: np.ndarray, filename: str = "map.npz") -> None:
    """
    Зберігає матрицю відстаней і координати міст у файл.
    """
    np.savez(filename, distances=distances, coords=coords)
    print(f"Карту збережено у файл: {filename}")


# 3. Завантаження карти з файлу

def load_map(filename: str = "map.npz") -> Tuple[np.ndarray, np.ndarray]:
    """
    Завантажує матрицю відстаней і координати міст з файлу.
    """
    data = np.load(filename)
    distances = data["distances"]
    coords = data["coords"]
    print(f"Карту завантажено з файлу: {filename}")
    return distances, coords


# 4. Обчислення довжини маршруту

def path_length(path: List[int], distances: np.ndarray) -> int:
    """
    Обчислює повну довжину маршруту з поверненням у початкове місто.
    """
    total_length = 0

    for i in range(len(path) - 1):
        total_length += distances[path[i]][path[i + 1]]

    total_length += distances[path[-1]][path[0]]

    return int(total_length)


# 5. Вибір наступного міста

def choose_next_city(
    current_city: int,
    unvisited: List[int],
    pheromone: np.ndarray,
    distances: np.ndarray,
    alpha: float,
    beta: float
) -> int:
    """
    Вибирає наступне місто за ймовірнісним правилом.
    """
    weights = []

    for city in unvisited:
        tau = pheromone[current_city][city] ** alpha
        eta = (1.0 / distances[current_city][city]) ** beta
        weights.append(tau * eta)

    weights = np.array(weights, dtype=float)
    probabilities = weights / np.sum(weights)

    next_city = np.random.choice(unvisited, p=probabilities)
    return int(next_city)


# 6. Побудова маршруту однією мурахою

def build_ant_path(
    distances: np.ndarray,
    pheromone: np.ndarray,
    alpha: float,
    beta: float
) -> Tuple[List[int], int]:
    """
    Одна мураха будує маршрут:
    стартує з випадкового міста,
    проходить усі міста по одному разу,
    повертається в початкове місто.
    """
    n_cities = len(distances)

    start_city = random.randint(0, n_cities - 1)
    path = [start_city]

    unvisited = list(range(n_cities))
    unvisited.remove(start_city)

    while unvisited:
        current_city = path[-1]
        next_city = choose_next_city(
            current_city=current_city,
            unvisited=unvisited,
            pheromone=pheromone,
            distances=distances,
            alpha=alpha,
            beta=beta
        )
        path.append(next_city)
        unvisited.remove(next_city)

    length = path_length(path, distances)
    return path, length


# 7. Мурашиний алгоритм

def ant_colony_optimization(
    distances: np.ndarray,
    n_ants: int,
    n_iterations: int,
    alpha: float,
    beta: float,
    rho: float,
    q: float = 100.0
) -> Tuple[List[int], int, List[int]]:
    """
    Основний мурашиний алгоритм.
    Повертає:
    - найкращий маршрут
    - довжину найкращого маршруту
    - історію найкращих значень по ітераціях
    """
    n_cities = len(distances)

    pheromone = np.ones((n_cities, n_cities), dtype=float)

    best_path = None
    best_length = float("inf")
    history = []

    for _ in range(n_iterations):
        all_paths = []

        for _ in range(n_ants):
            path, length = build_ant_path(
                distances=distances,
                pheromone=pheromone,
                alpha=alpha,
                beta=beta
            )

            all_paths.append((path, length))

            if length < best_length:
                best_length = length
                best_path = path.copy()

        # Випаровування феромону
        pheromone *= (1.0 - rho)

        # Додавання нового феромону
        for path, length in all_paths:
            delta_pheromone = q / length

            for i in range(len(path) - 1):
                a = path[i]
                b = path[i + 1]
                pheromone[a][b] += delta_pheromone
                pheromone[b][a] += delta_pheromone

            a = path[-1]
            b = path[0]
            pheromone[a][b] += delta_pheromone
            pheromone[b][a] += delta_pheromone

        history.append(int(best_length))

    return best_path, int(best_length), history


# 8. Друк інформації про карту

def print_map_info(distances: np.ndarray) -> None:
    n_cities = len(distances)
    print("\nІНФОРМАЦІЯ ПРО КАРТУ")
    print(f"Кількість міст: {n_cities}")
    print("Матриця відстаней:")
    print(distances)


# 9. Проведення 10 симуляцій

def run_10_simulations(distances: np.ndarray) -> List[Dict]:
    """
    Проводить 10 симуляцій на одній і тій самій карті.
    """
    experiments = [
        {"n_ants": 10, "rho": 0.1, "alpha": 1, "beta": 2, "iterations": 30},
        {"n_ants": 15, "rho": 0.2, "alpha": 1, "beta": 3, "iterations": 30},
        {"n_ants": 20, "rho": 0.3, "alpha": 1, "beta": 4, "iterations": 30},
        {"n_ants": 25, "rho": 0.4, "alpha": 1, "beta": 5, "iterations": 30},
        {"n_ants": 30, "rho": 0.5, "alpha": 2, "beta": 2, "iterations": 30},
        {"n_ants": 35, "rho": 0.6, "alpha": 2, "beta": 3, "iterations": 30},
        {"n_ants": 40, "rho": 0.7, "alpha": 2, "beta": 4, "iterations": 30},
        {"n_ants": 45, "rho": 0.3, "alpha": 3, "beta": 2, "iterations": 30},
        {"n_ants": 50, "rho": 0.5, "alpha": 3, "beta": 3, "iterations": 30},
        {"n_ants": 55, "rho": 0.7, "alpha": 3, "beta": 4, "iterations": 30},
    ]

    results = []

    print("\n10 СИМУЛЯЦІЙ НА ОДНІЙ КАРТІ")

    for index, params in enumerate(experiments, start=1):
        print(
            f"\nСимуляція {index}: "
            f"ants={params['n_ants']}, "
            f"rho={params['rho']}, "
            f"alpha={params['alpha']}, "
            f"beta={params['beta']}"
        )

        best_path, best_length, history = ant_colony_optimization(
            distances=distances,
            n_ants=params["n_ants"],
            n_iterations=params["iterations"],
            alpha=params["alpha"],
            beta=params["beta"],
            rho=params["rho"]
        )

        result = {
            "simulation": index,
            "n_ants": params["n_ants"],
            "rho": params["rho"],
            "alpha": params["alpha"],
            "beta": params["beta"],
            "iterations": params["iterations"],
            "best_length": best_length,
            "best_path": best_path,
            "history": history
        }

        results.append(result)

        print(f"Найкраща довжина маршруту: {best_length}")
        print(f"Найкращий маршрут: {best_path}")

    return results


# 10. Виведення таблиці результатів

def print_results_table(results: List[Dict]) -> None:
    print("\nПІДСУМКОВА ТАБЛИЦЯ РЕЗУЛЬТАТІВ")

    header = (
        f"{'№':<4}"
        f"{'Мурах':<10}"
        f"{'rho':<10}"
        f"{'alpha':<10}"
        f"{'beta':<10}"
        f"{'Ітерації':<12}"
        f"{'Найкраща довжина':<20}"
    )
    print(header)
    print("-" * 100)

    for r in results:
        row = (
            f"{r['simulation']:<4}"
            f"{r['n_ants']:<10}"
            f"{r['rho']:<10}"
            f"{r['alpha']:<10}"
            f"{r['beta']:<10}"
            f"{r['iterations']:<12}"
            f"{r['best_length']:<20}"
        )
        print(row)


# 11. Аналіз результатів

def analyze_results(results: List[Dict]) -> None:
    best_result = min(results, key=lambda x: x["best_length"])
    worst_result = max(results, key=lambda x: x["best_length"])

    print("\nАНАЛІЗ РЕЗУЛЬТАТІВ")

    print("\nНайкращий результат:")
    print(
        f"Симуляція {best_result['simulation']}: "
        f"довжина = {best_result['best_length']}, "
        f"ants = {best_result['n_ants']}, "
        f"rho = {best_result['rho']}, "
        f"alpha = {best_result['alpha']}, "
        f"beta = {best_result['beta']}"
    )

    print("\nНайгірший результат:")
    print(
        f"Симуляція {worst_result['simulation']}: "
        f"довжина = {worst_result['best_length']}, "
        f"ants = {worst_result['n_ants']}, "
        f"rho = {worst_result['rho']}, "
        f"alpha = {worst_result['alpha']}, "
        f"beta = {worst_result['beta']}"
    )


# 12. Візуалізація найкращого шляху

def visualize_best_path(coords: np.ndarray, best_path: List[int], best_length: int) -> None:
    """
    Малює найкращий маршрут стрілочками.
    """
    plt.figure(figsize=(10, 8))

    # Малюємо міста
    for i, (x, y) in enumerate(coords):
        plt.scatter(x, y, s=80)
        plt.text(x + 1, y + 1, str(i), fontsize=10)

    # Малюємо переходи між містами
    for i in range(len(best_path) - 1):
        start = best_path[i]
        end = best_path[i + 1]

        x1, y1 = coords[start]
        x2, y2 = coords[end]

        plt.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops=dict(arrowstyle="->", lw=1.5)
        )

    # Повернення в початкове місто
    start = best_path[-1]
    end = best_path[0]
    x1, y1 = coords[start]
    x2, y2 = coords[end]

    plt.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops=dict(arrowstyle="->", lw=1.5)
    )

    # Виділяємо стартове місто
    start_city = best_path[0]
    x_start, y_start = coords[start_city]
    plt.scatter(x_start, y_start, s=220, marker="*", label="Стартове місто")

    plt.title(f"Найкращий маршрут\nДовжина маршруту: {best_length}")
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.grid(True)
    plt.legend()
    plt.show()


# 13. Головна програма

def main() -> None:
    filename = "map.npz"

    if os.path.exists(filename):
        user_choice = input(
            f"\nФайл '{filename}' вже існує.\n"
            "1 - завантажити карту з файлу\n"
            "2 - згенерувати нову карту\n"
            "Ваш вибір: "
        ).strip()

        if user_choice == "1":
            distances, coords = load_map(filename)
        else:
            n_cities = random.randint(25, 35)
            distances, coords = generate_map(n_cities)
            save_map(distances, coords, filename)
    else:
        print("\nФайл карти не знайдено. Буде створено нову карту.")
        n_cities = random.randint(25, 35)
        distances, coords = generate_map(n_cities)
        save_map(distances, coords, filename)

    print_map_info(distances)

    results = run_10_simulations(distances)
    print_results_table(results)
    analyze_results(results)

    best_result = min(results, key=lambda x: x["best_length"])
    visualize_best_path(
        coords=coords,
        best_path=best_result["best_path"],
        best_length=best_result["best_length"]
    )


if __name__ == "__main__":
    main()