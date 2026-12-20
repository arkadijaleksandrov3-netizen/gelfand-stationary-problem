"""
Numerical study of the Gelfand problem on an interval, disk and ball.

Dependencies: numpy, scipy, matplotlib.
Run: python gelfand_numerics.py

The script creates a 'figures' directory with solution branches and profiles.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq, root

OUTPUT_DIR = Path("figures")
OUTPUT_DIR.mkdir(exist_ok=True)

N = 100          # число ячеек / узлов
ARC_STEP = 0.035 # шаг псевдодугового продолжения
MAX_STEPS = 380  # максимальное число шагов продолжения


def interval_matrix(n):
    """Центральная конечно-разностная аппроксимация Лапласиана на (0, 1)."""
    h = 1.0 / (n + 1)
    diagonal = -2.0 * np.ones(n) / h**2
    off_diagonal = np.ones(n - 1) / h**2
    matrix = (np.diag(diagonal)
              + np.diag(off_diagonal, 1)
              + np.diag(off_diagonal, -1))
    grid = np.linspace(h, 1.0 - h, n)
    return matrix, grid


def radial_matrix(n, dimension):
    """Конечно-объёмный радиальный Лапласиан на единичном круге/шаре.

    Неизвестные расположены в центрах ячеек. Поток через r=0 равен нулю;
    условие Дирихле u(1)=0 задаётся на расстоянии h/2 от центра последней ячейки.
    """
    h = 1.0 / n
    radius = (np.arange(n) + 0.5) * h
    matrix = np.zeros((n, n))

    for i in range(n):
        left_face = i * h
        right_face = (i + 1) * h
        denominator = h**2 * radius[i]**(dimension - 1)

        right_coefficient = right_face**(dimension - 1) / denominator
        if i < n - 1:
            matrix[i, i] -= right_coefficient
            matrix[i, i + 1] += right_coefficient
        else:
            # u(1)=0 на расстоянии h/2 от центра последней ячейки
            boundary_coefficient = (
                right_face**(dimension - 1)
                / ((h / 2.0) * h * radius[i]**(dimension - 1))
            )
            matrix[i, i] -= boundary_coefficient

        if i > 0:
            left_coefficient = left_face**(dimension - 1) / denominator
            matrix[i, i] -= left_coefficient
            matrix[i, i - 1] += left_coefficient

    return matrix, radius


def exact_interval_branch(parameter):
    """Точная одномерная ветвь, параметризованная значением a."""
    lam = 2.0 * parameter**2 / np.cosh(parameter / 2.0)**2
    x = np.linspace(0.0, 1.0, 400)
    u = 2.0 * np.log(
        np.cosh(parameter / 2.0)
        / np.cosh(parameter * (x - 0.5))
    )
    return lam, x, u


def exact_critical_point():
    """Находит корень a*tanh(a/2)=2 и соответствующее критическое lambda."""
    a_star = brentq(
        lambda a: a * np.tanh(a / 2.0) - 2.0, 1.0, 5.0
    )
    lambda_star = 2.0 * a_star**2 / np.cosh(a_star / 2.0)**2
    return a_star, lambda_star


def continuation(matrix, grid, geometry, arc_step=ARC_STEP,
                 max_steps=MAX_STEPS):
    """Построение ветви решений F(u, lambda)=0 методом псевдодугового продолжения."""
    size = len(grid)

    def residual(u, lam):
        return matrix @ u + lam * np.exp(u)

    def jacobian(u, lam):
        return matrix + np.diag(lam * np.exp(u))

    # Тривиальное состояние — естественная стартовая точка при lambda=0.
    state = np.r_[np.zeros(size), 0.0]
    bordered = np.column_stack((jacobian(state[:-1], state[-1]),
                                np.exp(state[:-1])))
    _, _, right_vectors = np.linalg.svd(bordered, full_matrices=True)
    tangent = right_vectors[-1]
    if tangent[-1] < 0.0:
        tangent = -tangent
    tangent /= np.linalg.norm(tangent)
    branch = [state.copy()]

    for _ in range(max_steps):
        predictor = state + arc_step * tangent

        def augmented_residual(candidate):
            u, lam = candidate[:-1], candidate[-1]
            arc_condition = np.dot(tangent, candidate - predictor)
            return np.r_[residual(u, lam), arc_condition]

        def augmented_jacobian(candidate):
            u, lam = candidate[:-1], candidate[-1]
            return np.block([
                [jacobian(u, lam), np.exp(u)[:, None]],
                [tangent[None, :]],
            ])

        correction = root(
            augmented_residual,
            predictor,
            jac=augmented_jacobian,
            method="hybr",
            options={"xtol": 1e-9, "maxfev": 3000},
        )
        if (not correction.success
                and np.linalg.norm(augmented_residual(correction.x)) > 1e-7):
            break

        new_state = correction.x
        u_new, lambda_new = new_state[:-1], new_state[-1]
        bordered = np.column_stack((jacobian(u_new, lambda_new),
                                    np.exp(u_new)))
        _, _, right_vectors = np.linalg.svd(bordered, full_matrices=True)
        new_tangent = right_vectors[-1]
        if np.dot(new_tangent, tangent) < 0.0:
            new_tangent = -new_tangent
        new_tangent /= np.linalg.norm(new_tangent)

        state, tangent = new_state, new_tangent
        branch.append(state.copy())
        if lambda_new < 0.0 or np.max(u_new) > 30.0:
            break

    branch = np.asarray(branch)
    maximum = np.max(branch[:, :-1], axis=1)

    # График ветви решений
    plt.figure()
    plt.plot(branch[:, -1], maximum, "-o", markersize=2.5, linewidth=1.2)
    plt.xlabel(r"$\lambda$")
    plt.ylabel(r"$\|u\|_\infty$")
    plt.title(f"Solution branch: {geometry}")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / f"branch_{geometry}.png", dpi=180)
    plt.close()

    # График профилей решений
    selected = np.unique(np.linspace(0, len(branch) - 1, 5).astype(int))
    plt.figure()
    for index in selected:
        plt.plot(grid, branch[index, :-1],
                 label=fr"$\lambda={branch[index, -1]:.3f}$")
    plt.xlabel("r" if geometry != "interval" else "x")
    plt.ylabel("u")
    plt.title(f"Solution profiles: {geometry}")
    plt.legend(fontsize=8)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / f"profiles_{geometry}.png", dpi=180)
    plt.close()
    return branch


def plot_exact_interval_branch(lambda_star):
    """График аналитической ветви на отрезке по точной параметризации."""
    parameter = np.linspace(0.01, 8.0, 600)
    lam = 2.0 * parameter**2 / np.cosh(parameter / 2.0)**2
    maximum = 2.0 * np.log(np.cosh(parameter / 2.0))

    plt.figure()
    plt.plot(lam, maximum, linewidth=1.7)
    plt.axvline(lambda_star, linestyle="--",
                label=fr"$\lambda_*={lambda_star:.5f}$")
    plt.xlabel(r"$\lambda$")
    plt.ylabel(r"$u(1/2)=\|u\|_\infty$")
    plt.title("Exact solution branch on the interval")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "branch_interval_exact.png", dpi=180)
    plt.close()


def main():
    a_star, lambda_star = exact_critical_point()
    print(f"One-dimensional critical point: a*={a_star:.10f}")
    print(f"Critical parameter: lambda*={lambda_star:.10f}")
    plot_exact_interval_branch(lambda_star)

    matrix, grid = interval_matrix(N)
    continuation(matrix, grid, "interval")

    for dimension, geometry in ((2, "disk"), (3, "ball")):
        matrix, grid = radial_matrix(N, dimension)
        continuation(matrix, grid, geometry)

    print(f"Figures saved in: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()