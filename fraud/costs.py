"""Business-cost view of a fraud model.

Every flagged transaction is reviewed by an analyst (REVIEW_COST each).
Every missed fraud loses its full amount.
    total cost = REVIEW_COST * (#flagged) + sum(amount of missed frauds)
"""
import numpy as np

REVIEW_COST = 5.0   # EUR per manual review — an assumption; change it to see how the threshold moves


def total_cost(y, proba, amount, threshold, review_cost=REVIEW_COST) -> float:
    flagged = proba >= threshold
    missed = (y == 1) & ~flagged
    return float(review_cost * flagged.sum() + amount[missed].sum())


def best_threshold(y, proba, amount, review_cost=REVIEW_COST, grid=None):
    grid = np.unique(np.concatenate([np.linspace(0.001, 0.999, 999), [0.5]])) if grid is None else grid
    costs = np.array([total_cost(y, proba, amount, t, review_cost) for t in grid])
    i = int(costs.argmin())
    return float(grid[i]), grid, costs
