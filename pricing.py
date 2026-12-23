"""Reinforcement Learning-Based Competitive Pricing Optimization
Two food delivery platforms learn delivery fees with Q-learning."""
import numpy as np
import matplotlib.pyplot as plt

# 1. Platforms and business environment (all money in rupees; assumed values)
PLATFORMS = {
    "QuickBite": {"appeal": 2.2, "commission": 60, "cost": 55},
    "FoodDash":  {"appeal": 2.0, "commission": 60, "cost": 52},
}
NAMES = list(PLATFORMS)
MARKET_SIZE = 1000        # potential customers per day
PRICE_SENSITIVITY = 0.06  # how strongly a higher fee puts customers off

# 2. Delivery fee actions
FEES = [10, 20, 30, 40, 50, 60]
N = len(FEES)

# 3. Demand model: multinomial logit with a "do not order" option
def demand(fee_a, fee_b):
    u = np.array([PLATFORMS[n]["appeal"] - PRICE_SENSITIVITY * f
                  for n, f in zip(NAMES, (fee_a, fee_b))])
    return MARKET_SIZE * np.exp(u) / (1 + np.exp(u).sum())

# 4. Market simulator
def simulate(a, b, rng=None):
    """a, b are action indexes. Returns orders, revenue, profit per platform."""
    fees = np.array([FEES[a], FEES[b]])
    orders = demand(*fees)
    if rng is not None:                      # day-to-day randomness
        orders = rng.poisson(orders)
    revenue = orders * (fees + [PLATFORMS[n]["commission"] for n in NAMES])
    profit = revenue - orders * [PLATFORMS[n]["cost"] for n in NAMES]
    return orders, revenue, profit

# 5. Q-learning. State = both platforms' fees on the previous day
def train(seed, days=200_000, alpha=0.1, gamma=0.9):
    rng = np.random.default_rng(seed)
    Q = np.zeros((2, N * N, N))
    state = rng.integers(N * N)
    history = np.zeros((days, 4))            # fee A, fee B, profit A, profit B
    for t in range(days):
        eps = max(0.01, np.exp(-t / (days / 6)))
        acts = [rng.integers(N) if rng.random() < eps else int(Q[i, state].argmax())
                for i in range(2)]
        profit = simulate(*acts, rng=rng)[2]
        nxt = acts[0] * N + acts[1]
        for i in range(2):
            target = profit[i] + gamma * Q[i, nxt].max()
            Q[i, state, acts[i]] += alpha * (target - Q[i, state, acts[i]])
        history[t] = FEES[acts[0]], FEES[acts[1]], *profit
        state = nxt
    return Q, history

# 6. Evaluation
def benchmarks():
    P = np.array([[simulate(a, b)[2] for b in range(N)] for a in range(N)])
    nash = [(a, b) for a in range(N) for b in range(N)
            if P[a, b, 0] >= P[:, b, 0].max() and P[a, b, 1] >= P[a, :, 1].max()]
    joint = np.unravel_index(P.sum(axis=2).argmax(), (N, N))
    return P, nash, joint

def show(label, a, b):
    orders, revenue, profit = simulate(a, b)
    print(f"\n{label}")
    for i, n in enumerate(NAMES):
        print(f"  {n:10s} fee Rs {FEES[(a, b)[i]]:>2}  orders {orders[i]:5.0f}  "
              f"revenue Rs {revenue[i]:8.0f}  profit Rs {profit[i]:8.0f}")

if __name__ == "__main__":
    P, nash, joint = benchmarks()
    for a, b in nash:
        show("Competitive benchmark (Nash equilibrium)", a, b)
    show("Cooperative benchmark (highest total profit)", *joint)

    results = []
    for seed in range(5):
        Q, history = train(seed)
        last = history[-10_000:].mean(axis=0)
        results.append(last)
        print(f"\nRun {seed + 1}: average fees {last[0]:.1f} / {last[1]:.1f}, "
              f"average daily profit {last[2]:.0f} / {last[3]:.0f}")
        if seed == 0:
            first_history = history
            days = np.arange(1, len(history) + 1)
            np.savetxt("training_data.csv", np.column_stack([days, history]),
                       delimiter=",", fmt="%d", comments="",
                       header="day,quickbite_fee,fooddash_fee,quickbite_profit,fooddash_profit")
    mean = np.mean(results, axis=0)
    print("\nLearned result, mean of 5 runs:")
    for i, n in enumerate(NAMES):
        print(f"  {n}: fee Rs {mean[i]:.1f}, profit Rs {mean[2 + i]:.0f}")

    window = 2000
    smooth = lambda x: np.convolve(x, np.ones(window) / window, mode="valid")
    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    for i, n in enumerate(NAMES):
        axes[0].plot(smooth(first_history[:, i]), label=n)
        axes[1].plot(smooth(first_history[:, 2 + i]), label=n)
    axes[0].set_ylabel("Delivery fee (Rs)")
    axes[1].set_ylabel("Daily profit / reward (Rs)")
    axes[1].set_xlabel("Training day")
    for ax in axes:
        ax.legend()
    plt.tight_layout()
    plt.savefig("learning_curves.png", dpi=150)
    plt.show()
