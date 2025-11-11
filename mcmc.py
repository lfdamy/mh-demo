import numpy as np

def target(x):
    """Standard normal probability density (unnormalized)."""
    return np.exp(-0.5 * x**2)

def metropolis_hastings(n_samples=5000, proposal_std=1.0, seed=42):
    """Simple Metropolis–Hastings sampler."""
    np.random.seed(seed)
    samples = np.zeros(n_samples)
    x = 0.0  # start value

    for i in range(1, n_samples):
        x_proposal = np.random.normal(x, proposal_std)
        acceptance = target(x_proposal) / target(x)
        if np.random.rand() < acceptance:
            x = x_proposal
        samples[i] = x

    return samples

if __name__ == "__main__":
    s = metropolis_hastings()
    burnin = 1000
    s_eff = s[burnin:]  # discard first 1000 samples
    print(f"After burn-in ({burnin} samples):")
    print(f"Mean = {np.mean(s_eff):.3f}, Std = {np.std(s_eff):.3f}")
    print("Metropolis–Hastings run complete!")
