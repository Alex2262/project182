import numpy as np
from chronos_ar1_tests import Model, ar, bayes_next

M = Model('amazon/chronos-bolt-mini', False)
g = np.random.default_rng(1)
n = 1024
a = g.uniform(-0.95, 0.95, n)
y = ar(g, a, 0.0, 2049)
groups = {'a > 0.5': a > 0.5, '|a| < 0.5': np.abs(a) < 0.5, 'a < -0.5': a < -0.5}
for t in [64, 256, 1024, 2048]:
    h = y[:, :t + 1]
    orc = a * h[:, -1]
    e = (M.next(h) - orc) ** 2
    eb = (bayes_next(h) - orc) ** 2
    print(t, '  '.join(f'{k}: chronos {e[m].mean():.4f} / bayes {eb[m].mean():.5f}' for k, m in groups.items()))