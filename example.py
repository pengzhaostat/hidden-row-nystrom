"""Ten leading eigenvalues of a Gaussian kernel matrix from one product with 48 random vectors."""
import numpy as np

from hidden_row import Sketch

rng = np.random.default_rng(0)
X = rng.standard_normal((2000, 5))
squares = (X ** 2).sum(1)
A = np.exp(-np.maximum(squares[:, None] + squares - 2 * X @ X.T, 0) / 4)

Omega = rng.standard_normal((len(A), 48))
sketch = Sketch(lambda V: A @ V, Omega, q=1)

columns = [np.linalg.eigvalsh(A)[::-1][:10], sketch.ordinary(10), sketch.corrected(10, 'unit'), sketch.corrected(10)]
print('  i      exact   ordinary       unit   size-matched')
for i, row in enumerate(zip(*columns), 1):
    print('{:3d} {:10.3f} {:10.3f} {:10.3f} {:14.3f}'.format(i, *row))
