import numpy as np
import pytest
from scipy.optimize import check_grad

from doept import Optimizer, Space
from doept._surrogate import LogEI, _Posterior, best_theta, log_h, propose, sample_theta, transform


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    X = rng.random((25, 5))
    z = transform(np.sum((X - 0.4) ** 2, axis=1))
    return rng, X, z, _Posterior(X, z)


def test_posterior_gradient_and_batch(data):
    rng, _, _, post = data
    t = rng.normal(0, 0.5, 7)
    assert check_grad(lambda t: post.negative(t)[0], lambda t: post.negative(t)[1], t) < 1e-4
    np.testing.assert_allclose(post.log_density(t[None])[0], -post.negative(t)[0])


def test_acquisition_gradient(data):
    rng, X, z, post = data
    acq = LogEI(X, z, sample_theta(post, best_theta(post), 8, rng), z.min())
    x = rng.random(5)
    assert check_grad(lambda x: acq.with_gradient(x)[0], lambda x: acq.with_gradient(x)[1], x) < 1e-3
    np.testing.assert_allclose(acq(x[None])[0], acq.with_gradient(x)[0])


def test_log_h_reference_values():  # computed with 60 digits
    z = [2.0, -0.5, -1.5, -10.0, -40.0, -1000.0]
    expected = [0.6973835457882284, -1.6205162643873199, -3.52993592080571, -55.55312203612235, -808.29856835662,
                -500014.73445209116]
    np.testing.assert_allclose(log_h(np.array(z)), expected, rtol=1e-12)


def test_transform_keeps_the_order_and_tames_outliers():
    y = np.r_[np.linspace(0.2, 1.0, 20), 45.0]
    z = transform(y)
    assert (np.diff(z) > 0).all()
    assert z.max() < 0.9 * ((y - y.mean()) / y.std()).max()


@pytest.mark.parametrize("n_models", [0, 4])
def test_proposals_are_new_and_valid(n_models):
    space = Space({"c": ["a", "b", "c"], "x": (0.0, 1.0), "n": (1, 3)})
    assert space.numeric_columns == [3, 4]
    rng = np.random.default_rng(0)
    X = space.snap(rng.random((8, 3)))
    seen = {tuple(np.round(u, 9)) for u in X}
    u = propose(X, X[:, 1] + X[:, 0], space, seen, rng, n_models)
    np.testing.assert_allclose(space.snap(u), u)
    assert tuple(np.round(u, 9)) not in seen


def test_negative_n_models():
    with pytest.raises(ValueError):
        Optimizer({"x": (0.0, 1.0)}, 5, n_models=-1)
