"""Named quadratic designs must retain the array backend's arithmetic."""
import numpy as np
import pytest
from numpy.testing import assert_array_equal, assert_allclose
from quantilemix import fit_quadratic_bootstrap, fit_quadratic_bootstrap_formula


def data():
    rng = np.random.default_rng(410)
    x = rng.integers(0, 4, size=(100, 2)).astype(float)
    z = rng.integers(0, 2, size=100)
    y = 1 + x[:, 0] - .3*x[:, 1] + .2*x[:, 0]**2 + z + rng.normal(size=100)
    return dict(y=y, a=x[:, 0], b=x[:, 1], group=np.where(z, 'B', 'A'))


@pytest.mark.parametrize('pairwise,covariate', [(False, False), (True, False),
                                              (False, True), (True, True)])
def test_formula_matches_explicit_quadratic_design(pairwise, covariate):
    d = data()
    options = dict(q=None, B=4, seed=23, pairwise_interactions=pairwise,
                   covariate_interactions=covariate)
    result = fit_quadratic_bootstrap_formula('y ~ a + b + C(group)', d, ['a', 'b'], **options)
    direct = fit_quadratic_bootstrap(d['y'], np.column_stack((d['a'], d['b'])),
                                    (d['group'] == 'B')[:, None].astype(float), **options)
    assert_array_equal(result.bootstrap_coefficients, direct.bootstrap_coefficients)
    assert_array_equal(result.psi, direct.psi)
    assert_allclose(result.predict_data(d), direct.fitted_values, atol=1e-12)
    assert result.categorical_levels == {'group': ('A', 'B')}
    assert result.training_row_indices == tuple(range(100))
    assert result.original_row_count == 100
    assert_array_equal(result.transform_data({'b': d['b'], 'a': d['a']}).scores, direct.scores)
    with pytest.raises(ValueError, match='unseen'):
        result.predict_data(dict(a=[1.], b=[2.], group=['C']))


def test_formula_drop_retains_rows_and_rejects_unsupported_arguments():
    d = data()
    d['y'][2] = np.nan
    result = fit_quadratic_bootstrap_formula('y ~ a + b', d, ['a', 'b'],
                                           q=None, B=4, seed=23, missing='drop')
    assert result.original_row_count == 100
    assert result.training_row_indices == tuple(i for i in range(100) if i != 2)
    for argument in ('weights', 'clusters'):
        with pytest.raises(TypeError):
            fit_quadratic_bootstrap_formula('y ~ a + b', d, ['a', 'b'], **{argument: [1]*100})
    with pytest.raises(ValueError, match='only simple'):
        fit_quadratic_bootstrap_formula('y ~ a * b', d, ['a', 'b'])
