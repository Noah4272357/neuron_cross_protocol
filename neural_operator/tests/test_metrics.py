import numpy as np
from evaluation.spike_metrics import match, spikes, crossings


def test_matching():
    assert len(match([1, 1.3], [1.2], 0.5)) == 1
    assert len(match([1, 2], [1.8, 2.9], 1)) == 2
    assert np.isnan(spikes([], [], 1, 160)['spike_f1'])
    assert spikes([1], [1, 2], 1, 160)['spike_f1'] == 2 / 3
    np.testing.assert_allclose(crossings(np.array([-1, 1, -1, 1]), np.arange(4), 2, 3), [2.5])
