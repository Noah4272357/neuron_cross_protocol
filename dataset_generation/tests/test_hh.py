import numpy as np
from models.hodgkin_huxley import rates, initial, rhs


def test_rates_and_rest(config):
    a,b = rates(np.array([-40.,-55.]))
    assert a[0,0]==1 and a[2,1]==.1
    p = config['neuron']
    drift = rhs(initial(1,p),0,p)
    np.testing.assert_allclose(drift[1:],0,atol=1e-14)
    np.testing.assert_allclose(drift[0],.00422370918,atol=1e-9)
