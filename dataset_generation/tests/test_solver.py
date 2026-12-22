import numpy as np
from solvers.rk4 import solve


def test_pulse(config):
    x = np.zeros((2,400))
    x[1,50:350] = 10
    v = solve(x,config['neuron'],.1,4)['voltage']
    assert np.abs(v[0]+65).max()<.01
    np.testing.assert_array_equal(v[0,:51],v[1,:51])
    assert v[1].max()>30
    assert ((v[1,:-1]<0)&(v[1,1:]>=0)).sum()==2
