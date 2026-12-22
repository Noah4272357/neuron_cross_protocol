import numpy as np
from currents.base import batch, FAMILIES, grid
from currents.sampling import sample


def test_protocols(config):
    shared,_ = sample(config)
    t,w,_ = grid(config['simulation'])
    for name in FAMILIES:
        x,p = batch(name,config,shared,range(64))
        np.testing.assert_array_equal(x[15:17],batch(name,config,shared,[15,16])[0])
        assert not x[:,:w.start].any() and not x[:,w.stop:].any()
        x = x[:,w].astype(float)
        if name != 'ou':
            np.testing.assert_allclose(x.mean(1),shared['mu'],atol=1e-6)
            np.testing.assert_allclose(x.std(1),shared['sigma'],atol=1e-6)
        if name=='square':
            assert all(len(np.unique(row))==2 for row in x)
            np.testing.assert_allclose((x>x.mean(1,keepdims=True)).mean(1),p['duty_ratio'])
        elif name=='ramp':
            assert (np.sign(np.diff(x))==p['direction'][:,None]).all()
        elif name=='triangle':
            np.testing.assert_array_equal(abs(np.fft.rfft(x)[:,1:]).argmax(1)+1,p['num_cycles'])
        else:
            y = (x-shared['mu'][:,None])/shared['sigma'][:,None]
            a = np.exp(-t[1]/p['tau'][:,None])
            z = (y[:,1:]-a*y[:,:-1])/np.sqrt(1-a*a)
            assert abs(z.mean())<.015 and abs(z.std()-1)<.015
            assert abs(np.mean(z[:,1:]*z[:,:-1]))<.015
