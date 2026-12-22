import numpy as np
from models.hodgkin_huxley import initial, rhs


def solve(current, p, dt, sub):
    """State at each left endpoint. Hold each current fixed over all RK stages."""
    z = initial(len(current), p)
    out = np.empty((4,*current.shape))
    step = dt/sub
    with np.errstate(over='raise', invalid='raise', divide='raise'):
        for j, i in enumerate(current.T):
            out[:,:,j] = z
            if j == current.shape[1]-1:
                break
            for _ in range(sub):
                k = rhs(z,i,p)
                l = rhs(z+step*k/2,i,p)
                m = rhs(z+step*l/2,i,p)
                q = rhs(z+step*m,i,p)
                z += step/6*(k+2*l+2*m+q)
    return dict(zip(('voltage','m','h','n'),out))
