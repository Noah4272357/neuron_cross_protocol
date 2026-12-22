"""Classical squid HH kinetics at 6.3 degrees C, mV, ms, microamp/cm²."""
import numpy as np


def ratio(x):
    return np.divide(x, -np.expm1(-x), out=np.ones_like(x), where=x!=0)


def rates(v):
    a = np.array([ratio((v+40)/10), .07*np.exp(-(v+65)/20), .1*ratio((v+55)/10)])
    b = np.array([4*np.exp(-(v+65)/18), 1/(1+np.exp(-(v+35)/10)), .125*np.exp(-(v+65)/80)])
    return a,b


def initial(n, p):
    v = np.full(n, p['V_init'], dtype=float)
    a,b = rates(v)
    return np.vstack((v,a/(a+b)))


def rhs(z, current, p):
    v,m,h,n = z
    a,b = rates(v)
    dv = (current - p['g_Na']*m**3*h*(v-p['E_Na'])
          - p['g_K']*n**4*(v-p['E_K']) - p['g_L']*(v-p['E_L']))/p['C_m']
    return np.vstack((dv, a*(1-z[1:])-b*z[1:]))
