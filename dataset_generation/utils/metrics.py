import numpy as np


def statistics(current, voltage, window, dt):
    x = current[:,window].astype(float)
    up = ((voltage[:,:-1]<0)&(voltage[:,1:]>=0))[:,window]
    count = up.sum(1).astype('int32')
    first = up.argmax(1) + window.start
    before = voltage[np.arange(len(x)), first].astype(float)
    after = voltage[np.arange(len(x)), first+1].astype(float)
    frac = np.divide(-before, after-before, out=np.zeros_like(before), where=count>0)
    latency = np.where(count, (first-window.start+frac)*dt, np.nan)
    return dict(current_mean=x.mean(1), current_std=x.std(1), current_min=x.min(1),
                current_max=x.max(1), spike_count=count, firing_rate=count*1000/(dt*x.shape[1]),
                first_spike_latency=latency)
