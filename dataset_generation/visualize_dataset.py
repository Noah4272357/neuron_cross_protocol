import argparse
import json
from pathlib import Path
import h5py
import numpy as np
from currents.base import grid
from utils.visualization import COLORS, panels, save


def visualize(path):
    root = Path(path).parent/'figures'
    root.mkdir(exist_ok=True)
    with h5py.File(path) as f:
        cfg = json.loads(f.attrs['config'])
        names = cfg['dataset']['protocols']
        t,w,_ = grid(cfg['simulation'])
        mu,sd = f['shared/mu'][:],f['shared/sigma'][:]
        idx = int(np.argmin((mu-6)**2+(sd-3)**2))
        label = f'Paired trial {idx}    |    nominal mean {mu[idx]:.2f}, SD {sd[idx]:.2f} µA/cm²'
        for key,unit in [('current','Current density (µA/cm²)'),('voltage','Voltage (mV)')]:
            fig,axes = panels(names,1,unit+'    /    '+label)
            curves = [f[name+'/'+key][idx] for name in names]
            for ax,name,x in zip(axes[:,0],names,curves):
                ax.axvspan(t[w.start],t[w.stop],color='#eef4f7')
                ax.plot(t,x,color=COLORS[name],lw=1.2,drawstyle='steps-post' if key=='current' else 'default')
                ax.set(xlim=(0,t[-1]+t[1]),ylim=(np.min(curves)-2,np.max(curves)+2))
            axes[-1,0].set_xlabel('Time (ms)')
            save(fig,root,key+'_examples')
        if cfg['output']['save_gating_variables']:
            for phase in (False,True):
                fig,axes = panels(names,3,('Phase portraits' if phase else 'Gate trajectories')+f'    /    trial {idx}')
                for row,name in zip(axes,names):
                    x = f[name+'/voltage'][idx] if phase else t
                    for ax,key in zip(row,'mhn'):
                        ax.plot(x,f[name+'/'+key][idx],lw=1,color=COLORS[name])
                        ax.set_ylim(-.03,1.03)
                        ax.set_title(key,fontsize=10)
                for ax in axes[-1]:
                    ax.set_xlabel('Voltage (mV)' if phase else 'Time (ms)')
                save(fig,root,'phase_portraits' if phase else 'gating_variables')
        if cfg['output']['save_statistics']:
            for kind,keys,labels in [
                ('current',['current_mean','current_std'],['Mean (µA/cm²)','SD (µA/cm²)']),
                ('spike',['spike_count','firing_rate'],['Spike count','Rate (Hz)'])]:
                fig,axes = panels(names,2,'Stimulation window    /    trials per bin')
                for col,key,label in zip(axes.T,keys,labels):
                    vals = [f[name+'/statistics/'+key][:] for name in names]
                    bins = np.histogram_bin_edges(np.concatenate(vals),bins=15)
                    for ax,name,x in zip(col,names,vals):
                        ax.hist(x,bins=bins,color=COLORS[name])
                    col[-1].set_xlabel(label)
                save(fig,root,kind+'_statistics')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset',required=True)
    visualize(parser.parse_args().dataset)
