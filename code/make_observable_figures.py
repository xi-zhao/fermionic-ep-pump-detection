"""Observable-focused figures; use only saved validated dynamics and spectra."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator

from make_figures import COLORS, MARKERS, LINESTYLES, MUTED, panel_label, save
from spectral_analysis import constants

ROOT = Path(__file__).resolve().parents[1]


def observable_dynamics(*, plot_only=False):
  data = json.loads((ROOT/'data/verified_observables.json').read_text())
  row = next(r for r in data['curves'] if r['n']==12)
  t = np.array(row['time'])
  theory = row['theory']
  amplitudes = row['modal_amplitudes']
  fig, axes = plt.subplots(1,3,figsize=(7.05,2.3),layout='constrained')
  fig.get_layout_engine().set(w_pad=.035, h_pad=.04, wspace=.035)
  for name,key,amplitude,color,marker,label in [
    ('density','density_deviation','density_asymptotic_amplitude',COLORS[0],'o',r'$N/n-\nu_*$'),
    ('imbalance','imbalance','imbalance_asymptotic_amplitude',COLORS[1],'s',r'$D=n_1-n_2$')]:
    y=np.array(row[key]); norm=y[0]
    axes[0].semilogy(t,y/norm,color=color,lw=1.35,label=label)
    points=np.arange(0,len(t),20)
    axes[0].scatter(t[points],y[points]/norm,s=15,marker=marker,color=color,edgecolors='white',linewidths=.4,zorder=3)
    asym=amplitudes[amplitude]*np.exp(-theory[name]*t)/norm
    mask=t>=3
    axes[0].semilogy(t[mask],asym[mask],color='#333333',ls='--',lw=.75)
  axes[0].semilogy(t,np.exp(-theory['gap_all']*t),color=MUTED,lw=.95,ls=':',label=r'$e^{-\Delta_{\rm all}t}$')
  axes[0].set(xlabel=r'$\gamma t$',ylabel='Deviation / initial value',xlim=(0,8),ylim=(1e-6,1.5),xticks=[0,2,4,6,8],yticks=[1,1e-2,1e-4,1e-6])
  handles,labels=axes[0].get_legend_handles_labels()
  # Mirror the plotted marker shapes in the legend for grayscale reading.
  handles[:2]=[Line2D([],[],color=COLORS[i],marker=MARKERS[i],markersize=4,
                       markeredgecolor='white',markeredgewidth=.4) for i in range(2)]
  handles.append(Line2D([],[],color='#333333',ls='--',lw=.75))
  labels.append('Spectral tails')
  axes[0].legend(handles,labels,loc='lower left',handlelength=1.6,labelspacing=.25)

  for idx,eta in enumerate([0.,.1,1.]):
    effective=np.array(row['readouts'][str(eta)]['effective_rate'])
    axes[1].plot(t,effective,color=COLORS[idx],marker=MARKERS[idx],markevery=35,
                 linestyle=LINESTYLES[idx],markersize=4,markeredgecolor='white',
                 markeredgewidth=.4,label=rf'$\eta={eta:g}$')
  axes[1].axhline(theory['density'],lw=.75,ls='--',color=MUTED,zorder=0)
  axes[1].axhline(theory['imbalance'],lw=.75,ls='--',color=MUTED,zorder=0)
  axes[1].text(10.1,theory['density']+.025,r'$\Gamma_N$',fontsize=8)
  axes[1].text(10.1,theory['imbalance']-.06,r'$\Gamma_D$',fontsize=8)
  axes[1].set(xlabel=r'$\gamma t$',ylabel=r'$-\partial_t\ln|\langle O_\eta\rangle-\nu_*|/\gamma$',xlim=(0,12),ylim=(.75,1.79),xticks=[0,4,8,12],yticks=[.8,1.0,1.2,1.4,1.6])
  axes[1].legend(loc='lower left',handlelength=1.8)

  axes[2].semilogy(t,row['survival'],color=COLORS[0],lw=1.35)
  for time in [2,5,8]:
    j=np.argmin(abs(t-time));value=row['survival'][j]
    axes[2].scatter([time],[value],s=20,color=COLORS[0],edgecolors='white',linewidths=.4,zorder=3)
    mantissa,exponent=f'{value:.1e}'.split('e')
    axes[2].annotate(rf'${mantissa}\times10^{{{int(exponent)}}}$',(time,value),
                     xytext=(7,7) if time==2 else (-9,0),textcoords='offset points',
                     ha='left' if time==2 else 'right',
                     va='bottom' if time==2 else 'center',fontsize=7.5)
  axes[2].set(xlabel=r'$\gamma t$',ylabel=r'$P_{\rm surv}(t)$',xlim=(0,8.4),ylim=(1e-27,1.1),xticks=[0,2,4,6,8],yticks=[1,1e-6,1e-12,1e-18,1e-24])
  for ax in [axes[0],axes[2]]:
    ax.yaxis.set_minor_locator(NullLocator())
  for ax,letter,title in zip(axes,'abc',['Two observables','Readout weights','Survival probability']):
    panel_label(ax,letter,x=0,y=1.025)
    ax.text(.16,1.025,title,transform=ax.transAxes,va='bottom',fontsize=8.5)
  save(fig,'observable_dynamics')
  if not plot_only:
    with (ROOT/'data/observable_dynamics_table.csv').open('w') as f:
      writer=csv.writer(f,lineterminator='\n')
      writer.writerow(['time','density_deviation','imbalance','survival','rate_eta0','rate_eta0.1','rate_eta1'])
      for i,time in enumerate(t):
        writer.writerow([time,row['density_deviation'][i],row['imbalance'][i],row['survival'][i],
                         *[row['readouts'][str(eta)]['effective_rate'][i] for eta in [0.,.1,1.]]])


def rate_hierarchy(*, plot_only=False):
  perron=json.loads((ROOT/'data/verified_perron.json').read_text())
  precise=json.loads((ROOT/'data/verified_precision.json').read_text())
  lookup={(r['n'],r['d']):r for r in perron['points']}
  # Full column width for each panel keeps the ratio labels and symbols legible.
  fig,axes=plt.subplots(2,1,figsize=(3.375,2.45),sharex=True,layout='constrained')
  fig.get_layout_engine().set(h_pad=.035, hspace=.045)
  rows=[]
  for idx,d in enumerate([2,3,4]):
    ps=[r for r in precise['points'] if r['d']==d]
    ns=np.array([r['n'] for r in ps]);ratios_all=[];ratios_obs=[]
    for pr in ps:
      r=lookup[pr['n'],d]
      all_gap=min(pr['gap'],r['gap_one'])
      ratios_all.append(r['gap_two']/all_gap)
      ratios_obs.append(pr['gap']/r['gap_two'])
      rows.append([d,pr['n'],all_gap,r['gap_two'],pr['gap'],ratios_all[-1],ratios_obs[-1]])
    style=dict(color=COLORS[idx],marker=MARKERS[idx],linestyle=LINESTYLES[idx],
               markersize=4,markeredgecolor='white',markeredgewidth=.4,label=rf'$d={d}$',zorder=3)
    axes[0].plot(1/ns,ratios_all,**style)
    axes[1].plot(1/ns,ratios_obs,**style)
    limit=constants(d)['omega']
    axes[1].plot([0,.064],[limit,limit],color=COLORS[idx],ls=(0,(5,3)),lw=.75,zorder=1)
    axes[1].annotate(rf'$d={d}$',(1/ns[0],ratios_obs[0]),
                     xytext=(-6,-12 if d==4 else 2),textcoords='offset points',
                     ha='right',fontsize=8)
  axes[0].axhline(2,color=MUTED,ls=(0,(5,3)),lw=.75,zorder=1)
  axes[0].set(ylabel=r'$\Gamma_D/\Delta_{\rm all}$',ylim=(1.91,2.015),yticks=[1.92,1.96,2.00])
  axes[1].set(xlabel=r'$1/n$',ylabel=r'$\gamma q\delta_{n,d}/\Gamma_D$',ylim=(1.20,1.76),yticks=[1.2,1.4,1.6])
  for ax,letter,title in zip(axes,'ab',['Parity restriction','Internal spacing']):
    ax.set(xlim=(-.001,.068),xticks=[0,.02,.04,.06])
    panel_label(ax,letter,x=0,y=1.025)
    ax.text(.10,1.025,title,transform=ax.transAxes,va='bottom',fontsize=8.5)
  axes[0].legend(loc='lower left',ncol=3,handlelength=1.5,columnspacing=.9,handletextpad=.4)
  save(fig,'rate_hierarchy')
  if not plot_only:
    with (ROOT/'data/rate_hierarchy_table.csv').open('w') as f:
      writer=csv.writer(f,lineterminator='\n')
      writer.writerow(['d','n','gap_all_z1','Gamma_D_z1','delta_nd_z1','D_over_all','internal_over_D'])
      writer.writerows(rows)


if __name__=='__main__':
  parser=argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--plot-only',action='store_true',help='Regenerate figures without writing CSV tables.')
  args=parser.parse_args()
  observable_dynamics(plot_only=args.plot_only)
  rate_hierarchy(plot_only=args.plot_only)
