import numpy as np
import torch

from Setup import *

from scipy.interpolate import interp1d
from tarp import get_tarp_coverage
import arviz as az


import matplotlib
import seaborn as sns


targets = torch.load("./Results/"+f"{study_name}_targets.pt")
predicts = torch.load("./Results/"+f"{study_name}_predicts.pt")
originals = torch.load("./Results/"+f"{study_name}_originals.pt")
concentrations = torch.load("./Results/"+f"{study_name}_concentration.pt")
flow_Samples = torch.load("./Results/"+f"{study_name}_flowSample.pt")

def mean_std_plot():

    plt.clf()
    plt.errorbar(
        targets,
        predicts[:,0],
        yerr=predicts[:,1],
        fmt='o',
        markersize=2,
        alpha=0.5,
        label='Data points',
        zorder = 9,
        c = "blue"
    )

    plt.scatter(targets, originals, zorder=8, s=2, c = "red")

    plt.plot(targets, targets, zorder=10)

    plt.xlim(14, 15.5)
    plt.ylim(13.5, 15.5)    

    plt.savefig(f"../Plots/{study_name}_mean_std.png")

def concentration_std():
    plt.clf()
    plt.figure(figsize=(8,6))
    plt.scatter(targets, predicts[:,1], s=0.001)
    plt.ylabel("NF_std")
    plt.xlabel("True Mass")
    plt.ylim(0.03, 0.35)
    plt.savefig(f"../Plots/{study_name}_concentration_std.png", bbox_inches='tight')

def concentration_pmesh_plot():

    target = np.array(targets).squeeze()
    concentration = np.array(concentrations)
    NF_Std = np.array(predicts[:,1])

    print(concentration.min(), concentration.max())

    Concentration_mass = np.load(".//Results/Uchuu_Concentration_Mass.npy")
    Concentration_mean = np.load(".//Results/Uchuu_Concentration_Mean.npy")


    plt.clf()

    colorcode = concentration
    bins_x = 100
    bins_y = 100


    counts, xedges, yedges = np.histogram2d(
        target, NF_Std, bins=[bins_x, bins_y]
    )

    # reomove the effect of concentration evolution
    linear_extrap = interp1d(Concentration_mass, Concentration_mean, fill_value="extrapolate")
    new_x = xedges
    new_concentration_mean = linear_extrap(new_x)

 

    # Compute the sum of colorcode values in each bin
    sum_color = np.zeros_like(counts)
    for i in range(len(target)):
        xi = np.searchsorted(xedges, target[i], side='right') - 1
        yi = np.searchsorted(yedges,    NF_Std[i], side='right') - 1
        if 0 <= xi < bins_x and 0 <= yi < bins_y:
            sum_color[xi, yi] += colorcode[i] 


    with np.errstate(divide='ignore', invalid='ignore'):
        avg_color = np.where(counts > 0, sum_color/counts, np.nan)  # Avoid division by zero
        

    # used to reomove the effect of concentration evolution
    for i in range(len(avg_color)):
        for j in range(len(avg_color[i])):
            avg_color[i][j] = avg_color[i][j] - new_concentration_mean[j]

    # shift to positive values
    avg_color = avg_color + 5

    # print(avg_color.min(), avg_color.max())

    plt.figure(figsize=(8, 6))
    # plt.pcolormesh(xedges, yedges,np.log10(1/avg_color.T), shading='auto', cmap='viridis')
    plt.pcolormesh(xedges, yedges,np.log10(1/avg_color.T), shading='auto', cmap='viridis', vmin=-0.7, vmax = -0.6)


    cbar = plt.colorbar()
    cbar.set_label('Log Concentration')

    plt.ylabel('NF Std')
    plt.xlabel('Mass')
    plt.ylim(0.03, 0.35)
    plt.savefig(f"../Plots/{study_name}_concentration_pcolor_new_code.png", bbox_inches='tight')

# For performance measurement
def get_std(logm1, logm):

    logm0 = np.linspace(13,15)

    sigma = 0.1
    w=np.exp(-0.5*(logm[:,None]-logm0[None,:])**2/sigma**2)

    v =  (((logm1 - logm)[:, None] ** 2) * w).sum(axis=0) / w.sum(axis=0) - ((((logm1 - logm)[:, None]) * w).sum(axis=0) / w.sum(axis=0)) ** 2


    s=np.sqrt(v)

    return s

def get_bias(logm1, logm):

    logm0 = np.linspace(13,15)

    sigma = 0.1
    w=np.exp(-0.5*(logm[:,None]-logm0[None,:])**2/sigma**2)
    

    bias = ((logm1 - logm)[:, None] * w).sum(axis=0) / w.sum(axis=0)

    return bias

def get_std_std(std, logm):

    logm0 = np.linspace(13,15)
    print(logm0.shape)

    sigma = 0.1
    w=np.exp(-0.5*(logm[:,None]-logm0[None,:])**2/sigma**2)

    w = w.squeeze()
    
    s = (std[:, None] * w).sum(0) / w.sum(0) 

    # s=np.sqrt(v)

    return s

def plot_performance_figure():

    logm0 = np.linspace(13,15)

    logm = np.array(targets).reshape(-1,1)
    logm1 = np.array(originals)
    logm2 = np.array(predicts[:,0]).reshape(-1,1)

    nf_std = np.array(predicts[:,1]).reshape(-1,1)

    s1 = get_std(logm1, logm)
    s2 = get_std(logm2, logm)

    nf_std = nf_std.flatten()

    s_std = get_std_std(nf_std, logm)
    nf_bias = get_bias(logm2, logm)

    fig = plt.figure(figsize=(4,3))
    plt.plot(logm0, s1[0], label=r'$M$-$\sigma$ Empirical', linestyle='-',color='orange')
    plt.plot(logm0, s2[0], label='NPE Mean', linestyle='-', color='blue')
    plt.plot(logm0, s_std, label='NPE Std', linestyle='-', color='green')
    plt.plot(logm0, nf_bias[0], label='NPE Bias', linestyle='-', color='purple')

    # plt reference line at y = 0
    plt.axhline(y=0, color='k', linestyle='--', lw=0.5)

    plt.xlabel('log$_{10}$(Cluster Mass [$M_\\odot$])' , fontsize=12)
    plt.ylabel(r'Bias or Std', fontsize=12)
    plt.legend()
    # plt.title("Sigma = 0.1")
    plt.savefig(f"../Plots/{study_name}_performance.png", dpi=300, bbox_inches='tight')


# For coverage testing plots
def plot_coverages():

    target = np.array(targets)
    predict = np.array(predicts)
    original = np.array(originals)
    flow_Sample = np.array(flow_Samples)

    Mass_filter = np.where(target > 14)[0]

    target = target[Mass_filter]
    predict = predict[Mass_filter]
    original = original[Mass_filter]
    flowSample = flow_Sample[Mass_filter]

    coverage_drp = get_tarp_coverage(flowSample.T[:,:,np.newaxis], np.array(target))

    credibility_levels = np.linspace(0.01, 0.99, 100) 
    coverage_probabilities = []

    for cred in credibility_levels:
        coverage = []
        for i in range(len(target)):
            hpd_interval = az.hdi(flowSample[i], hdi_prob=cred)
            coverage.append(hpd_interval[0] <= target[i] <= hpd_interval[1])
        coverage_probabilities.append(np.mean(coverage))
    cmap = plt.get_cmap('Set2')

    # reset sns figure size
    plt.figure(figsize=(4, 3))

    plt.plot(np.array(coverage_drp)[1], np.array(coverage_drp)[0], label='DRP', color=cmap(0), linewidth=3)
    plt.plot(credibility_levels, coverage_probabilities, color=cmap(1), label='HPD', linewidth=3)
    plt.plot([0,1],[0,1], color='black', linestyle='--', linewidth=1, label='Reference')
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.legend()
    plt.ylabel('Coverage Probability')
    plt.xlabel('Credibility')
    plt.savefig(f"../Plots/{study_name}_coverage.png", dpi=300, bbox_inches='tight')

def plot_violin():

    target = np.array(targets)
    predict = np.array(predicts)
    original = np.array(originals)
    flow_Sample = np.array(flow_Samples)

    Mass_filter = np.where(target > 14)[0]

    target = target[Mass_filter]
    predict = predict[Mass_filter]
    original = original[Mass_filter]
    flowSample = flow_Sample[Mass_filter]

    random_idx = np.random.randint(0, len(target), 100)

    smallSample = flowSample[random_idx]
    smallTargets = target[random_idx]
    smallOriginals = original[random_idx]

    plt.figure(figsize=(4, 3))

    sns.set_theme(rc={'figure.figsize':(4,3)})
    sns.set_theme(style='white')
    plt.violinplot(smallSample.T, positions = tuple(smallTargets.reshape(-1)), widths=0.01, showmeans=True, showextrema=False)
    plt.plot(smallTargets, smallTargets, color='#232323', linestyle='--', lw=1)
    plt.scatter(smallTargets, smallOriginals, color="orange", s=4, zorder = 100, label=r"$M$-$\sigma$ Point Estimate")
    plt.ylim(13.6,15.3)
    plt.xlim(14,np.max(smallTargets)+0.1)
    plt.legend()
    plt.xlabel("Truth")
    plt.ylabel("Prediction")

    plt.savefig(f"../Plots/{study_name}_violin.png", dpi=300, bbox_inches='tight')

mean_std_plot()
concentration_std()
concentration_pmesh_plot()

plot_performance_figure()
plot_coverages()
plot_violin()
