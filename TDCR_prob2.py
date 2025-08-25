# -*- coding: utf-8 -*-
"""
Created on Wed Dec  4 14:09:54 2024

@author: romain.coulon
"""

import numpy as np
import matplotlib.pyplot as plt
import tqdm
import pandas as pd
import seaborn as sns
from scipy.stats import poisson, chisquare
import scipy.stats as stats 

from scipy.special import psi, polygamma
from scipy.optimize import minimize
from scipy.stats import dirichlet


def plot_marginal_distributions_beta(data, title):
    """
    Plot marginal distributions (normalized histograms) with Beta distribution fits derived from a Dirichlet model,
    and joint distributions (2D histograms) between variable pairs.

    Parameters:
        data (pd.DataFrame): Pandas DataFrame containing compositional data (rows sum to 1).
        title (str): Title for the plot.
    """
    num_vars = data.shape[1]
    fig, axes = plt.subplots(num_vars, num_vars, figsize=(5 * num_vars, 5 * num_vars))
    
    # Normalize data to ensure rows sum to 1 (required for Dirichlet)
    data_normalized = data.div(data.sum(axis=1), axis=0)
    
    # # Fit Dirichlet parameters using method of moments
    mean_i = data_normalized.mean(axis=0).values
    var_i = data_normalized.var(axis=0).values
    cov_matrix = data_normalized.cov().values
    cov_ik = np.array([cov_matrix[0][1], cov_matrix[0][2], cov_matrix[1][2]])
    # print("mean p", mean_i)
    # print("var p", var_i)
    # print("cov p", cov_ik)
    
    # # Compute Dirichlet parameters (alpha) from the Expectation and Variance of the marginal beta distributions
    alpha_0_estimates = (mean_i * (1 - mean_i) / var_i) - 1
    alpha_0 = np.nanmean(alpha_0_estimates)  # Average over valid estimates
    alpha_fromBeta = mean_i * alpha_0

    # # Compute Dirichlet parameters (alpha) from the Covariance of the Dirichlet distributions
    alpha_0_estimates = -1/(27*cov_ik)-1/3
    alpha_0 = np.nanmean(alpha_0_estimates)  # Average over valid estimates
    alpha_fromCov = alpha_0*np.ones(3)
    
    print("alpha from Dir fit", alpha_fromBeta, alpha_fromCov)
    
    # alpha = alpha_fromCov
    
    # Iterate over each pair of variables
    for i, col_x in enumerate(data.columns):
        for j, col_y in enumerate(data.columns):
            ax = axes[i, j]
            
            if i == j:
                # Marginal Distribution with Beta Overlay
                sns.histplot(data_normalized[col_x], kde=False, stat='density',
                             color='blue', alpha=0.6, ax=ax)
                
                # Beta parameters from Dirichlet fit
                # a = alpha[i]
                # b = np.sum(alpha) - a
                
                # # Generate Beta PDF
                # x = np.linspace(0, 1, 1000)
                # print(a,b)
                # beta_pdf = stats.beta.pdf(x, a, b)
                # ax.plot(x, beta_pdf, 'r-', 
                        # label=f'Beta($\\alpha={a:.2f}$, $\\beta={b:.2f}$)')
                
                ax.set_title(f'Marginal Distribution of {col_x}', fontsize=14)
                ax.set_xlabel(col_x, fontsize=12)
                ax.set_ylabel('Density', fontsize=12)
                ax.legend()
                
            else:
                # Joint Distribution (2D Histogram of Proportions)
                sns.histplot(data_normalized, x=col_x, y=col_y, 
                             bins=20, pmax=0.8, cbar=True, ax=ax)
                ax.set_title(f'Joint: {col_x} vs {col_y}', fontsize=14)
                ax.set_xlabel(col_x, fontsize=12)
                ax.set_ylabel(col_y, fontsize=12)

    plt.suptitle(title, y=1.02, fontsize=16)
    plt.tight_layout()
    if safeFigs:  # Assuming `safeFigs` is a global/user-defined flag
        plt.savefig(f"figures/Distributions_{title}.png".replace("$", "").replace("\\", ""))
    plt.show()
    # return alpha

def plot_marginal_distributions(data, title, alpha, m, nu):
    """
    Plot marginal distributions with Poisson and Negative Binomial overlays,
    using corrected NB parameterization for better fit.

    Parameters:
        data (pd.DataFrame): DataFrame with discrete count data for 3 PMTs (A, B, C).
        title (str): Plot title.
        alpha (float): Shared dispersion parameter (smaller α = more overdispersion).
        m (float): Expected number of scintillation photons.
        nu (list): Photoconversion efficiencies [ν_A, ν_B, ν_C].
    """
    num_vars = data.shape[1]
    if num_vars != 3:
        raise ValueError("Data must contain exactly 3 PMTs (A, B, C).")
    if len(nu) != 3:
        raise ValueError("`nu` must have 3 elements: [ν_A, ν_B, ν_C].")

    fig, axes = plt.subplots(3, 3, figsize=(15, 15))
    
    # cov_matrix = data.cov().values
    # # print(cov_matrix)
    # cov_ik = np.array([cov_matrix[0][1], cov_matrix[0][2], cov_matrix[1][2]])
    
    # alpha_hat = -(m*nu[0])**2/(27*np.mean(cov_ik))-1/3 #
    
    for i, col in enumerate(data.columns):
        for j, col_pair in enumerate(data.columns):
            ax = axes[i, j]

            if i == j:
                # Observed counts and range
                counts = data[col]
                x_min, x_max = counts.min(), counts.max()
                x_range = np.arange(x_min, x_max + 1)

                # Plot histogram
                sns.histplot(counts, discrete=True, kde=False, color='blue', alpha=0.6, ax=ax)

                # --------------------------
                # 1. Poisson Fit (Empirical)
                # --------------------------
                lam = np.mean(counts)
                poisson_probs = stats.poisson.pmf(x_range, lam) * len(counts)
                ax.plot(x_range, poisson_probs, 'ro-', label=fr'Poisson($mp\nu$={lam:.1f})')

                # --------------------------
                # 2. Negative Binomial Fit (μ = mν_i, Var = μ + μ^2/α)
                # --------------------------
                mu = m * nu[i]  # Model-derived mean
                # p = alpha / (alpha + mu)  # Success probability (scipy parameterization)
                
                # empirical alpha estimation
                # var_i = np.var(counts)
                # alpha_hat = 1/3*(2*mu**2/(9*var_i-3*mu)-1)
                
                # alpha = alpha_hat
                
                #p = 6*alpha / (mu + 6*alpha + mu/(3*alpha+1))  # Success probability (scipy parameterization)
                # p = 3 / (3 + mu)
                # n = alpha  # Dispersion parameter
                # print("+++++++ from Dir, from Dir-Pois", alpha, alpha_hat)

                # Compute NB PMF
                # nb_probs = stats.nbinom.pmf(x_range, n, p) * len(counts)
                # ax.plot(x_range, nb_probs, 'g^-', 
                        # label=f'NB(μ={mu:.2f}, α={alpha:.2f})')

                ax.set_title(f'Marginal Distribution of {col}', fontsize=14)
                ax.set_xlabel(col, fontsize=12)
                ax.set_ylabel('Frequency', fontsize=12)
                ax.legend()

            else:
                # Joint Distribution (2D Histogram)
                sns.histplot(data, x=col, y=col_pair, bins=20, pmax=0.8, cbar=True, ax=ax)
                ax.set_title(f'Joint: {col} vs {col_pair}', fontsize=14)
                ax.set_xlabel(col, fontsize=12)
                ax.set_ylabel(col_pair, fontsize=12)

    plt.suptitle(title, y=1.02, fontsize=16)
    plt.tight_layout()
    if safeFigs:
        plt.savefig(f"figures/Distributions_{title}.png".replace("$", "").replace("\\", ""))
    plt.show()
    return alpha

def tdcrModel(m, nu, beta):
    """
    TDCR statistical model for efficiency calculation
    m: mean number of photons
    nu: free parameter (probability that a photon is converted in charge in the photodetector)
    beta: balistic dispersion (probability that a photon move in the direction of the photodetector)
    """
    w0 = np.exp(-m*nu[0]*beta[0]) # non-detection probability on the detector A
    w1 = np.exp(-m*nu[1]*beta[1]) # // B
    w2 = np.exp(-m*nu[2]*beta[2]) # // C
    epsilon_A = 1-w0 # detection probability on the detector A
    epsilon_B = 1-w1 # // B
    epsilon_C = 1-w2 # // C
    epsilon_AB = epsilon_A*epsilon_B # coincidence probability on the detectors A and B
    epsilon_BC = epsilon_B*epsilon_C # // B and C
    epsilon_AC = epsilon_A*epsilon_C # // A and C
    epsilon_S = 1-w0*w1*w2 # coincidence proabability on one of the three detectors
    epsilon_T = epsilon_A*epsilon_B*epsilon_C # coincidence proabability on the tree detectors A, B, C
    epsilon_D = epsilon_AB+epsilon_BC+epsilon_AC-2*epsilon_T # coincidence probability a double coincidence 

    return {
        "epsilon_A": epsilon_A,
        "epsilon_B": epsilon_B,
        "epsilon_C": epsilon_C,
        "epsilon_AB": epsilon_AB,
        "epsilon_BC": epsilon_BC,
        "epsilon_AC": epsilon_AC,
        "epsilon_S": epsilon_S,
        "epsilon_D": epsilon_D,
        "epsilon_T": epsilon_T,
    }

from scipy.special import log1p
def tdcrModelNB(m, nu, beta, alpha):
    """
    TDCR statistical model for efficiency calculation
    m: mean number of photons
    nu: free parameter (probability that a photon is converted in charge in the photodetector)
    beta: balistic dispersion (probability that a photon move in the direction of the photodetector)
    """
    
    mm = m * nu[0]  # nu doit être un scalaire ici
    alpha=np.mean(alpha)
    # alpha3 = 3 * alpha
    print("in NB, ", alpha)

    alpha = 0.11
    # Base expressions
    T1 = (1+mm/(3*alpha))**(-3*alpha)
    T2 = (1+2*mm/(3*alpha))**(-3*alpha)
    T3 = (1+mm/alpha)**(-3*alpha)
    
    # Taylor expension
    # T1 = np.exp(-mm)#*np.exp(mm**2/(6*alpha))*np.exp(-mm**3/(27*alpha**2))
    # T2 = np.exp(-2*mm)#*np.exp(4*mm**2/(6*alpha))*np.exp(-8*mm**3/(27*alpha**2))
    # T3 = np.exp(-3*mm)#*np.exp(9*mm**2/(6*alpha))*np.exp(-9*mm**3/(9*alpha**2))
    
    epsilon_T = 1 - 3*T1 + 3*T2 - T3
    epsilon_D = 1 - 3*T2 + 2*T3
    
    return {
        "epsilon_A": 0,
        "epsilon_B": 0,
        "epsilon_C": 0,
        "epsilon_AB": 0,
        "epsilon_BC": 0,
        "epsilon_AC": 0,
        "epsilon_S": 0,
        "epsilon_D": epsilon_D,
        "epsilon_T": epsilon_T,
    }

def simulate_tdcr(m, N, nu, b_A, b_B, b_C, model=False):
    """
    TDCR statistical model for comprehensive simulation

    Parameters
    ----------
    m : Float
        mean number of photons.
    N : Integer
        Number of simulated decay.
    nu : list of floats
        free parameters (probability that a photon is converted in charge in the photodetector).
    b_A : list of floats
        balistic dispersion of the first photodetector.
    b_B : list of floats
        balistic dispersion of the second photodetector.
    b_C : list of floats
        balistic dispersion of the third photodetector.

    Returns
    -------
    dict
        DESCRIPTION.

    """
    
    # Initialize counters
    c_A, c_B, c_C = 0, 0, 0     # counts in channels A, B, C
    c_AB, c_BC, c_AC = 0, 0, 0  # counts in coincidence between channels A and B, B and C, A and C
    c_S, c_D, c_T = 0, 0, 0     # counts of single events, double coincidences and triple coincidences
    
    phe_distA = [] # list of number of photoelectron per decay
    phe_distB = []
    phe_distC = []
    
    for i in range(N): # decay
        # Photon generated at the decay i
        n = np.random.poisson(m)
        
        # Photon in the direction of PMT i
        n_A, n_B, n_C = np.random.multinomial(n, (b_A[i], b_B[i], b_C[i]))
        
        # convertion in electron
        n_e_A = np.random.binomial(n_A, nu[0])
        phe_distA.append(n_e_A)
        h_A = int(n_e_A > 0)
        
        n_e_B = np.random.binomial(n_B, nu[0])
        phe_distB.append(n_e_B)
        h_B = int(n_e_B > 0)
        
        n_e_C = np.random.binomial(n_C, nu[0])
        phe_distC.append(n_e_C)
        h_C = int(n_e_C > 0)
        
        # Update counters
        c_A += h_A
        c_B += h_B
        c_C += h_C
        if h_A+h_B==2: c_AB += 1
        if h_B+h_C==2: c_BC += 1
        if h_A+h_C==2: c_AC += 1
        if h_A+h_B+h_C >= 1: c_S += 1
        if h_A+h_B+h_C >= 2: c_D += 1
        if h_A+h_B+h_C==3: c_T += 1

    # Calculate efficiencies
    epsilon_A = c_A / N
    epsilon_B = c_B / N
    epsilon_C = c_C / N
    epsilon_AB = c_AB / N
    epsilon_BC = c_BC / N
    epsilon_AC = c_AC / N
    epsilon_S = c_S / N
    epsilon_D = c_D / N
    epsilon_T = c_T / N
    
    u_epsilon_A = np.sqrt(c_A*(1-c_A/N)) / N
    u_epsilon_B = np.sqrt(c_B*(1-c_B/N)) / N
    u_epsilon_C = np.sqrt(c_C*(1-c_C/N)) / N
    u_epsilon_AB = np.sqrt(c_AB*(1-c_AB/N)) / N
    u_epsilon_BC = np.sqrt(c_BC*(1-c_BC/N)) / N
    u_epsilon_AC = np.sqrt(c_AC*(1-c_AC/N)) / N
    u_epsilon_S = np.sqrt(c_S*(1-c_S/N)) / N
    u_epsilon_D = np.sqrt(c_D*(1-c_D/N)) / N
    u_epsilon_T = np.sqrt(c_T*(1-c_T/N)) / N
    
    return {
        "epsilon_A": epsilon_A,
        "epsilon_B": epsilon_B,
        "epsilon_C": epsilon_C,
        "epsilon_AB": epsilon_AB,
        "epsilon_BC": epsilon_BC,
        "epsilon_AC": epsilon_AC,
        "epsilon_S": epsilon_S,
        "epsilon_D": epsilon_D,
        "epsilon_T": epsilon_T,
        
        "u_epsilon_A": u_epsilon_A,
        "u_epsilon_B": u_epsilon_B,
        "u_epsilon_C": u_epsilon_C,
        "u_epsilon_AB": u_epsilon_AB,
        "u_epsilon_BC": u_epsilon_BC,
        "u_epsilon_AC": u_epsilon_AC,
        "u_epsilon_S": u_epsilon_S,
        "u_epsilon_D": u_epsilon_D,
        "u_epsilon_T": u_epsilon_T,
        
        "dist_A": phe_distA,
        "dist_B": phe_distB,
        "dist_C": phe_distC,
    }

##### MAIN #####
nu0 = 0.25
# phiVec = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1]
# phiVec = [0, 0.1, 0.2, 0.3]
phiVec = [0]
# m_vec = np.array([10, 20, 50, 100, 1000])
m_vec = np.array([0.01, 0.02, 0.05, 0.10, 0.25, 0.5, 0.75, 1, 1.25, 1.50, 1.75, 2, 3, 5, 10, 20])*4*3

# N = 1000000  # number of decay events
N = 1000000  # number of decay events
activateModel = True
displayDist = True
safeFigs = True


DeltaDcn_phi = np.zeros((len(phiVec), len(m_vec)))
uDeltaDcn_phi = np.zeros((len(phiVec), len(m_vec)))     
DeltaD_phi = np.zeros((len(phiVec), len(m_vec)))   
uDeltaD_phi = np.zeros((len(phiVec), len(m_vec)))   
DeltaD_phi_NB = np.zeros((len(phiVec), len(m_vec)))   
uDeltaD_phi_NB = np.zeros((len(phiVec), len(m_vec)))   
DeltaT_phi = np.zeros((len(phiVec), len(m_vec)))   
uDeltaT_phi = np.zeros((len(phiVec), len(m_vec)))   
DeltaT_phi_NB = np.zeros((len(phiVec), len(m_vec)))   
uDeltaT_phi_NB = np.zeros((len(phiVec), len(m_vec)))   
DeltaTD_phi = np.zeros((len(phiVec), len(m_vec)))   
uDeltaTD_phi = np.zeros((len(phiVec), len(m_vec)))   
DeltaTD_phi_NB = np.zeros((len(phiVec), len(m_vec)))   
uDeltaTD_phi_NB = np.zeros((len(phiVec), len(m_vec)))   
p_val_vec_A = np.zeros((len(phiVec), len(m_vec)))
p_val_vec_B = np.zeros((len(phiVec), len(m_vec)))
p_val_vec_C = np.zeros((len(phiVec), len(m_vec)))
meanVarRatio_A = np.zeros((len(phiVec), len(m_vec)))
meanVarRatio_B = np.zeros((len(phiVec), len(m_vec)))
meanVarRatio_C = np.zeros((len(phiVec), len(m_vec)))
corrCoef_AB = np.zeros((len(phiVec), len(m_vec)))
corrCoef_BC = np.zeros((len(phiVec), len(m_vec)))
corrCoef_AC = np.zeros((len(phiVec), len(m_vec)))

p_A_M = np.zeros((len(phiVec), len(m_vec)))
p_AgivenB = np.zeros((len(phiVec), len(m_vec)))

u_p_A_M = np.zeros((len(phiVec), len(m_vec)))
u_p_AgivenB = np.zeros((len(phiVec), len(m_vec)))

Dir_alpha = np.zeros((len(phiVec), 3))
for i, phi in enumerate(phiVec):
    # Other scenario
    # data = pd.read_csv('distTDCR_0_1000000.csv') # worse case offset 0
    data = pd.read_csv(f'distr\distTDCR_0.1_{phi}_1000000.csv') # case offset 1.0
    b_A = data[r'$p_{A}$'].values # balistic dispersion
    b_B = data[r'$p_{B}$'].values
    b_C = data[r'$p_{C}$'].values
    nu = [nu0, nu0, nu0] # free parameters
    beta = [1/3, 1/3, 1/3]
    
    mmubetaTD = m_vec*np.mean(b_A)*nu0
    if displayDist: Dir_alpha[i] = plot_marginal_distributions_beta(data, fr'$\phi = ${phi}')
    
    Dir_alpha[i]=abs(Dir_alpha[i]) #correction
    
    pA=[]; upA=[]; pA1=[]; upA1=[]
    pAcn=[]; upAcn=[]; pA2=[]; upA2=[]
    pB=[]; upB=[]; pB1=[]; upB1=[]
    pBcn=[]; upBcn=[]; pB2=[]; upB2=[]
    pC=[]; upC=[]; pC1=[]; upC1=[]
    pAB=[]; upAB=[]; pAB1=[]; upAB1=[]
    pBC=[]; upBC=[]; pBC1=[]; upBC1=[]
    pAC=[]; upAC=[]; pAC1=[]; upAC1=[]
    pS=[]; upS=[]; pS1=[]; upS1=[]
    pScn=[]; upScn=[]; pS2=[]; upS2=[]
    pD=[]; upD=[]; pD1=[]; upD1=[]
    pDcn=[]; upDcn=[]; pD2=[]; upD2=[]
    pT=[]; upT=[]; pT1=[]; upT1=[]
    pD2=[]; upD2=[]
    pT2=[]; upT2=[]
    for m in tqdm.tqdm(m_vec):
        results = simulate_tdcr(m, N, nu, b_A, b_B, b_C, model=activateModel)
        results1 = tdcrModel(m, nu, beta)
        results2 = tdcrModelNB(m, nu, beta, Dir_alpha[i])
        
        # pA.append(results["epsilon_A"]) # simu TDCR
        # upA.append(results["u_epsilon_A"]) # simu TDCR
        # pA1.append(results1["epsilon_A"]) # free param model TDCR
    
        # pB.append(results["epsilon_B"]) # simu TDCR
        # upB.append(results["u_epsilon_B"]) # simu TDCR
        # pB1.append(results1["epsilon_B"]) # free param model TDCR
        
        # pC.append(results["epsilon_C"]) # simu TDCR
        # upC.append(results["u_epsilon_C"]) # simu TDCR
        # pC1.append(results1["epsilon_C"]) # free param model TDCR
        
        # pAB.append(results["epsilon_AB"]) # simu TDCR
        # upAB.append(results["u_epsilon_AB"]) # simu TDCR
        # pAB1.append(results1["epsilon_AB"]) # free param model TDCR
    
        # pBC.append(results["epsilon_BC"]) # simu TDCR
        # upBC.append(results["u_epsilon_BC"]) # simu TDCR
        # pBC1.append(results1["epsilon_BC"]) # free param model TDCR
    
        # pAC.append(results["epsilon_AC"]) # simu TDCR
        # upAC.append(results["u_epsilon_AC"]) # simu TDCR
        # pAC1.append(results1["epsilon_AC"]) # free param model TDCR
    
        # pS.append(results["epsilon_S"]) # simu TDCR
        # upS.append(results["u_epsilon_S"]) # simu TDCR
        # pS1.append(results1["epsilon_S"]) # free param model TDCR
        
        pD.append(results["epsilon_D"]) # simu TDCR
        upD.append(results["u_epsilon_D"]) # simu TDCR
        pD1.append(results1["epsilon_D"]) # free param model TDCR
        pD2.append(results2["epsilon_D"]) # free param model TDCR NB
        
        pT.append(results["epsilon_T"]) # simu TDCR
        upT.append(results["u_epsilon_T"]) # simu TDCR
        pT1.append(results1["epsilon_T"]) # free param model TDCR
        pT2.append(results2["epsilon_T"]) # free param model TDCR NB
    
    # pA = np.array(pA)
    # upA = np.array(upA)
    # pA1 = np.array(pA1)
    
    # pAcn = np.array(pAcn)
    # upAcn = np.array(upAcn)
    # pA2 = np.array(pA2)
    
    # pB = np.array(pB)
    # upB = np.array(upB)
    # pB1 = np.array(pB1)
    
    # pBcn = np.array(pBcn)
    # upBcn = np.array(upBcn)
    # pB2 = np.array(pB2)
    
    # pC = np.array(pC)
    # upC = np.array(upC)
    # pC1 = np.array(pC1)
    
    
    # pAB = np.array(pAB)
    # upAB = np.array(upAB)
    # pAB1 = np.array(pAB1)
    
    # pBC = np.array(pBC)
    # upBC = np.array(upBC)
    # pBC1 = np.array(pBC1)
    
    # pAC = np.array(pAC)
    # upAC = np.array(upAC)
    # pAC1 = np.array(pAC1)
    
    # pS = np.array(pS)
    # upS = np.array(upS)
    # pS1 = np.array(pS1)
    
    # pScn = np.array(pScn)
    # upScn = np.array(upScn)
    # pS2 = np.array(pS2)
    
    pD = np.array(pD)
    upD = np.array(upD)
    pD1 = np.array(pD1)
    pD2 = np.array(pD2)
        
    pT = np.array(pT)
    upT = np.array(upT)
    pT1 = np.array(pT1)
    pT2 = np.array(pT2)
    
    # DeltaA = pA1/pA-1
    # uDeltaA = (pA1/pA**2)*upA
    
    # DeltaB = pB1/pB-1
    # uDeltaB = (pB1/pB**2)*upB
    
    # DeltaC = pC1/pC-1
    # uDeltaC = (pC1/pC**2)*upC
    
    # DeltaAB = pAB1/pAB-1
    # uDeltaAB = (pAB1/pAB**2)*upAB
    
    # DeltaBC = pBC1/pBC-1
    # uDeltaBC = (pBC1/pBC**2)*upBC
    
    # DeltaAC = pAC1/pAC-1
    # uDeltaAC = (pAC1/pAC**2)*upAC
    
    
    # DeltaS = pS1/pS-1
    # uDeltaS = (pS1/pS**2)*upS
    
    # DeltaScn = pS2/pScn-1
    # uDeltaScn = (pS2/pScn**2)*upScn
    
    DeltaD = pD1/pD-1
    uDeltaD = (pD1/pD**2)*upD
    
    DeltaT = pT1/pT-1
    uDeltaT = (pT1/pT**2)*upT

    DeltaD_NB = pD2/pD-1
    uDeltaD_NB = (pD2/pD**2)*upD
    
    DeltaT_NB = pT2/pT-1
    uDeltaT_NB = (pT2/pT**2)*upT

    
    TDCR1 = pT1/pD1
    TDCR_NB = pT2/pD2
    TDCR =pT/pD 
    uTDCR = TDCR*np.sqrt((upT/pT)**2+(upD/pD)**2)
    DeltaTD = TDCR1/TDCR-1
    uDeltaTD = (TDCR1/TDCR**2)*uTDCR
    DeltaTD_NB = TDCR_NB/TDCR-1
    uDeltaTD_NB = (TDCR_NB/TDCR**2)*uTDCR
    
    DeltaD_phi[i] = DeltaD
    uDeltaD_phi[i] = uDeltaD
 
    DeltaT_phi[i] = DeltaT
    uDeltaT_phi[i] = uDeltaT
    
    DeltaTD_phi[i] = DeltaTD
    uDeltaTD_phi[i] = uDeltaTD
    
    DeltaD_phi_NB[i] = DeltaD_NB
    uDeltaD_phi_NB[i] = uDeltaD_NB
 
    DeltaT_phi_NB[i] = DeltaT_NB
    uDeltaT_phi_NB[i] = uDeltaT_NB
    
    DeltaTD_phi_NB[i] = DeltaTD_NB
    uDeltaTD_phi_NB[i] = uDeltaTD_NB
    
    # plt.figure("detection probabilities without balistic effect")
    # plt.clf()
    # # plt.title("detection probabilities model")
    # # plt.errorbar(m_vec, DeltaAB, yerr=uDeltaAB, label='AB (TDCR)', fmt='.')
    # # plt.errorbar(m_vec, DeltaABcn, yerr=uDeltaABcn, label='AB (CNET)', fmt='.')
    # # plt.errorbar(m_vec, DeltaBC, yerr=uDeltaBC, label='BC (TDCR)', fmt='.')
    # # plt.errorbar(m_vec, DeltaAC, yerr=uDeltaAC, label='AC (TDCR)', fmt='.')
    # plt.errorbar(mmubetaTD, DeltaD, yerr=uDeltaD, label='D (TDCR)', fmt='.')
    # plt.errorbar(mmubetaTD, DeltaT, yerr=uDeltaT, label='T (TDCR)', fmt='.')
    # plt.errorbar(mmubetaTD, DeltaTD, yerr=uDeltaTD, label='T/D (TDCR) ', fmt='.')
    # # plt.errorbar(m_vec, DeltaA, yerr=uDeltaA, label='A (TDCR)', fmt='.')
    # # plt.errorbar(m_vec, DeltaAcn, yerr=uDeltaAcn, label='A (CNET)', fmt='.')
    # # plt.errorbar(m_vec, DeltaB, yerr=uDeltaB, label='B (TDCR)', fmt='.')
    # # plt.errorbar(m_vec, DeltaBcn, yerr=uDeltaBcn, label='B (CNET)', fmt='.')
    # # plt.errorbar(m_vec, DeltaC, yerr=uDeltaC, label='C (TDCR)', fmt='.')
    # # plt.errorbar(m_vec, DeltaS, yerr=uDeltaS, label='S (TDCR)', fmt='.')
    # # plt.errorbar(m_vec, DeltaScn, yerr=uDeltaScn, label='S (CNET)', fmt='.')
    # plt.ylabel(r'$D$', fontsize=12)
    # plt.xlabel(r'$m\beta\nu$', fontsize=12)
    # plt.legend()
    # plt.show()
    
        
    for im, m in enumerate(m_vec):    
        resultsTD = simulate_tdcr(m, N, nu, b_A, b_B, b_C, model=True)
        data_TDm = pd.DataFrame({
            r'$n^{(e)}_{A}$': resultsTD["dist_A"],
            r'$n^{(e)}_{B}$': resultsTD["dist_B"],
            r'$n^{(e)}_{C}$': resultsTD["dist_C"]
        })

        datasets = {
            "TD Case (correlation)": data_TDm,
        }
        
        def safe_probability_and_se(successes, total):
            """Returns (probability, standard error), safely handling edge cases."""
            if total == 0:
                return (np.nan, np.nan)  # or (0.0, 0.0) depending on your preference
            p = successes / total
            se = np.sqrt(p * (1 - p) / total) if p not in [0.0, 1.0] else 0.0
            return (p, se)
        
        # Total number of events
        n_total = len(data_TDm)
        successes_A = sum(data_TDm['$n^{(e)}_{A}$']>0)
        p_A, se_p_A = safe_probability_and_se(successes_A, n_total)
        
        # P(A|C)
        data_C = data_TDm[data_TDm['$n^{(e)}_{C}$']>0]
        n_C = len(data_C)
        successes_A_given_C = sum(data_C['$n^{(e)}_{A}$']>0)
        p_A_given_C, se_p_A_given_C = safe_probability_and_se(successes_A_given_C, n_C)
        
        # Output
        print(f"P(A) = {p_A:.4f} ± {se_p_A:.4f}")
        print(f"P(A|B) = {p_A_given_C:.4f} ± {se_p_A_given_C:.4f}")
        
        p_A_M[i,im] = p_A
        p_AgivenB[i,im] = p_A_given_C
        u_p_A_M[i,im] = se_p_A
        u_p_AgivenB[i,im] = se_p_A_given_C
        
        
        for name, df in datasets.items():
            if name == "TD Case (correlation)":
                print(f"\nRESULTS - distribution analysis of {name}")
                # print("\nmean photon number", m)
                # print("diffusion fraction", phi)
                # print("quantum efficiancy", nu0)
                mean_values = df.mean()
                if displayDist: alpha_hat2 = plot_marginal_distributions(df, fr'$\phi = ${phi}, $mp\nu$ = {np.round(mean_values[0],1)}',np.mean(Dir_alpha[i]),m,nu)
                # print("\nMean:\n",mean_values)
                variance_values = df.var()
                meanVarRatio_A[i,im] = (variance_values[0]-mean_values[0])/mean_values[0]
                meanVarRatio_B[i,im] = (variance_values[1]-mean_values[1])/mean_values[1]
                meanVarRatio_C[i,im] = (variance_values[2]-mean_values[2])/mean_values[2]                
                # print("Alpha")
                
                # print("\nVariance:\n",variance_values)
                # covariance_matrix = df.cov()
                # print("\nCovariance Matrix:\n", covariance_matrix)
                correlation_matrix = df.corr()
                corrCoef_AB[i,im] = np.asarray(correlation_matrix)[1][0]
                corrCoef_AC[i,im] = np.asarray(correlation_matrix)[2][0]
                corrCoef_BC[i,im] = np.asarray(correlation_matrix)[2][1]
                # print("\nCorrelation Matrix:\n", correlation_matrix)
                for col in df.columns:
                    data = np.asarray(df[col].dropna())
                    mean_i = mean_values[col]
                    
                    # Calculate observed frequencies
                    observed_freq, bins = np.histogram(data, bins=np.arange(min(data), max(data) + 2) - 0.5, density=False)
                    
                    # Calculate expected frequencies
                    expected_freq = poisson.pmf(np.arange(min(data), max(data) + 1), mean_i) * len(data)
                    
                    # Normalize expected frequencies to match the total number of observations
                    expected_freq = expected_freq * (len(data) / expected_freq.sum())
                    
                    # Perform Chi-Square Goodness-of-Fit Test
                    chi2_stat, p_value = chisquare(f_obs=observed_freq, f_exp=expected_freq)
                    
                    # print(f"Column: {col}")
                    # print("Chi-Square Statistic:", chi2_stat)
                    # print("P-Value:", p_value)
                    if col == '$n^{(e)}_{A}$': p_val_vec_A[i,im] = p_value
                    if col == '$n^{(e)}_{B}$': p_val_vec_B[i,im] = p_value
                    if col == '$n^{(e)}_{C}$': p_val_vec_C[i,im] = p_value

plt.figure("Deviation of the TDCR as a function of diffusion fraction")
plt.clf()
for i, mi in enumerate(mmubetaTD): 
    plt.errorbar(phiVec, DeltaTD_phi[:,i], yerr=uDeltaTD_phi[:,i], label=fr'$mp\nu$ = {np.round(mi,1)}', fmt='.')
plt.plot(phiVec,np.zeros(len(phiVec)), "--k")
plt.ylabel(r'$D_{TDCR}$', fontsize=12)
plt.xlabel(r'$\phi$', fontsize=12)
plt.legend(fontsize=12)
if safeFigs: plt.savefig("figures/DeviationOfTDCR.png")
plt.show()

plt.figure("Deviation of doucble coinc. eff. as a function of diffusion fraction")
plt.clf()
for i, mi in enumerate(mmubetaTD): 
    plt.errorbar(phiVec, DeltaD_phi[:,i], yerr=uDeltaD_phi[:,i], label=fr'$mp\nu$ = {np.round(mi,1)}', fmt='.')
plt.plot(phiVec,np.zeros(len(phiVec)), "--k")
plt.ylabel(r'$D_{D}$', fontsize=12)
plt.xlabel(r'$\phi$', fontsize=12)
plt.legend(fontsize=12)
if safeFigs: plt.savefig("figures/DeviationOfEff_D.png")
plt.show()


# plt.figure("Deviation of the TDCR as a function of diffusion fraction _ NB")
# plt.clf()
# for i, mi in enumerate(mmubetaTD): 
#     plt.errorbar(phiVec, DeltaTD_phi_NB[:,i], yerr=uDeltaTD_phi_NB[:,i], label=fr'$m\beta\nu$ = {np.round(mi,1)}', fmt='.')
# plt.plot(phiVec,np.zeros(len(phiVec)), "--k")
# plt.ylabel(r'$D_D$', fontsize=12)
# plt.xlabel(r'$\phi$', fontsize=12)
# plt.legend(fontsize=12)
# if safeFigs: plt.savefig("figures/DeviationOfTDCR_NB.png")
# plt.show()

# plt.figure("Deviation of doucble coinc. eff. as a function of diffusion fraction _ NB")
# plt.clf()
# for i, mi in enumerate(mmubetaTD): 
#     plt.errorbar(phiVec, DeltaD_phi_NB[:,i], yerr=uDeltaD_phi_NB[:,i], label=fr'$m\beta\nu$ = {np.round(mi,1)}', fmt='.')
# plt.plot(phiVec,np.zeros(len(phiVec)), "--k")
# plt.ylabel(r'$D_{TDCR}$', fontsize=12)
# plt.xlabel(r'$\phi$', fontsize=12)
# plt.legend(fontsize=12)
# if safeFigs: plt.savefig("figures/DeviationOfEff_D_NB.png")
# plt.show()


plt.figure("Overdispersion of PMT A as a function of diffusion fraction")
plt.clf()
for i, mi in enumerate(mmubetaTD): 
    plt.plot(phiVec, meanVarRatio_A[:,i], label=fr'$mp\nu$ = {np.round(mi,1)}')
plt.plot(phiVec,np.zeros(len(phiVec)), "--k")
plt.ylabel(r'$\Omega_A$', fontsize=12)
plt.xlabel(r'$\phi$', fontsize=12)
plt.legend(fontsize=12)
if safeFigs: plt.savefig("figures/Overdispersion_A.png")
plt.show()

plt.figure("Overdispersion of PMT B as a function of diffusion fraction")
plt.clf()
for i, mi in enumerate(mmubetaTD): 
    plt.plot(phiVec, meanVarRatio_B[:,i], label=fr'$m\beta_B\nu_B$ = {np.round(mi,1)}')
plt.plot(phiVec,np.zeros(len(phiVec)), "--k")
plt.ylabel(r'$\Omega$', fontsize=12)
plt.xlabel(r'$\phi$', fontsize=12)
plt.legend(fontsize=12)
if safeFigs: plt.savefig("figures/Overdispersion_B.png")
plt.show()

plt.figure("Overdispersion of PMT C as a function of diffusion fraction")
plt.clf()
for i, mi in enumerate(mmubetaTD): 
    plt.plot(phiVec, meanVarRatio_C[:,i], label=fr'$m\beta_C\nu_C$ = {np.round(mi,1)}')
plt.plot(phiVec,np.zeros(len(phiVec)), "--k")
plt.ylabel(r'$\Omega$', fontsize=12)
plt.xlabel(r'$\phi$', fontsize=12)
plt.legend(fontsize=12)
if safeFigs: plt.savefig("figures/Overdispersion_C.png")
plt.show()

# plt.figure("p-values of PMT-A as a function of diffusion fraction")
# plt.clf()
# for i, mi in enumerate(mmubetaTD): 
#     plt.plot(phiVec, p_val_vec_A[:,i], label=fr'$m\beta_A\nu_A$ = {np.round(mi,1)}')
# plt.plot(phiVec,np.ones(len(phiVec))*0.05, "--k")
# plt.ylabel(r'p-value', fontsize=12)
# plt.xlabel(r'$\phi$', fontsize=12)
# plt.legend(fontsize=12)
# if safeFigs: plt.savefig("figures/p-values_A.png")
# plt.show()

# plt.figure("p-values of PMT-B as a function of diffusion fraction")
# plt.clf()
# for i, mi in enumerate(mmubetaTD): 
#     plt.plot(phiVec, p_val_vec_B[:,i], label=fr'$m\beta_B\nu_B$ = {np.round(mi,1)}')
# plt.plot(phiVec,np.ones(len(phiVec))*0.05, "--k")
# plt.ylabel(r'p-value', fontsize=12)
# plt.xlabel(r'$\phi$', fontsize=12)
# plt.legend(fontsize=12)
# if safeFigs: plt.savefig("figures/p-values_B.png")
# plt.show()

# plt.figure("p-values of PMT-C as a function of diffusion fraction")
# plt.clf()
# for i, mi in enumerate(mmubetaTD): 
#     plt.plot(phiVec, p_val_vec_C[:,i], label=fr'$m\beta_C\nu_C$ = {np.round(mi,1)}')
# plt.plot(phiVec,np.ones(len(phiVec))*0.05, "--k")
# plt.ylabel(r'p-value', fontsize=12)
# plt.xlabel(r'$\phi$', fontsize=12)
# plt.legend(fontsize=12)
# if safeFigs: plt.savefig("figures/p-values_C.png")
# plt.show()

plt.figure("correlation coeficients as a function of diffusion fraction A,B")
plt.clf()
for i, mi in enumerate(mmubetaTD): 
    plt.plot(phiVec, corrCoef_AB[:,i], label=fr'$mp\nu$ = {np.round(mi,1)}')
plt.plot(phiVec,np.zeros(len(phiVec)), "--k")
plt.ylabel(r'$\rho_{AB}$', fontsize=12)
plt.xlabel(r'$\phi$', fontsize=12)
plt.legend(fontsize=12)
if safeFigs: plt.savefig("figures/correlation_coefficientsAB.png")
plt.show()

plt.figure("correlation coeficients as a function of diffusion fraction A,C")
plt.clf()
for i, mi in enumerate(mmubetaTD): 
    plt.plot(phiVec, corrCoef_AC[:,i], label=fr'$mp\nu$ = {np.round(mi,1)}')
plt.plot(phiVec,np.zeros(len(phiVec)), "--k")
plt.ylabel(r'$\rho_{XZ}$', fontsize=12)
plt.xlabel(r'$\phi$', fontsize=12)
plt.legend(fontsize=12)
if safeFigs: plt.savefig("figures/correlation_coefficientsAC.png")
plt.show()

plt.figure("correlation coeficients as a function of diffusion fraction B,C")
plt.clf()
for i, mi in enumerate(mmubetaTD): 
    plt.plot(phiVec, corrCoef_BC[:,i], label=fr'$mp\nu$ = {np.round(mi,1)}')
plt.plot(phiVec,np.zeros(len(phiVec)), "--k")
plt.ylabel(r'$\rho_{BC}$', fontsize=12)
plt.xlabel(r'$\phi$', fontsize=12)
plt.legend(fontsize=12)
if safeFigs: plt.savefig("figures/correlation_coefficientsBC.png")
plt.show()

hat_alpha = np.zeros((len(phiVec), len(m_vec)))
for i, mi in enumerate(mmubetaTD):
    hat_alpha[:,i] = mi/abs(meanVarRatio_C[:,i])

plt.figure(fr"conditional probability vs Phi $mp\nu$ = {np.round(mi,1)}")
plt.clf()
for i, mi in enumerate(mmubetaTD): 
    plt.errorbar(phiVec, p_A_M[:,i], yerr=u_p_A_M[:,i], label=fr'$p(A)$')
    plt.errorbar(phiVec, p_AgivenB[:,i], yerr=u_p_AgivenB[:,i], label=fr'$p(A|B)$')

plt.ylabel(r'$probability$', fontsize=12)
plt.xlabel(r'$\phi$', fontsize=12)
plt.legend(fontsize=12)
if safeFigs: plt.savefig("figures/conditional_probability.png")
plt.show()


plt.figure(fr"conditional probability vs $mp\nu$")
plt.clf()
for i, mi in enumerate(phiVec): 
    plt.errorbar(mmubetaTD, p_A_M[i,:], yerr=u_p_A_M[i,:], label=fr'$p(A)$')
    plt.errorbar(mmubetaTD, p_AgivenB[i,:], yerr=u_p_AgivenB[i,:], label=fr'$p(A|B)$')

plt.ylabel(r'$probability$', fontsize=12)
plt.xlabel(r'$mp\nu$', fontsize=12)
plt.legend(fontsize=12)
if safeFigs: plt.savefig("figures/conditional_probability2.png")
plt.show()

# hat_alpha = np.zeros((len(phiVec), len(m_vec)))
# for i, mi in enumerate(mmubetaTD):
#     hat_alpha[:,i] = mi/abs(meanVarRatio_C[:,i])
# import matplotlib.pyplot as plt
# import numpy as np

rec_pa = []
rec_pagb = []
rec_delta = []
rec_udelta = []

for i, mbp in enumerate(mmubetaTD):
    pa = p_A_M[:, i][0]
    upa = u_p_A_M[:, i][0]
    pagb = p_AgivenB[:, i][0]
    upagb = u_p_AgivenB[:, i][0]
    delta = pa - pagb
    udelta = np.sqrt(upa**2 + upagb**2)
    
    rec_pa.append(pa)
    rec_pagb.append(pagb)
    rec_delta.append(delta)
    rec_udelta.append(udelta)

    print(f"|{mbp:.2f} \t| {pa:.4f} +/- {upa:.4f} \t| {pagb:.4f} +/- {upagb:.4f} \t| {delta:.4f} +/- {udelta:.4f}")

# Create the figure and primary axis
fig, ax1 = plt.subplots()
ax1.set_title("Partial Probabilities and Difference")

# Plot delta on the primary axis
ax1.errorbar(mmubetaTD, np.asarray(rec_delta)*100, yerr=np.asarray(rec_udelta)*100, fmt='o-', label=r'$\Delta$', color='tab:blue')
ax1.set_ylabel(r'$\Delta$ (%)', color='tab:blue', fontsize=12)
ax1.set_xlabel(r'$mp\nu$', fontsize=12)
ax1.set_xscale('log')
ax1.tick_params(axis='y', labelcolor='tab:blue')

# Create secondary y-axis
ax2 = ax1.twinx()

# Plot pa and pagb on the secondary axis
ax2.plot(mmubetaTD, rec_pa, 's--', label=r'$p(A)$', color='tab:orange')
ax2.plot(mmubetaTD, rec_pagb, 'd--', label=r'$p(A|B)$', color='tab:green')
ax2.set_ylabel('Probabilities', fontsize=12)
ax2.tick_params(axis='y')

# Combine legends
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax2.legend(lines1 + lines2, labels1 + labels2, fontsize=12, loc='best')

if safeFigs:
    plt.savefig("figures/partialP_combined.png")

plt.show()


# plt.figure("alpha parameter as a function of diffusion fraction")
# plt.clf()
# plt.plot(phiVec[:-1], Dir_alpha[:-1,0], label="From fit")
# for i, mi in enumerate(mmubetaTD): 
#     plt.plot(phiVec, hat_alpha[:,i], label=fr'From overdispersion $m\beta_C\nu_C$ = {np.round(mi,1)}')
# plt.ylabel(r'$\alpha$', fontsize=12)
# plt.xlabel(r'$\phi$', fontsize=12)
# plt.legend(fontsize=12)
# plt.yscale('log')
# if safeFigs: plt.savefig("figures/alpha.png")
# plt.show()

# Dir_alpha[:,0]/hat_alpha[:,i]