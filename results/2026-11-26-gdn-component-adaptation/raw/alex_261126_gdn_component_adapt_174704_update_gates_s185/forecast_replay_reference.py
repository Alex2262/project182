"""Stable suffix posterior quadrature in likelihood-standardized coordinates."""
import numpy as np
from scipy.special import logsumexp
from forecast_data import posterior_moments

def suffix_bayes(values,end,window,bound=.95,noise_std=.5,nodes=128):
    start=end-window;x=values[:,start:end];y=values[:,start+1:end+1]
    sxx=(x*x).sum(1);sxy=(x*y).sum(1)
    if start==0:
        mean,_=posterior_moments(sxx,sxy,bound,noise_std)
        return values[:,end]*mean
    assert (sxx>0).all()
    loc=sxy/sxx;scale=noise_std/np.sqrt(sxx)
    lower=(-bound-loc)/scale;upper=(bound-loc)/scale
    mode=np.clip(np.zeros_like(loc),lower,upper)
    # Twelve likelihood standard deviations around the constrained mode;
    # excludes negligible Gaussian tails while resolving long-history posteriors.
    lower=np.maximum(lower,mode-12);upper=np.minimum(upper,mode+12)
    nodes_x,weights=np.polynomial.legendre.leggauss(nodes)
    z=(upper+lower)[:,None]/2+(upper-lower)[:,None]*nodes_x/2
    a=loc[:,None]+scale[:,None]*z
    variance=noise_std**2*(1-a**(2*start))/(1-a*a)
    logp=-.5*z*z-.5*(np.log(variance)+values[:,start,None]**2/variance)+np.log(weights)
    p=np.exp(logp-logsumexp(logp,axis=1,keepdims=True))
    return values[:,end]*(p*a).sum(1)
