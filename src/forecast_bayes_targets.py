"""Vectorized float64 Bayesian labels for every observed AR(1) prefix."""
import numpy as np
from scipy.special import log_ndtr, logsumexp


def posterior_mean(sxx, sxy, bound=.95, noise_std=.5):
    sxx, sxy = np.broadcast_arrays(np.asarray(sxx,dtype=np.float64), np.asarray(sxy,dtype=np.float64))
    result = np.zeros_like(sxx)
    informed = sxx > 0
    x, z = sxx[informed], sxy[informed]
    if not x.size: return result
    location = z/x; scale = noise_std/np.sqrt(x)
    left, right = (-bound-location)/scale, (bound-location)/scale
    # Reflect positive-tail intervals so CDF subtraction never subtracts two ones.
    lower = np.where(left > 0, -right, left)
    upper = np.where(left > 0, -left, right)
    lo, hi = log_ndtr(lower), log_ndtr(upper)
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        logmass = hi + np.log(-np.expm1(lo-hi))
        logphi_left = -.5*left*left-.5*np.log(2*np.pi)
        logphi_right = -.5*right*right-.5*np.log(2*np.pi)
        delta = np.exp(logphi_left-logmass)-np.exp(logphi_right-logmass)
        mean = location+scale*delta
    fallback = (~np.isfinite(mean)) | (np.abs(mean)>bound) | (x<noise_std**2*1e-3)
    if np.any(fallback):
        nodes, weights = np.polynomial.legendre.leggauss(128)
        grid = nodes*bound
        lw=(z[fallback,None]*grid-.5*x[fallback,None]*grid**2)/noise_std**2+np.log(weights)
        mean[fallback]=np.exp(lw-logsumexp(lw,axis=-1,keepdims=True))@grid
    assert np.isfinite(mean).all() and (np.abs(mean)<=bound+1e-12).all()
    result[informed]=mean
    return result


def targets(values, bound=.95, noise_std=.5):
    """Target at token t is y_t E[a|y_0,...,y_t]; y_(t+1) is never used."""
    values=np.asarray(values,dtype=np.float64)
    assert values.ndim==2 and np.all(values[:,0]==0)
    sxx=np.cumsum(values[:,:-2]**2,axis=1)
    sxy=np.cumsum(values[:,:-2]*values[:,1:-1],axis=1)
    return values[:,1:-1]*posterior_mean(sxx,sxy,bound,noise_std)
