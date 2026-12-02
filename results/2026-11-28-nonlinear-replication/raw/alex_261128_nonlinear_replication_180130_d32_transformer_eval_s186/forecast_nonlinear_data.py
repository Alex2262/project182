"""Bounded Fourier-transition autoregression with an exact Gaussian posterior.

Each series has independent w ~ N(0,I_d), fixed over time, and y[0]=0.
phi uses paired cos/sin harmonics, scaled to ||phi(y)||^2=1.
Thus prior Var[f(y)]=1 at every fixed y, for both d=8 and d=32.
"""
import numpy as np


def features(values, dimension, period=8.0):
    if dimension not in (8,32):raise ValueError('Supported task dimensions are 8 and 32')
    phase=np.asarray(values,dtype=np.float64)[...,None]*(2*np.pi/period)*np.arange(1,dimension//2+1)
    return np.stack((np.cos(phase),np.sin(phase)),axis=-1).reshape(*phase.shape[:-1],dimension)*np.sqrt(2/dimension)


def sample_streams(seed,count,length,dimension,period=8.0,noise_std=0.5):
    weight_seed,noise_seed=np.random.SeedSequence(seed).spawn(2)
    # The first d standard-normal coefficients define each task. Shared noise and
    # coefficient draws pair dimensions; time-major noise preserves time prefixes.
    weights=np.random.default_rng(weight_seed).normal(size=(count,32))[:,:dimension].copy()
    noise=np.random.default_rng(noise_seed).normal(scale=noise_std,size=(length+1,count))
    values=np.zeros((count,length+2),dtype=np.float64)
    for t in range(length+1):
        values[:,t+1]=np.einsum('nd,nd->n',features(values[:,t],dimension,period),weights)+noise[t]
    return dict(values=values,weights=weights)


def references(values,weights,lengths,period=8.0,noise_std=0.5,batch_size=32,time_chunk=1024):
    lengths=np.asarray(lengths,dtype=int);n,d=weights.shape
    assert np.all(values[:,0]==0) and np.all(np.diff(lengths)>0)
    assert lengths[0]>0 and lengths[-1]<=values.shape[1]-2
    shape=(n,len(lengths));out={k:np.empty(shape) for k in ('oracle_mean','bayes_mean','posterior_risk','effective_dimension')}
    for start in range(0,n,batch_size):
        stop=min(start+batch_size,n);b=stop-start;y=values[start:stop];w=weights[start:stop]
        gram=np.zeros((b,d,d));rhs=np.zeros((b,d));previous=0
        for j,end in enumerate(lengths):
            for lo in range(previous,end,time_chunk):
                hi=min(lo+time_chunk,end);phi=features(y[:,lo:hi],d,period)
                gram+=np.matmul(phi.swapaxes(1,2),phi)
                rhs+=np.einsum('btd,bt->bd',phi,y[:,lo+1:hi+1],optimize=True)
            precision=np.eye(d)[None,:,:]+gram/noise_std**2
            covariance=np.linalg.solve(precision,np.broadcast_to(np.eye(d),(b,d,d)))
            mean=np.einsum('bij,bj->bi',covariance,rhs/noise_std**2)
            query=features(y[:,end],d,period)
            out['oracle_mean'][start:stop,j]=np.einsum('bd,bd->b',query,w)
            out['bayes_mean'][start:stop,j]=np.einsum('bd,bd->b',query,mean)
            out['posterior_risk'][start:stop,j]=np.einsum('bi,bij,bj->b',query,covariance,query)
            out['effective_dimension'][start:stop,j]=d-np.trace(covariance,axis1=1,axis2=2)
            previous=end
    assert all(np.isfinite(v).all() for v in out.values())
    assert (out['posterior_risk']>0).all()
    return dict(lengths=lengths,**out)


class FixedTrainingStream:
    """Canonical 256-series blocks preserve data order across microbatch sizes."""
    block_size=256

    def __init__(self,seed,dimension,period=8.,noise_std=.5,length=512):
        import hashlib
        self.seed,self.dimension,self.period,self.noise_std,self.length=seed,dimension,period,noise_std,length
        self.series_consumed=0;self.block_id=None;self.block=None;self.digest=hashlib.sha256()

    def batch(self,count):
        chunks=[];remaining=count
        while remaining:
            block_id,offset=divmod(self.series_consumed,self.block_size)
            if block_id!=self.block_id:
                self.block=sample_streams(self.seed+block_id,self.block_size,self.length,self.dimension,self.period,self.noise_std)
                self.block_id=block_id
            take=min(remaining,self.block_size-offset)
            chunks.append({k:v[offset:offset+take] for k,v in self.block.items()})
            self.series_consumed+=take;remaining-=take
        data={k:np.concatenate([c[k] for c in chunks],axis=0) if len(chunks)>1 else chunks[0][k] for k in chunks[0]}
        self.digest.update(np.ascontiguousarray(data['values']).tobytes())
        return data
