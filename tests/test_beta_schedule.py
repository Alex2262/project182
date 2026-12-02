import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from forecast_beta_schedule import BetaSchedule, alpha_half_lives, rescale_beta_logits

class BetaTests(unittest.TestCase):
    def test_probability_scaling_and_unselected_heads(self):
        raw=torch.linspace(-12,12,80).reshape(1,20,4).bfloat16()
        scale=torch.tensor([1.,.5,.125,.0078125]).reshape(1,1,4)
        out=rescale_beta_logits(raw,scale)
        torch.testing.assert_close(out.sigmoid(),raw.float().sigmoid()*scale,atol=1e-7,rtol=1e-6)
        self.assertTrue(torch.equal(out[:,:,0],raw[:,:,0].float()))

    def test_global_position_chunking_and_reset(self):
        model=SimpleNamespace(backbone=SimpleNamespace(layers=[SimpleNamespace(attn=SimpleNamespace(b_proj=torch.nn.Identity()))]))
        raw=torch.ones(2,2048,4)
        with BetaSchedule(model,[[1,3]],'inverse_time',512) as control:
            full=model.backbone.layers[0].attn.b_proj(raw)
            control.reset()
            pieces=torch.cat([model.backbone.layers[0].attn.b_proj(raw[:,lo:hi]) for lo,hi in [(0,333),(333,512),(512,777),(777,2048)]],dim=1)
            torch.testing.assert_close(full,pieces,atol=0,rtol=0)
            self.assertTrue(torch.equal(full[:,:512],raw[:,:512]))
            torch.testing.assert_close(full[:,-1,1].sigmoid(),raw[:,-1,1].sigmoid()/4)
        self.assertEqual(len(model.backbone.layers[0].attn.b_proj._forward_hooks),0)

    def test_constant_schedule(self):
        model=SimpleNamespace(backbone=SimpleNamespace(layers=[SimpleNamespace(attn=SimpleNamespace(b_proj=torch.nn.Identity()))]))
        raw=torch.zeros(1,1024,4)
        with BetaSchedule(model,[[2]],'constant',512):out=model.backbone.layers[0].attn.b_proj(raw)
        self.assertTrue(torch.equal(out[:,:512],raw[:,:512]))
        torch.testing.assert_close(out[:,512:,2].sigmoid(),torch.full((1,512),.25))

    def test_half_life_selection_and_censoring(self):
        logs=np.broadcast_to(-np.log(2)/np.array([100.,2000.,100000.,512.]),(3,4096,4)).copy()
        result=alpha_half_lives(logs,[512,1024,2048],1024)
        self.assertEqual(result['selected_heads'],[1,2])
        self.assertEqual(result['censored_fraction'][2],1.)
        self.assertLessEqual(abs(result['median_half_life_lower_bound'][0]-100),1)

if __name__=='__main__':unittest.main()
