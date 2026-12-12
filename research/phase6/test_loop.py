"""Fabricated arrays only. No real observations, camera or model files."""
import unittest
from unittest.mock import patch
import numpy as np
import torch

from .active import choices
from .intervals import pair_weights
from .learn import Reader,predict
from .live_replay import Disclosure,fabricated,timeline
from .loop import Track,gallery,pair_features
from .observe import DIM
from .revision import resets
from .study import calibrate,counts,cutoff


class Contract(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.g,self.calls=fabricated(True)
        self.reader=Reader("loop").eval()
        self.nets=[self.reader]

    def test_reveal_after_forecast(self):
        events=[]
        def frame():
            self.assertEqual(len(events),1)
            self.assertIn("expected",events[0])
            return self.calls[0]()
        rows=Disclosure([frame],events,lambda r:("ok",r))
        pair_features(gallery(self.g),rows,log=events)
        self.assertIsNone(events[0]["expected"])
        with self.assertRaises(RuntimeError):
            list(Disclosure([frame],[],lambda r:("ok",r)))

    def test_future_cannot_change_forecast_or_old_support(self):
        original=self.g.copy()
        def run(views):
            return timeline(self.g,views,lambda r:("ok",r),self.nets,1.,6)
        a=run(self.calls)
        b=run(self.calls[:2]+[lambda:None]*4)
        self.assertEqual(a[:2],b[:2])
        self.assertEqual(a[2]["expected"],b[2]["expected"])
        self.assertEqual(a[5]["status"],"missing")
        self.assertFalse(a[5]["current_measured"])
        self.assertEqual(a[5]["origin"],"unmeasured")
        self.assertEqual(a[5]["prompt"],"unmeasured")
        np.testing.assert_array_equal(original,self.g)

    def test_missing_and_repeat(self):
        a=timeline(self.g,[lambda:None,self.calls[0],self.calls[0]],lambda r:("ok",r),self.nets,0.,4)
        self.assertEqual(a[0]["score"],[None,None])
        self.assertEqual(a[0]["seed_span"],[None,None])
        self.assertFalse(any(a[0]["matches"]))
        self.assertEqual(a[2]["status"],"duplicate")
        np.testing.assert_allclose(a[2]["score"],a[1]["score"],atol=1e-6)

    def test_no_reference_no_match(self):
        self.g[1]=np.nan
        a=timeline(self.g,self.calls,lambda r:("ok",r),self.nets,-10.,4)
        self.assertTrue(all(r["score"][1] is None and not r["matches"][1] for r in a))

    def test_open_permutation_and_ablation(self):
        g=gallery(self.g)
        rows=np.stack([c() for c in self.calls[:-1]])
        a=pair_features(g,rows,"open")
        b=pair_features(g,rows,"no_prediction")
        np.testing.assert_array_equal(a,b)
        shuffled=pair_features(g,rows[::-1],"open")
        for mode in ("loop","learned_set"):
            nets=[Reader(mode).eval()]
            np.testing.assert_allclose(predict(nets,a),predict(nets,shuffled),atol=2e-6)
        self.assertTrue(np.any(pair_features(g,rows,"loop")!=a))
        self.assertTrue(np.any(pair_features(g,rows,"no_update")!=a))

    def test_identical_forecasts_disconnected_from_readout(self):
        # Retain even the full predictor's internal updates. Sever only its two
        # outputs to the identity readout. This must reduce to the open control.
        g=gallery(self.g)
        rows=np.stack([c() for c in self.calls[:-1]])
        observe=Track.observe
        def muted(track,forecast,row,mode):
            weights,event=observe(track,forecast,row,mode)
            return np.ones(len(weights))/len(weights),np.zeros_like(event)
        before,after=[],[]
        pair_features(g,rows,log=before)
        with patch.object(Track,"observe",muted):
            disconnected=pair_features(g,rows,log=after)
        self.assertEqual([r["expected"] for r in before],[r["expected"] for r in after])
        np.testing.assert_array_equal(disconnected,pair_features(g,rows,"open"))

    def test_threshold_and_two_endpoints(self):
        # The threshold must never round down to the largest float32 negative.
        s=np.array([[.7,.4],[.4,.9]],np.float32).astype(float)
        y=np.arange(2)
        c=calibrate(s,y)
        self.assertGreater(c,s[0,1])
        self.assertEqual(counts(s,y,c)["flags"],0)
        self.assertEqual(pair_weights(y,np.array([2,3])).tolist(),[[2,6],[6,3]])
        self.assertEqual(cutoff([]),np.inf)

    def test_false_history_does_not_supply_measurement(self):
        rows=np.stack([c() for c in self.calls[:-1]])[None]
        kept,flags=resets(rows,.36)
        self.assertEqual(flags.sum(),1)
        self.assertTrue(np.isnan(kept[0,0]).all())
        np.testing.assert_array_equal(kept[:,1:],rows[:,1:])

    def test_active_never_reads_identity_or_encoder_norm(self):
        x=np.stack([c() for c in self.calls[:4]])[None]
        a=choices(x[:,:,-9:],np.ones((1,4),bool),9)
        x[:,:,:DIM-9]=np.nan
        x[:,:,-3]=np.nan
        b=choices(x[:,:,-9:],np.ones((1,4),bool),9)
        for k in a:
            np.testing.assert_array_equal(a[k],b[k])

if __name__=="__main__":
    unittest.main()
