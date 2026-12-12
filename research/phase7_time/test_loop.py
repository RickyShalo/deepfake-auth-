"""Fabricated controls and training checks. No private files required."""
import unittest

import numpy as np
import torch

from .demo import fabricated
from .model import Forecast, features, trace, Observer
from .active import policies
from .batch import edited


class Contract(unittest.TestCase):
    def setUp(self):
        self.ref,self.local,self.calls = fabricated("same")
        self.coef = [0.,.5]

    def evaluate(self, calls):
        log = []
        measurements = trace(calls,self.coef,26,log)
        x,_ = features(self.ref[None],self.local[None],measurements,26)
        return torch.from_numpy(x),log

    def test_clock_discontinuity(self):
        readings = [0.,.1,.2,.3,.8,.9]
        obs = []
        for z in readings:
            x = self.ref[0].copy()
            x[-7] = z
            obs.append(lambda x=x:(x,self.local[0]))
        log = []
        trace(obs,self.coef,4,log)
        self.assertIsNone(log[4]["expected"])
        self.assertAlmostEqual(log[5]["expected"][0],.8)
        self.assertAlmostEqual(log[3]["expected"][0],.25)

    def test_declared_before_read(self):
        log = []
        def first():
            self.assertEqual(log,[dict(slot=0,expected=None)])
            return self.calls[0]()
        trace([first],self.coef,26,log)

    def test_no_future_access(self):
        a,u = self.evaluate(self.calls)
        b,v = self.evaluate(fabricated("change")[-1])
        self.assertEqual(u[:8],v[:8])
        self.assertEqual(u[8]["expected"],v[8]["expected"])
        torch.testing.assert_close(a[:,:8],b[:,:8])

    def test_missing_and_duplicates(self):
        x,t = self.evaluate([self.calls[0]]*2+[lambda:None])
        self.assertEqual([r["status"] for r in t],["ok","duplicate","missing"])
        self.assertEqual(Observer()(x)[2][0].tolist(),[1.,0.,0.])

    def test_seed_spread(self):
        torch.manual_seed(17)
        a = Observer()
        torch.manual_seed(41)
        b = Observer()
        self.assertFalse(torch.equal(a.head.weight,b.head.weight))

    def test_change_and_retain(self):
        a,_ = self.evaluate(self.calls)
        b,_ = self.evaluate(fabricated("change")[-1])
        net = Observer()
        self.assertGreater(net(a)[1][0,8],net(b)[1][0,8])
        self.assertLess(net(a)[2][0,8],net(b)[2][0,8])
        torch.testing.assert_close(net(b,"feedback")[0],net(b,"prediction")[0])

    def test_edit_keeps_last(self):
        g = dict(x=np.arange(52).reshape(2,1,26).astype(float),
                 extra=np.arange(52).reshape(2,1,26).astype(float))
        for style in ("change","repeat","shuffle","same","one_bad","reverse","blank_history"):
            x,e = edited(g,1,0,style,4)
            self.assertEqual(x[-1],40)
            self.assertEqual(e[-1],40)

    def test_previews_ignore_encoder(self):
        a = np.ones((5,4,9),"f")
        ok = np.ones((5,4),bool)
        s = policies(a,ok,np.arange(8))
        a[...,6] = 0
        t = policies(a,ok,np.arange(8))
        for k in s:
            np.testing.assert_array_equal(s[k],t[k])


if __name__=="__main__":
    unittest.main()
