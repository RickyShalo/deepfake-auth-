"""Fabricated controls. No private cache required."""
import unittest

import numpy as np
from PIL import Image

from .challenge import controls
from .study import auc, match, shift, wins
from .check import area, ridge
from research.perception.representations import fit


class TestOrigin(unittest.TestCase):
    def test_mixed_history(self):
        # Crossed histories can make an uninformative predictor look perfect.
        s = np.array([[0.,1.,0.]]*8)
        y = np.array([0,1]*4)
        self.assertEqual(shift(s,y),1)
        for col in s.T:
            self.assertEqual(auc(col[y==1],col[y==0]), .5)
        self.assertEqual(auc(s[y==1].ravel(),s[y==0].ravel()),.5)

    def test_ties_and_order(self):
        a,b = np.array([2,1,3]), np.array([1,2])
        self.assertEqual(area(a,b),auc(a,b))
        np.testing.assert_array_equal(wins(np.arange(-1,2)), [0,.5,1])

    def test_cardinality_before_minimum_distance(self):
        # The nearest link from person 3 to 1 would strand 4.
        z = np.array([[0.],[1.],[.1],[-.5]])
        y = np.array([0,0,1,1])
        f,r,d = match(np.array([[-1.],[1.]]),z,np.zeros(4),y,.01,1.)
        np.testing.assert_array_equal(f,[2,3])
        np.testing.assert_array_equal(r,[1,0])
        self.assertAlmostEqual(d.sum(),1.4)
        f,_,_ = match(z,z,y,y,.01,np.inf)
        self.assertEqual(len(f),0)

    def test_flat_tie(self):
        src = Image.new("RGB",(256,256),(58,65,83))
        _, edges, err, target = controls([src,src],src)
        np.testing.assert_array_equal(edges,[16,16])
        np.testing.assert_array_equal(err,target)

    def test_independent_solver(self):
        rng = np.random.default_rng(9)
        x = rng.normal(size=(32,10))
        y = np.arange(32)%2
        w,b = fit(x,y)
        np.testing.assert_allclose(ridge(x,y,x), x@w+b,atol=1e-12,rtol=0)
