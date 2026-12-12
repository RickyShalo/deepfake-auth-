"""Nonbiometric invariants for native geometry, matched views and frozen scoring."""
import unittest
from unittest.mock import patch
import numpy as np
import cv2
from .sense import geometry, EYES, hist, warp, patches
from .scales import low, scene
from .external import schedule, sample, LIGHTS
from .pairs import labels, take, positions, pooled, SPLITS
from .evaluate import stats, cutoff, paired, one_sample, bounds
from .detail import summary
from .rgb import observe


class Checks(unittest.TestCase):
    def test_affine(self):
        face=np.zeros(15)
        face[4:14]=(EYES*2+[32,14]).ravel()
        a=geometry(face)
        np.testing.assert_allclose(a,[[.5,0,-16],[0,.5,-7]],atol=1e-8)
        img=np.zeros((270,320,3),'uint8')
        img[126,144]=255
        self.assertEqual(int(warp(img,a,224)[112,112,0]),255)
        self.assertEqual(hist(img).shape,(128,))
        self.assertEqual(scene(img).shape,(198,))
        self.assertEqual(patches(img,a).shape,(6,128))

    def test_high_frequency_disappears(self):
        x=np.zeros((224,224,3),'uint8')
        x[::2]=254
        before=x.copy()
        reduced=low(x)
        self.assertEqual(reduced.shape,x.shape)
        self.assertEqual(reduced.std(),0)
        np.testing.assert_array_equal(before,x)

    def test_whole_identity_partitions(self):
        for name,stop in SPLITS.items():
            roles=[positions(name,k) for k in range(4)]
            self.assertEqual(sorted(np.concatenate(roles)),list(range(stop[-1])))
        ids=[3,0,1]
        a=np.broadcast_to(np.eye(4)[:,None],(4,3,4))
        b=take(a,ids)
        np.testing.assert_array_equal(labels(b),b)
        self.assertEqual(one_sample(b,np.array([2,3,0]))[0,0].tolist(),[2,6,0])

    def test_threshold(self):
        a=np.array([[[.9,.4]],[[.4,.5]]],float)
        c=cutoff(a)
        self.assertGreater(c,.4)
        self.assertEqual(stats(a,c)["matches"],[2,0])
        b=a.copy()
        b[0]=np.nan
        self.assertEqual(paired(b,a,c,c)["owner"]["support_lost"],1)
        self.assertEqual(stats(b,c)["scheduled"],[2,2])
        self.assertTrue(np.isnan(pooled(np.full((3,128),np.nan))).all())
        self.assertEqual(bounds({"x":a},{"x":a},"x","x",40)["delta_owner_wrong_ci975"][0],[0,0])

    def test_stratify_compared_gallery(self):
        s=np.array([[[.8,.1]],[[.7,.9]]])
        keep=np.array([True,False])[None,None,:]
        self.assertEqual(stats(s,.6,keep)["matches"],[1,1])
        self.assertEqual(stats(s,.6,np.array([[True],[False]]))["matches"],[1,0])

    def test_external(self):
        plan=dict(authorized=True,reviewed_identities=True,
                  roster=[dict(code=k,visits={a:None for a in LIGHTS}) for k in range(11)])
        self.assertEqual(len(schedule(plan)),55)
        plan["roster"][0]["visits"].update(warm=[1,"test.mp4"],low=[1,"test.mp4"])
        with self.assertRaises(ValueError):
            schedule(plan)
        with self.assertRaises(ValueError):
            schedule(dict(plan,authorized=False))
        class Fake:
            i=-1
            def get(self,k):return 180
            def grab(self):
                self.i+=1
                return self.i<90
            def retrieve(self):
                return True,np.broadcast_to(np.uint8(self.i),(3840,2160,3))
        frames=sample(Fake())
        self.assertEqual(len(frames),18)
        self.assertEqual([f[0,0,0] for f in frames if f is not None],list(range(5,90,10)))
        self.assertIsNone(frames[-1])

    def test_challenge_nonunit(self):
        from .challenge import pair_func
        with self.assertRaises(ValueError):
            pair_func("lamps",{"pupils":np.ones((3,3,128))})

    def test_width_boundaries(self):
        a=np.ones((7,12))
        a[:,0]=[55,56,112,160,224,384,np.nan]
        self.assertEqual(summary(a)["width_bins"],[1]*6)

    def test_missing_enrollment(self):
        with patch("research.phase7.rgb.Measure"),patch("research.phase7.rgb.replay",return_value=[dict(current=True,score=9)]) as replay:
            def fake(root,ref,e,calls,period):
                self.assertIsNone(calls[0]())
                return [{"current":True,"score":9}]
            replay.side_effect=fake
            _,log=observe([None],[lambda:None],4)
        self.assertIsNone(log[0]["current"])
        self.assertEqual(log[0]["stage"],"enrollment")
