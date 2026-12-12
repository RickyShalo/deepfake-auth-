"""Fabricated tests for geometry, ordering and threshold transfer. No media or model reads."""
import unittest

import numpy as np
from PIL import Image

from .design import VIEWS
from .extract import views, block_key
from .study import CAL, N, ARMS, cutoff, extend, paired, split, contrast


class Detail(unittest.TestCase):
    def test_source_geometry(self):
        pixels = np.random.default_rng(0).integers(0,256,(256,256,3),dtype=np.uint8)
        im = Image.fromarray(pixels)
        out = views(im,"invented")
        self.assertEqual(len(out),18)
        self.assertEqual(len(set(VIEWS)),18)
        low = im.resize((112,112),Image.Resampling.BICUBIC).resize((256,256),Image.Resampling.BICUBIC)
        np.testing.assert_array_equal(im,pixels)
        np.testing.assert_array_equal(out[0],im)
        np.testing.assert_array_equal(out[9],low)
        for i in (0,9):
            for j in range(3):
                np.testing.assert_array_equal(out[i+j+6],np.asarray(out[i+j])[56:200,56:200])
            expected = np.rint((np.asarray(out[i+2],float)+np.asarray(out[i+3]))/2)
            np.testing.assert_array_equal(expected,out[i+4])
        self.assertFalse(np.array_equal(out[2],out[3]))
        with self.assertRaises(ValueError):
            views(im.resize((128,128)),"invented")

    def test_schedule_digest(self):
        rows = [("fake-parent","original",None),("same-source","codec",None)]
        self.assertNotEqual(block_key(rows),block_key(rows[::-1]))
        self.assertNotEqual(block_key(rows),block_key(rows[:1]+[("same-source","original",None)]))

    def test_cutoff_tie_and_unseen_scoring(self):
        x = np.arange(CAL,dtype=float)[:,None]
        self.assertEqual((x>=cutoff(x)).sum(),2)
        x[-3:] = 1000
        self.assertEqual((x>=cutoff(x)).sum(),0)
        x[0]=np.nan
        with self.assertRaises(ValueError):
            cutoff(x)
        with self.assertRaises(ValueError):
            cutoff(x[1:])

    def test_alignment_of_scores(self):
        s = np.arange((CAL+N*4)*18,dtype=float).reshape(-1,18)
        z = extend(s)
        self.assertEqual(z.shape[1],len(ARMS))
        self.assertEqual(len(set(ARMS)),26)
        np.testing.assert_array_equal(z[:,ARMS.index("L_full_late")],(s[:,11]+s[:,12])*.5)
        np.testing.assert_array_equal(z[:,ARMS.index("H_both_jpeg")],(s[:,1]+s[:,7])*.5)
        c,a = split(z)
        np.testing.assert_array_equal(c,z[:CAL])
        np.testing.assert_array_equal(a[:,3],z[CAL+3::4])

    def test_repaired_and_broken(self):
        r = paired(np.array([True,True,False]),np.array([False,True,True]))
        self.assertEqual((r["newly_positive"],r["newly_negative"],r["delta"]),(1,1,0.))
        self.assertIsNone(paired(np.array([True]),np.array([False]))["relative_change"])

    def test_no_gain_with_duplicate_reads(self):
        rng = np.random.default_rng(42)
        s = np.broadcast_to(rng.normal(size=(640,1)),(640,18))
        result,_ = contrast(extend(s),.1,3)
        np.testing.assert_array_equal(result["calibrated_delta_ci95"],np.zeros((4,2)))
        self.assertFalse(result["criteria_met"])


if __name__=="__main__":
    unittest.main()
