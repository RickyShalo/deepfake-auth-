import unittest

import numpy as np

from research.reasoning.dependence import CONDITIONS, fit_score, losses, source_arrays


class DependenceChecks(unittest.TestCase):
    def test_source_integrity(self):
        rows=[dict(split=s,sha256=f"{s}-{y}", condition=c,label=str(y),original=str(y))
              for s in ["fit","calibration"] for y in (0,1) for c in CONDITIONS]
        (x,_),(z,_)=source_arrays(rows)
        self.assertEqual(x.shape,z.shape)
        for invalid in (rows[:-1],rows+[rows[0]],
                        [dict(r,sha256=r['label']) for r in rows]):
            with self.assertRaises(ValueError):
                source_arrays(invalid)

    def test_exact_replication_reduces_effective_l2_strength(self):
        x=np.arange(-5.,5.)[:,None]
        y=np.array([0,0,0,1,0,1,1,0,1,1])
        repeat=np.repeat(x,4,axis=1)
        scores,_=fit_score(repeat,y,repeat)
        simple,_=fit_score(x,y,x,4.)
        np.testing.assert_allclose(scores,simple,rtol=1e-6,atol=1e-6)

    def test_extreme_scores_remain_finite(self):
        out=losses(np.array([-1000.,1000.,0.]),np.array([1,1,0]))
        np.testing.assert_allclose(out["log_loss"],[1000,0,np.log(2)])
        np.testing.assert_allclose(out["brier"],[1,0,.25])


if __name__=="__main__":
    unittest.main()
