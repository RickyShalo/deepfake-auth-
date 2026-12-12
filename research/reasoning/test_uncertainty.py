import unittest

import numpy as np

from research.reasoning import uncertainty as u


class ReliabilityChecks(unittest.TestCase):
    def test_prefix_and_reappeared(self):
        yaw=np.sin(np.arange(80)*.13)
        def inputs(y):
            return [(0,0,dict(yaw=y,confidence=np.ones(80),points=np.ones((80,5,2)),boxes=np.tile([0,0,5,5],(80,1))))]
        baseline=u.dataset(inputs(yaw),"velocity")
        changed=yaw.copy()
        changed[40:]=5000.
        altered=u.dataset(inputs(changed),"velocity")
        prefix=baseline["origin"]<40
        for k in ("center","previous","speed","confidence_risk","outside"):
            np.testing.assert_allclose(altered[k][prefix],baseline[k][prefix])
        self.assertNotEqual(altered["error"][35],baseline["error"][35])
        gap=u.dataset(inputs(yaw),"velocity",withhold=True)
        self.assertTrue(np.isnan(gap["center"][gap["origin"]==10]))
        self.assertTrue(np.isfinite(gap["center"][gap["origin"]==11]))
        self.assertTrue(np.isnan(gap["previous"][gap["origin"]==11]))

    def test_state_and_score(self):
        c=dict(fixed=.3,low=.2,high=.5,scale_floor=.1,multiplier=2.)
        self.assertEqual(u.radius_for(np.nan,c),.3)
        self.assertEqual(u.radius_for(.3,c),.2)
        self.assertEqual(u.radius_for(.31,c),.5)
        self.assertAlmostEqual(u.radius_for(.05,c,"scaled"),.3)
        self.assertAlmostEqual(u.interval_score(.4,.3),2.6)
        with self.assertRaises(ValueError):
            u.radius_for(-1.,c)

    def test_selective_ranking_never_reads_error(self):
        rows=np.array([(i//12,i/10,12-i) for i in range(24)],
                      dtype=[("person",float),("error",float),("quality",float)])
        keep,ref=u.matched_selection(rows,"quality",.75)
        rows["error"]*=-100
        alt,altref=u.matched_selection(rows,"quality",.75)
        np.testing.assert_array_equal(keep,alt)
        np.testing.assert_array_equal(ref,altref)
        np.testing.assert_array_equal(np.unique(rows["person"][keep],return_counts=True)[1],[9,9])


if __name__=="__main__":
    unittest.main()
