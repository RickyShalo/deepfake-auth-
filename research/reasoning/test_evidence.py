from dataclasses import replace
from itertools import product
import unittest

from research.reasoning.evidence import Attempt, Contract, Reading, THRESHOLD, support_groups
from research.reasoning.integration import window_demo, archive_demo
from research.reasoning.scenarios import fixture, scenario
from research.reasoning.study import comparisons


class DecisionControls(unittest.TestCase):
    def test_ten_cases(self):
        expected=["accept","insufficient","reject","reject","reject","request","accept","insufficient","insufficient","accept"]
        self.assertEqual([scenario(i)[1]["decision"] for i in range(1,11)],expected)
        baseline=comparisons()
        self.assertTrue(all((r["B_explicit_default"]=="accept")==r["A_gate_conditional_access"] for r in baseline))

    def test_cartesian_gate_conjunction(self):
        c,rows=fixture(1)
        for binding,identity,screen,motion in product((0,1),repeat=4):
            a=Attempt(c)
            for r in rows:
                if r.kind=="binding":
                    r=replace(r,value=binding)
                if r.kind=="identity" and r.slot=="response":
                    r=replace(r,value=.6 if identity else .59)
                if r.kind=="screen" and r.slot=="response":
                    r=replace(r,value=THRESHOLD-1e-6 if screen else THRESHOLD)
                if r.kind=="roll" and r.slot=="response":
                    r=replace(r,value=12 if motion else 11.99)
                a.add(r)
            self.assertEqual(a.finish(3.)["access"],bool(binding and identity and screen and motion))

    def test_order_and_finite_required_states(self):
        c,rows=fixture(1)
        for state in ("predicted","not_applicable","not_evaluated","missing","unreliable","contradictory"):
            a=Attempt(c)
            for r in rows:
                if r.kind=="identity" and r.slot=="response":
                    r=replace(r,state=state,value=.99 if state in ("predicted","unreliable") else None)
                a.add(r)
            self.assertFalse(a.inspect(3)["access"])
        for val in (float("inf"),float("nan")):
            with self.assertRaises(ValueError):
                replace(rows[0],value=val)
        a=Attempt(c)
        with self.assertRaises(ValueError):
            a.add(replace(rows[0],attempt="foreign",at=90))
        a.add(rows[0])
        with self.assertRaises(ValueError):
            a.add(rows[-1],now=1)
        with self.assertRaises(ValueError):
            a.add(Reading(c.attempt,"camera_roll","scene",(c.start,c.response),1,"observed",0.))

    def test_duplicates_overlap_conflict_and_capacity(self):
        a,one=scenario(1)
        b,many=scenario(10)
        self.assertEqual(len(a.readings),len(b.readings))
        self.assertEqual(len(one["support_groups"]),len(many["support_groups"]))
        rows=[Reading("x","yaw_radius","prediction",src,0,"predicted",.1)
              for src in [("a","b"),("c","d"),("b","c")]]
        self.assertEqual(support_groups(rows),[["a","b","c","d"]])
        for k in range(70):
            a.add(Reading(a.contract.attempt,"yaw_radius","prediction",(f"p{k}",),4,"predicted",.1))
        self.assertFalse(a.inspect(4)["access"])
        self.assertEqual(len(a.readings),64)
        c,rr=fixture(1)
        with self.assertRaises(ValueError):
            replace(c,response=c.start)

    def test_latched_failure_and_expiry(self):
        a,decision=scenario(4)
        self.assertEqual(decision["decision"],"reject")
        a.add(Reading(a.contract.attempt,"roll","response",(a.contract.response,),4,"observed",15.))
        self.assertEqual(a.inspect(4,permit_read=True)["decision"],"reject")
        c,rows=fixture(1)
        a=Attempt(c)
        for r in rows:
            a.add(r)
        self.assertTrue(a.finish(45)["access"])
        self.assertEqual(a.finish(45)["gate_inputs"]["binding"],"already consumed")
        b,_=scenario(1)
        self.assertEqual(b.inspect(45.1)["decision"],"reject")

    def test_dependency_and_observation_are_distinct(self):
        a,_=scenario(1)
        initial=a.inspect(3)
        a.add(Reading(a.contract.attempt,"yaw_radius","prediction",("never-observed",),3,"predicted",.2))
        after=a.inspect(3)
        self.assertEqual(initial["observations_available"],after["observations_available"])
        self.assertEqual(initial["support_groups"],after["support_groups"])
        self.assertEqual(initial["readings_retained"]+1,after["readings_retained"])

    def test_valid_stationarity_alone_is_insufficient(self):
        a,_=scenario(6)
        c=a.contract
        a.add(Reading(c.attempt,"camera_roll","scene",(c.start,c.response),4,"observed",0.))
        a.add(Reading(c.attempt,"stationary","scene",(f"reference/{c.attempt}",),4,"observed",1.))
        self.assertFalse(a.inspect(4)["access"])
        a.add(Reading(c.attempt,"in_plane","scene",(f"reference/{c.attempt}",),4,"observed",1.))
        self.assertTrue(a.inspect(4)["access"])

    def test_hypotheses_and_bounded_reassessment(self):
        # This control tests the decision sequence on drawings with a synthetic interval.
        from unittest.mock import patch
        import json
        params = dict(fixed=.1, low=.08, high=.15)
        with patch("pathlib.Path.read_text", return_value=json.dumps({"velocity": {"calibration": params}})):
            doc=window_demo()
        a,b,c,d=doc["stages"]
        self.assertEqual([x["decision"] for x in (a,b,c,d)],["request","insufficient","accept","reject"])
        self.assertEqual(a["possible_motion_causes"],b["possible_motion_causes"])
        self.assertEqual(a["remaining_reads"],0)
        self.assertIn("head movement",c["possible_motion_causes"])

    def test_archived_demo(self):
        from research.reasoning.parity import PUBLIC
        if not PUBLIC.is_file():
            self.skipTest("Historical records excluded")
        archive=archive_demo()
        self.assertTrue(archive)
        self.assertTrue(all(not (r["audit"] or {}).get("access") for r in archive if r["missing_context"]))


if __name__=="__main__":
    unittest.main()
