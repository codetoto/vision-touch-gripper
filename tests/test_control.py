import unittest
import math
import numpy as np
from control import plan_grasp, simulate, snapshot


class ControlTests(unittest.TestCase):
    def test_static_force(self):
        self.assertAlmostEqual(plan_grasp(.1,.5,3,0,margin=1).target_n,.981)

    def test_uncertainty_slows_without_force_increase(self):
        low=plan_grasp(.1,.5,3,0)
        high=plan_grasp(.1,.5,3,1)
        self.assertEqual(low.target_n,high.target_n)
        self.assertLess(high.speed_mm_s,low.speed_mm_s)

    def test_infeasible_holds(self):
        p=plan_grasp(1,.1,.5,0)
        self.assertFalse(p.feasible)
        self.assertTrue(all(r['command_n']==0 for r in simulate(p,.5)))

    def test_invalid_input(self):
        for v in [float('nan'),float('inf'),-1,0]:
            with self.assertRaises(ValueError): plan_grasp(.1,v,3,0)

    def test_force_cap_and_feedback(self):
        p=plan_grasp(.1,.5,3,.2)
        rows=simulate(p,3)
        self.assertTrue(all(0<=r['command_n']<=3 for r in rows))
        self.assertLess(abs(rows[-1]['force_n']-p.target_n),abs(simulate(p,3,False)[-1]['force_n']-p.target_n))

    def test_snapshot_copies(self):
        z=np.ones(3); s=snapshot(z,z,plan_grasp(.1,.5,3,0),'test')
        z[:]=9
        self.assertEqual(s['z'],[1.,1.,1.])
        self.assertFalse(s['hardware_command'])


class AppTests(unittest.TestCase):
    def test_save_run(self):
        try:
            from streamlit.testing.v1 import AppTest
        except ImportError:
            self.skipTest('Streamlit is not installed')
        at=AppTest.from_file('streamlit_app.py').run(timeout=30)
        self.assertFalse(at.exception)
        next(b for b in at.button if b.label=='⚪ 예측과 계획 저장').click().run()
        self.assertIn('saved',at.session_state)
        next(b for b in at.button if b.label=='저장한 계획으로 시뮬레이션').click().run()
        self.assertFalse(at.exception)
        self.assertTrue(at.session_state['trace'])


if __name__=='__main__': unittest.main()
