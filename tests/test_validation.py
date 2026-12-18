import unittest
import dynamic_lane as dl

class Validation(unittest.TestCase):
    def lane(self, **kw):
        return dl.evaluate_pass_lane((0,0),(15,0),[(0,20),(8,0)],**kw)

    def test_no_defender_dropped(self):
        self.assertFalse(self.lane().is_open)
        for n in [0,1,3]:
            with self.assertRaises(ValueError):
                self.lane(opp_vel=[(0,0)]*n)

    def test_missing_velocity_components(self):
        self.assertEqual(self.lane(),self.lane(opp_vel=[(float('nan'),0),(0,float('nan'))]))

    def test_parameters(self):
        for kw in [dict(samples=0),dict(samples=-1),dict(samples=1.5),dict(reaction_s=-1),
                   dict(ball_speed_mps=0),dict(opp_speed_mps=float('inf')),dict(scenario='typo')]:
            with self.assertRaises(ValueError):
                self.lane(**kw)

    def test_exact_range(self):
        self.assertTrue(dl.evaluate_pass_lane((0,0),(40,0),[(0,10)]).within_range)
        self.assertIsNone(dl.evaluate_pass_lane((0,0),(40.001,0),[]).is_open)

    def test_reflect_x_only(self):
        a=dl.evaluate_pass_lane((1,2),(8,7),[(3,6)],[(2,-1)])
        b=dl.evaluate_pass_lane((-1,2),(-8,7),[(-3,6)],[(-2,-1)])
        self.assertEqual(a,b)

    def test_finite_positions(self):
        with self.assertRaises(ValueError):
            dl.evaluate_pass_lane((0,0),(float('nan'),2),[])
