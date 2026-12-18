import unittest, random
from lane_review import review_lane, review_options, SCENARIOS

class ReviewTests(unittest.TestCase):
    def test_flip(self):
        r=review_lane((24,0),(8,0),[(16,3.8)],[(0,-6.5)])
        self.assertTrue(r.clear_by_distance and r.zero_velocity.is_open)
        self.assertFalse(r.moving.is_open)
        self.assertEqual(r.critical_opponent,0)
    def test_explanation(self):
        rng=random.Random(7)
        for sc in SCENARIOS:
            for _ in range(50):
                pts=[(rng.uniform(0,30),rng.uniform(-12,12)) for _ in range(5)]
                vs=[(rng.uniform(-4,4),rng.uniform(-4,4)) for _ in pts]
                r=review_lane((0,0),(25,5),pts,vs,scenario=sc)
                self.assertEqual(round(r.opponent_arrival_s-r.ball_arrival_s,2),r.moving.lane_margin_s)
                self.assertEqual(r.opponent_arrival_s>r.ball_arrival_s,r.moving.is_open)
    def test_options(self):
        out=review_options((0,0),{'gk':(10,0),'wide':(50,0)},iter([(5,1)]),iter([(0,0)]))
        self.assertFalse(out['gk'].clear_by_distance)
        self.assertIsNone(out['wide'].critical_xy)
    def test_position_only(self):
        r=review_lane((0,0),(30,0),[(25,4)],[(0,0)])
        self.assertTrue(r.clear_by_distance)
        self.assertFalse(r.zero_velocity.is_open)
    def test_invalid(self):
        with self.assertRaises(ValueError):review_lane((0,0),(3,0),[(1,2)],[(0,float('nan'))])
    def test_no_defenders(self):
        self.assertIsNone(review_lane((0,0),(5,0),[],[]).critical_xy)
